/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file quant_grouped_matmul_swiglu_quant_a8w4_wnz.cpp
 * \brief Integer A8W4 GMMSQ with host-expanded NZ weights and FP32 per-token scales.
 */
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "kernel_basic_intf.h"
#if defined(__NPU_ARCH__)
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/epilogue/block/block_epilogue_dequant_swiglu.h"
#include "blaze/epilogue/block/block_epilogue_per_token_quant.h"
#endif
#include "data_utils.h"

namespace {
constexpr uint32_t BASE_M = 128;
constexpr uint32_t BASE_H = 128;
static_assert(BASE_H > 0 && BASE_H % 32 == 0, "The SwiGLU branch tile width must be a positive multiple of 32.");
constexpr uint32_t BASE_K = 256;
constexpr uint32_t PER_CHANNEL_L1_K = 1024;
constexpr uint32_t L1_K_ALIGNMENT = 32;
constexpr uint32_t KL1_TIER_SMALL = 128;
constexpr uint32_t KL1_TIER_MEDIUM = 256;
constexpr uint32_t KL1_TIER_LARGE = 512;
constexpr size_t WORKSPACE_ALIGNMENT = 512;
constexpr size_t W8_NZ_BLOCK_BYTES = 16 * 32 * sizeof(int8_t); // One INT8 NZ block.
constexpr uint32_t MAX_GROUPS = 1024;
constexpr uint32_t MAX_K = 19984;
constexpr uint32_t MAX_N = 10240;
constexpr uint32_t K_ALIGNMENT = 16;
constexpr uint32_t N_ALIGNMENT = 64;
constexpr uint32_t SWIGLU_SPLIT_FACTOR = 2;
constexpr uint64_t AIV_PER_AIC = 2;              // KERNEL_TYPE_MIX_AIC_1_2.
constexpr uint32_t TENSOR_LIST_COUNT_SHIFT = 32; // The first shape word stores the count above the rank.
constexpr uint64_t QUANT_VECTOR_BYTES = 256;     // Ascend 950 RegBase width used to size the quantization UB.
constexpr uint64_t QUANT_VECTOR_FLOATS = QUANT_VECTOR_BYTES / sizeof(float);
constexpr uint8_t Y_SENTINEL = 0x55;
constexpr uint8_t YSCALE_SENTINEL = 0xff;
enum ArgumentIndex {
    PROGRAM_NAME,
    ARG_GROUP_NUM,
    ARG_M,
    ARG_N,
    ARG_K,
    ARG_GROUP_K,
    ARG_INPUT_DIR,
    ARG_OUTPUT_Y,
    ARG_OUTPUT_SCALE,
    ARG_SINGLE_WEIGHT
};
} // namespace

__schedmode__(1) __global__ __aicore__
    void GmmsqA8w4Kernel(GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale, GM_ADDR xScale, GM_ADDR groupList, GM_ADDR y,
                         GM_ADDR yScale, GM_ADDR swiglu, uint32_t groupNum, int64_t m, uint32_t n, uint32_t k,
                         uint32_t groupK, uint32_t kL1, uint32_t quantRowsPerPass, uint32_t singleWeight)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if defined(__NPU_ARCH__)
    AscendC::InitSocState();
    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::nz_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using Policy = Blaze::Gemm::MatmulWithScaleMix<Blaze::Gemm::NONE_FULL_LOAD_MODE, false,
                                                   Blaze::Gemm::KernelGmmSwiGluMix, 0>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, int8_t, LayoutA, AscendC::Std::tuple<int8_t, uint64_t>, LayoutB,
                                               int32_t, LayoutC, int32_t, LayoutC>;
    using Stages = AscendC::Std::tuple<Blaze::Epilogue::Block::BlockEpilogueDequantSwiglu,
                                       Blaze::Epilogue::Block::BlockEpiloguePerTokenQuant>;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<typename Mmad::ProblemShape, Mmad, Stages,
                                                      Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit>;

    typename Kernel::Params params{};
    const uint32_t h = n / SWIGLU_SPLIT_FACTOR;
    params.problemShape = {m, n, k, groupNum};
    params.mmParams.aGmAddr = x;
    params.mmParams.bGmAddr = weight;
    params.mmParams.problemShape = {m, h, groupK, 1};
    params.mmParams.l0TileShape = {BASE_M, BASE_H, BASE_K, 1};
    params.mmParams.kAL1 = kL1;
    params.mmParams.kBL1 = kL1;
    params.mmParams.l1BufferNum = 2;
    params.mmParams.enableL0CPingPong = true;
    params.epilogue1Params = {xScale, swiglu, h, BASE_M, BASE_H};
    params.epilogue2Params = {swiglu, y, yScale, h, h, h, quantRowsPerPass};
    params.groupListGmAddr = groupList;
    params.weightScaleGmAddr = weightScale;
    params.groupNum = groupNum;
    params.scaleGroups = k / groupK;
    params.groupListType = 0;
    params.singleWeight = singleWeight != 0;
    Kernel kernel;
    kernel(params);
#endif
}

struct Config {
    uint32_t groupNum;
    int64_t m;
    uint32_t n;
    uint32_t k;
    uint32_t groupK;
    std::string inputDir;
    std::string outputY;
    std::string outputScale;
    bool singleWeight;
};

static size_t CheckedMultiply(size_t left, size_t right)
{
    const auto limit = static_cast<size_t>(std::numeric_limits<std::streamsize>::max());
    if (right != 0 && left > limit / right) {
        throw std::invalid_argument("example tensor size exceeds the supported byte range");
    }
    return left * right;
}

static size_t AlignUp(size_t value, size_t alignment)
{
    return CheckedMultiply(value / alignment + (value % alignment != 0), alignment);
}

static void CheckAcl(aclError status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
    }
}

static void CheckCleanup(aclError status, const char* operation) noexcept
{
    if (status != ACL_SUCCESS) {
        std::cerr << "[WARN] " << operation << " failed during cleanup: " << status << std::endl;
    }
}

class DeviceRuntime {
public:
    DeviceRuntime() = default;
    DeviceRuntime(const DeviceRuntime&) = delete;
    DeviceRuntime& operator=(const DeviceRuntime&) = delete;

    void Init()
    {
        CheckAcl(aclInit(nullptr), "aclInit");
        initialized_ = true;
        CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
        deviceSet_ = true;
    }

    ~DeviceRuntime() noexcept
    {
        if (deviceSet_) {
            CheckCleanup(aclrtResetDevice(0), "aclrtResetDevice");
        }
        if (initialized_) {
            CheckCleanup(aclFinalize(), "aclFinalize");
        }
    }

private:
    bool initialized_{false};
    bool deviceSet_{false};
};

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void Allocate(size_t bytes)
    {
        void* address = nullptr;
        CheckAcl(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        data_ = static_cast<uint8_t*>(address);
    }

    uint8_t* Get() const { return data_; }

    ~DeviceBuffer() noexcept
    {
        if (data_ != nullptr) {
            CheckCleanup(aclrtFree(data_), "aclrtFree");
        }
    }

private:
    uint8_t* data_{nullptr};
};

class DeviceStream {
public:
    DeviceStream() { CheckAcl(aclrtCreateStream(&stream_), "aclrtCreateStream"); }
    DeviceStream(const DeviceStream&) = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;
    aclrtStream Get() const { return stream_; }

    ~DeviceStream() noexcept { CheckCleanup(aclrtDestroyStream(stream_), "aclrtDestroyStream"); }

private:
    aclrtStream stream_{nullptr};
};

static std::vector<uint8_t> ReadFile(const std::string& path, size_t bytes)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || static_cast<size_t>(file.tellg()) != bytes) {
        throw std::runtime_error("invalid input file size: " + path);
    }
    std::vector<uint8_t> data(bytes);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes)) ||
        file.gcount() != static_cast<std::streamsize>(bytes)) {
        throw std::runtime_error("cannot read complete input file: " + path);
    }
    return data;
}

static void WriteFile(const std::string& path, const uint8_t* data, size_t bytes)
{
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open output file: " + path);
    }
    file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    file.flush();
    if (!file) {
        throw std::runtime_error("cannot write complete output file: " + path);
    }
}

static void CopyToDevice(const void* host, size_t bytes, DeviceBuffer* device)
{
    device->Allocate(bytes);
    CheckAcl(aclrtMemcpy(device->Get(), bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy");
}

static void CopyToDevice(const std::string& path, size_t bytes, DeviceBuffer* device)
{
    const auto host = ReadFile(path, bytes);
    CopyToDevice(host.data(), bytes, device);
}

static void CopyScaleList(const Config& config, size_t bytes, DeviceBuffer* descriptor,
                          std::vector<DeviceBuffer>* experts)
{
    const auto scales = ReadFile(config.inputDir + "/weight_scale.bin", bytes);
    const size_t expertBytes = bytes / experts->size();
    const uint64_t groups = config.k / config.groupK;
    const uint64_t rank = groups == 1 ? 1 : 2;
    const size_t pointerTable = 1 + experts->size() * (1 + rank);
    std::vector<uint64_t> list(pointerTable + experts->size());
    list[0] = pointerTable * sizeof(uint64_t);
    for (size_t expert = 0; expert < experts->size(); ++expert) {
        CopyToDevice(scales.data() + expert * expertBytes, expertBytes, &(*experts)[expert]);
        auto* shape = list.data() + 1 + expert * (1 + rank);
        shape[0] = expert == 0 ? (uint64_t{config.groupNum} << TENSOR_LIST_COUNT_SHIFT) | rank : rank;
        if (rank == 2) {
            shape[1] = groups;
        }
        shape[rank] = config.n;
        list[pointerTable + expert] = reinterpret_cast<uint64_t>((*experts)[expert].Get());
    }
    CopyToDevice(list.data(), list.size() * sizeof(uint64_t), descriptor);
}

static void ValidateGroupList(const std::vector<uint8_t>& data, const Config& config)
{
    int64_t previous = 0;
    for (size_t index = 0; index < config.groupNum; ++index) {
        int64_t offset = 0;
        std::copy_n(data.data() + index * sizeof(offset), sizeof(offset), reinterpret_cast<uint8_t*>(&offset));
        if (offset < previous || offset > config.m) {
            throw std::invalid_argument("group list must be nondecreasing and within [0, m]");
        }
        previous = offset;
    }
    if (previous != config.m) {
        throw std::invalid_argument("group list must end at m");
    }
}

static uint32_t SelectKL1(const Config& config, const PlatformInfo& platform)
{
    const uint32_t alignedGroupK = CeilAlign(config.groupK, L1_K_ALIGNMENT);
    const bool useLongL1 = config.groupK == config.k && config.groupK >= PER_CHANNEL_L1_K &&
                           PER_CHANNEL_L1_K * (BASE_M + BASE_H) <= platform.l1Size / 2;
    const uint32_t kL1 = useLongL1                       ? PER_CHANNEL_L1_K :
                         alignedGroupK < KL1_TIER_SMALL  ? alignedGroupK :
                         alignedGroupK < KL1_TIER_MEDIUM ? KL1_TIER_SMALL :
                         alignedGroupK < KL1_TIER_LARGE  ? KL1_TIER_MEDIUM :
                                                           KL1_TIER_LARGE;
    constexpr uint64_t HALF_ROWS = BASE_M / AIV_PER_AIC;
    constexpr uint64_t PLANE_BYTES = HALF_ROWS * BASE_H * sizeof(int32_t);
    constexpr uint64_t UB_BYTES = 6 * PLANE_BYTES + 2 * BASE_H * (sizeof(uint64_t) + sizeof(float)) +
                                  ((HALF_ROWS + 7) / 8) * 8 * sizeof(float);
    const uint64_t l0SlotOffset = platform.l0aSize / 2;
    if (l0SlotOffset < BASE_M * BASE_K || l0SlotOffset < BASE_H * BASE_K ||
        platform.l0bSize < l0SlotOffset + BASE_H * BASE_K || platform.l0cSize / 2 < BASE_M * BASE_H * sizeof(int32_t) ||
        platform.l1Size / 2 < kL1 * (BASE_M + BASE_H) || platform.ubSize < UB_BYTES) {
        throw std::runtime_error("A8W4 tile exceeds platform memory capacity");
    }
    return kL1;
}

static uint32_t SelectQuantRows(uint64_t m, uint64_t h, const PlatformInfo& platform)
{
    constexpr uint64_t MAX_COPY_BLOCKS = 4095;
    constexpr uint64_t MAX_COPY_BYTES = 2097151;
    const uint64_t pitch = CeilAlign<uint64_t>(h, QUANT_VECTOR_FLOATS);
    // This example budgets one slot on the host. The quantization epilogue checks both slots on the device.
    const auto quantBytes = [pitch, h](uint64_t rows) {
        return CeilAlign<uint64_t>(rows * pitch * sizeof(float), QUANT_VECTOR_BYTES) +
               CeilAlign<uint64_t>(rows * h, QUANT_VECTOR_BYTES) +
               CeilAlign<uint64_t>(rows * sizeof(float), QUANT_VECTOR_BYTES) + QUANT_VECTOR_BYTES;
    };
    if (quantBytes(1) > platform.ubSize) {
        throw std::runtime_error("One A8W4 quantization row exceeds UB");
    }
    const uint64_t rowsPerTask = CeilDiv<uint64_t>(m, AIV_PER_AIC * platform.aicNum);
    uint64_t low = 1;
    uint64_t high = std::min({MAX_COPY_BLOCKS, MAX_COPY_BYTES / h, MAX_COPY_BYTES / sizeof(float), rowsPerTask});
    while (low < high) {
        const uint64_t mid = low + (high - low + 1) / 2;
        if (quantBytes(mid) <= platform.ubSize) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    return static_cast<uint32_t>(low);
}

static void Run(const Config& config)
{
    const size_t m = static_cast<size_t>(config.m);
    const size_t h = config.n / SWIGLU_SPLIT_FACTOR;
    PlatformInfo platform;
    if (!InitPlatformInfo(platform) || platform.aicNum == 0 || platform.aivNum < AIV_PER_AIC * platform.aicNum) {
        throw std::runtime_error("A8W4 requires one AIC and two AIVs per core group");
    }
    const uint32_t kL1 = SelectKL1(config, platform);
    const uint32_t quantRowsPerPass = SelectQuantRows(m, h, platform);
    const size_t xBytes = CheckedMultiply(m, config.k);
    const size_t weightBytes = CheckedMultiply(CheckedMultiply(config.groupNum, config.k), config.n);
    const size_t scaleElements = CheckedMultiply(CheckedMultiply(config.groupNum, config.k / config.groupK), config.n);
    const size_t weightScaleBytes = CheckedMultiply(scaleElements, sizeof(uint64_t));
    const size_t xScaleBytes = CheckedMultiply(m, sizeof(float));
    const size_t yBytes = CheckedMultiply(m, h);
    const size_t swigluBytes = AlignUp(CheckedMultiply(yBytes, sizeof(float)), WORKSPACE_ALIGNMENT);
    const size_t groupBytes = CheckedMultiply(config.groupNum, sizeof(int64_t));
    const auto groups = ReadFile(config.inputDir + "/group_list.bin", groupBytes);
    ValidateGroupList(groups, config);

    DeviceBuffer x, weight, weightScale, xScale, groupList, y, yScale, swiglu;
    CopyToDevice(config.inputDir + "/input_x.bin", xBytes, &x);
    // A 32-element K prefetch can extend past the last 16-element K tile. Keep a zero-filled NZ block after W8.
    weight.Allocate(weightBytes + W8_NZ_BLOCK_BYTES);
    {
        const auto weights = ReadFile(config.inputDir + "/input_weight.bin", weightBytes);
        CheckAcl(aclrtMemcpy(weight.Get(), weightBytes, weights.data(), weightBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                 "aclrtMemcpy");
    }
    CheckAcl(aclrtMemset(weight.Get() + weightBytes, W8_NZ_BLOCK_BYTES, 0, W8_NZ_BLOCK_BYTES), "aclrtMemset");
    std::vector<DeviceBuffer> expertScales(config.singleWeight ? 0 : config.groupNum);
    if (config.singleWeight) {
        CopyToDevice(config.inputDir + "/weight_scale.bin", weightScaleBytes, &weightScale);
    } else {
        CopyScaleList(config, weightScaleBytes, &weightScale, &expertScales);
    }
    CopyToDevice(config.inputDir + "/x_scale.bin", xScaleBytes, &xScale);
    CopyToDevice(groups.data(), groupBytes, &groupList);
    y.Allocate(yBytes);
    yScale.Allocate(xScaleBytes);
    swiglu.Allocate(swigluBytes);
    // Prefill outputs to expose unwritten rows. Repeated YSCALE_SENTINEL bytes encode a NaN in FP32.
    CheckAcl(aclrtMemset(y.Get(), yBytes, Y_SENTINEL, yBytes), "aclrtMemset");
    CheckAcl(aclrtMemset(yScale.Get(), xScaleBytes, YSCALE_SENTINEL, xScaleBytes), "aclrtMemset");

    DeviceStream stream;
    GmmsqA8w4Kernel<<<platform.aicNum, 0, stream.Get()>>>(
        x.Get(), weight.Get(), weightScale.Get(), xScale.Get(), groupList.Get(), y.Get(), yScale.Get(), swiglu.Get(),
        config.groupNum, config.m, config.n, config.k, config.groupK, kL1, quantRowsPerPass, config.singleWeight);
    CheckAcl(aclrtSynchronizeStream(stream.Get()), "aclrtSynchronizeStream");
    std::vector<uint8_t> hostY(yBytes), hostScale(xScaleBytes);
    CheckAcl(aclrtMemcpy(hostY.data(), yBytes, y.Get(), yBytes, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy");
    CheckAcl(aclrtMemcpy(hostScale.data(), xScaleBytes, yScale.Get(), xScaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
             "aclrtMemcpy");
    WriteFile(config.outputY, hostY.data(), yBytes);
    WriteFile(config.outputScale, hostScale.data(), xScaleBytes);
}

static uint64_t ParseUnsigned(const char* text, uint64_t limit)
{
    const std::string value(text);
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("integer arguments must contain decimal digits only");
    }
    const auto parsed = std::stoull(value);
    if (parsed > limit) {
        throw std::invalid_argument("integer argument is out of range");
    }
    return parsed;
}

static Config ParseConfig(int argc, char** argv)
{
    if (argc != ARG_SINGLE_WEIGHT && argc != ARG_SINGLE_WEIGHT + 1) {
        throw std::invalid_argument("usage: group_num m n k group_k input_dir output_y output_scale [single_weight]");
    }
    Config config{static_cast<uint32_t>(ParseUnsigned(argv[ARG_GROUP_NUM], MAX_GROUPS)),
                  static_cast<int64_t>(ParseUnsigned(argv[ARG_M], std::numeric_limits<int64_t>::max())),
                  static_cast<uint32_t>(ParseUnsigned(argv[ARG_N], MAX_N)),
                  static_cast<uint32_t>(ParseUnsigned(argv[ARG_K], MAX_K)),
                  static_cast<uint32_t>(ParseUnsigned(argv[ARG_GROUP_K], MAX_K)),
                  argv[ARG_INPUT_DIR],
                  argv[ARG_OUTPUT_Y],
                  argv[ARG_OUTPUT_SCALE],
                  argc == ARG_SINGLE_WEIGHT || ParseUnsigned(argv[ARG_SINGLE_WEIGHT], 1) != 0};
    if (config.groupNum == 0 || config.m <= 0 || config.n == 0 || config.n % N_ALIGNMENT != 0 || config.k == 0 ||
        config.k % K_ALIGNMENT != 0 || config.groupK == 0 || config.k % config.groupK != 0) {
        throw std::invalid_argument("requires 1<=groups<=1024, M>0, N%64=0, K%16=0 and K%groupK=0");
    }
    return config;
}

int main(int argc, char** argv)
{
    try {
        const Config config = ParseConfig(argc, argv);
        DeviceRuntime runtime;
        runtime.Init();
        Run(config);
        std::cout << "[PASS] A8W4 GMMSQ execution completed; verify both output files separately" << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << std::endl;
        return 1;
    }
}
