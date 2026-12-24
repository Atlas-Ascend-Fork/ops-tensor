/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0.
 * Please refer to the License for details. You should not use this file except in compliance with
 * the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR
 * FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the
 * full text of the License.
 */

/*!
 * \file grouped_matmul_add.cpp
 * \brief CSV-driven K-axis grouped matmul in-place-add example using the Blaze Tensor API kernel.
 *
 * Copied from the grouped_matmul_no_quant K-split sample; y is loaded from y_input.bin so the
 * kernel performs y = y_input + x^T @ weight per group slice:
 *   - scenario atomic: MatmulOutputMode::INPLACE_ADD, fixpipe accumulates into GM directly
 *   - scenario ub: MatmulOutputMode::INPLACE_ADD_UB, epilogue accumulates panels in UB
 * Case sizes follow the production CanUseUbAdd routing: m*n >= 3.5M and average group k in
 * [2048, 16384] route to ub, everything else to atomic.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "kernel_basic_intf.h"

#if defined(IMPL_STD_ASCENDC_STD_INT_IMPL_H) && !defined(IMPL_TENSOR_API_UTILS_INT_IMPL_H)
#define IMPL_TENSOR_API_UTILS_INT_IMPL_H
#endif

#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/epilogue/block/block_epilogue_inplace_add.h"
#include "blaze/gemm/kernel/kernel_universal.h"

#define ACL_CHECK(expr)                                                                                               \
    do {                                                                                                              \
        const aclError aclCheckResult = (expr);                                                                       \
        if (aclCheckResult != ACL_SUCCESS) {                                                                          \
            std::cerr << "ACL call failed: " << #expr << ", error " << static_cast<int>(aclCheckResult) << std::endl; \
            std::exit(1);                                                                                             \
        }                                                                                                             \
    } while (0)

namespace {

constexpr int32_t GROUP_TYPE_SPLIT_K = 2; // the op supports K-axis grouping only
constexpr uint32_t SINGLE_X = 1U;         // K-axis grouping keeps one transposed [K, M] x

#pragma pack(push, 8)
struct GmmAddTilingData {
    uint32_t groupNum;
    int32_t groupType;
    uint32_t groupListType;
    uint64_t singleX;
    uint64_t singleWeight;
    uint64_t singleY;
    uint32_t hasBias;
    uint32_t weightNoL2Cache;
    uint64_t mTailCnt;
    uint64_t nTailCnt;
    int64_t m;
    int64_t n;
    int64_t k;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t stepKa;
    uint32_t stepKb;
    uint16_t dbL0C;
};
#pragma pack(pop)

struct CaseConfig {
    uint32_t mode{0U}; // 0 = atomic, 1 = ub
    uint32_t groupNum{0U};
    uint32_t groupListType{0U};
    uint32_t singleWeight{1U};
    uint32_t singleY{1U};
    std::string dtype;
    int64_t m{0};
    int64_t n{0};
    int64_t k{0};
    uint32_t baseM{16U};
    uint32_t baseN{64U};
    uint32_t baseK{64U};
    uint32_t coreNum{2U};
    std::string dataDir;
    std::string outputPath;
    size_t elemSize{2U};
    std::vector<int64_t> groupList;
    std::vector<int64_t> splitSizes;
};

std::vector<int64_t> ParseSemicolonInts(const std::string& text)
{
    std::vector<int64_t> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ';')) {
        if (!item.empty()) {
            values.push_back(std::stoll(item));
        }
    }
    return values;
}

// Resolve per-group K sizes the same way the kernel does.
std::vector<int64_t> ResolveSplitSizes(const CaseConfig& config)
{
    const auto& values = config.groupList;
    const auto groupNum = static_cast<size_t>(config.groupNum);
    if (config.groupListType == 0U) { // cumsum
        std::vector<int64_t> sizes;
        int64_t previous = 0;
        for (size_t index = 0U; index < groupNum; ++index) {
            sizes.push_back(values[index] - previous);
            previous = values[index];
        }
        return sizes;
    }
    return std::vector<int64_t>(values.begin(), values.begin() + static_cast<int64_t>(groupNum));
}

void PrintUsage(const char* executable)
{
    std::cerr << "Usage: " << executable
              << " <mode:atomic|ub> <groupNum> <groupListType> <singleWeight> <singleY> <dtype> <m> <n> <k>"
                 " <baseM> <baseN> <baseK> <coreNum> <dataDir> <outputPath>"
              << std::endl;
}

CaseConfig ParseConfig(char** argv)
{
    CaseConfig config{};
    const std::string mode = argv[1];
    if (mode == "atomic") {
        config.mode = 0U;
    } else if (mode == "ub") {
        config.mode = 1U;
    } else {
        throw std::invalid_argument("mode must be atomic or ub");
    }
    config.groupNum = static_cast<uint32_t>(std::stoul(argv[2]));
    config.groupListType = static_cast<uint32_t>(std::stoul(argv[3]));
    config.singleWeight = static_cast<uint32_t>(std::stoul(argv[4]));
    config.singleY = static_cast<uint32_t>(std::stoul(argv[5]));
    config.dtype = argv[6];
    config.m = std::stoll(argv[7]);
    config.n = std::stoll(argv[8]);
    config.k = std::stoll(argv[9]);
    config.baseM = static_cast<uint32_t>(std::stoul(argv[10]));
    config.baseN = static_cast<uint32_t>(std::stoul(argv[11]));
    config.baseK = static_cast<uint32_t>(std::stoul(argv[12]));
    config.coreNum = static_cast<uint32_t>(std::stoul(argv[13]));
    config.dataDir = argv[14];
    config.outputPath = argv[15];
    config.elemSize = config.dtype == "float32" ? 4U : 2U;
    return config;
}

void LoadGroupList(CaseConfig& config)
{
    const size_t expectEntries = config.groupNum;
    const std::string path = config.dataDir + "/group_list.bin";
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream.is_open() || static_cast<size_t>(stream.tellg()) != expectEntries * sizeof(int64_t)) {
        throw std::runtime_error("unexpected group_list.bin size: " + path);
    }
    config.groupList.resize(expectEntries);
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(config.groupList.data()),
                static_cast<std::streamsize>(expectEntries * sizeof(int64_t)));
    if (!stream) {
        throw std::runtime_error("failed to read group list: " + path);
    }
    config.splitSizes = ResolveSplitSizes(config);
}

bool IsValidConfig(const CaseConfig& config)
{
    const bool validTypes = config.dtype == "float16" || config.dtype == "bfloat16" || config.dtype == "float32";
    const bool validShape = config.groupNum > 0U && config.m > 0 && config.n > 0 && config.k > 0 && config.baseM > 0U &&
                            config.baseN > 0U && config.baseK > 0U && config.coreNum > 0U;
    if (!validTypes || !validShape) {
        return false;
    }
    if (config.groupListType > 1U) {
        return false; // dense groupList only (cumsum / count)
    }
    if (config.singleWeight != 1U || config.singleY != 1U) {
        return false; // the raw-pointer inplace-add path serves single x/weight/y only
    }
    if (config.m % config.baseM != 0 || config.n % config.baseN != 0) {
        return false; // tiling must divide the problem shape
    }
    if (config.groupList.size() != config.groupNum) {
        return false;
    }
    if (config.groupListType == 0U) {
        for (size_t index = 1U; index < config.groupList.size(); ++index) {
            if (config.groupList[index] < config.groupList[index - 1U]) {
                return false; // cumsum must be non-decreasing
            }
        }
    }
    return std::accumulate(config.splitSizes.begin(), config.splitSizes.end(), int64_t{0}) == config.k;
}

std::vector<uint8_t> ReadBinary(const std::string& path, size_t expectedSize)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream.is_open() || static_cast<size_t>(stream.tellg()) != expectedSize) {
        throw std::runtime_error("unexpected input file size: " + path);
    }
    std::vector<uint8_t> data(expectedSize);
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!stream) {
        throw std::runtime_error("failed to read input file: " + path);
    }
    return data;
}

void WriteBinary(const std::string& path, const uint8_t* data, size_t size)
{
    std::ofstream stream(path, std::ios::binary);
    if (!stream.is_open()) {
        throw std::runtime_error("failed to open output file: " + path);
    }
    stream.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!stream) {
        throw std::runtime_error("failed to write output file: " + path);
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t size) : size_(std::max<size_t>(size, 1U))
    {
        ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&data_), size_, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    ~DeviceBuffer()
    {
        if (data_ != nullptr) {
            static_cast<void>(aclrtFree(data_));
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    uint8_t* Get() const { return data_; }

    void CopyFromHost(const void* source, size_t size) const
    {
        if (size > size_) {
            throw std::runtime_error("host-to-device copy exceeds allocation");
        }
        ACL_CHECK(aclrtMemcpy(data_, size_, source, size, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    void CopyFromFile(const std::string& path, size_t expectedSize) const
    {
        const auto data = ReadBinary(path, expectedSize);
        CopyFromHost(data.data(), data.size());
    }

    std::vector<uint8_t> CopyToHost(size_t size) const
    {
        if (size > size_) {
            throw std::runtime_error("device-to-host copy exceeds allocation");
        }
        std::vector<uint8_t> data(size);
        ACL_CHECK(aclrtMemcpy(data.data(), size, data_, size, ACL_MEMCPY_DEVICE_TO_HOST));
        return data;
    }

private:
    uint8_t* data_{nullptr};
    size_t size_{0U};
};

template <typename AType_, typename LayoutA_, typename LayoutB_, bool useUbAdd>
__global__ __aicore__ void GmmAddKernel(GM_ADDR xGm, GM_ADDR weightGm, GM_ADDR groupListGm, GM_ADDR yGm,
                                        GM_ADDR tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(useUbAdd ? KERNEL_TYPE_MIX_AIC_1_2 : KERNEL_TYPE_AIC_ONLY);
    AscendC::InitSocState();
    AscendC::AscendCUtils::SetOverflow(1);
    const auto* t = reinterpret_cast<__gm__ const GmmAddTilingData*>(tilingGm);
    using BType = AType_;
    using CType = float; // the inplace-add fixpipe and UB epilogue require FP32 output
    using BiasType = float;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<0, 0, Blaze::Gemm::KernelGroupedMmadNoQuant, 0,
                                                              useUbAdd ? Blaze::Gemm::MatmulOutputMode::INPLACE_ADD_UB :
                                                                         Blaze::Gemm::MatmulOutputMode::INPLACE_ADD>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType_, LayoutA_, BType, LayoutB_, CType, LayoutC,
                                                    BiasType, LayoutBias>;
    using BlockEpilogue = AscendC::Std::conditional_t<useUbAdd, Blaze::Epilogue::Block::BlockEpilogueInplaceAdd,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    const uint64_t baseM = static_cast<uint64_t>(t->baseM);
    const uint64_t baseN = static_cast<uint64_t>(t->baseN);
    const uint64_t baseK = static_cast<uint64_t>(t->baseK);
    const uint64_t sharedKStep = Blaze::Gemm::Min(static_cast<uint64_t>(t->stepKa), static_cast<uint64_t>(t->stepKb));
    const uint64_t kL1 = baseK * Blaze::Gemm::Max(sharedKStep, static_cast<uint64_t>(1));

    typename Kernel::GMMTiling gmmParams{t->groupNum,
                                         GROUP_TYPE_SPLIT_K,
                                         t->groupListType,
                                         t->singleX,
                                         t->singleWeight,
                                         t->singleY,
                                         0U, // hasBias
                                         t->weightNoL2Cache};
    constexpr uint32_t nTailAlign = BlockMmad::WEIGHT_NZ_FORMAT ?
                                        static_cast<uint32_t>(AscendC::Te::C0_ELEMENT<BType>) :
                                        1U;
    typename BlockScheduler::Params schedulerParams{static_cast<int32_t>(baseM),
                                                    static_cast<int32_t>(baseN),
                                                    t->mTailCnt,
                                                    t->nTailCnt,
                                                    1U, // mTailAlign
                                                    nTailAlign,
                                                    GROUP_TYPE_SPLIT_K,
                                                    t->groupNum,
                                                    t->m,
                                                    t->singleX == 1U,
                                                    t->singleWeight == 1U,
                                                    t->singleY == 1U,
                                                    BlockMmad::TRANS_B,
                                                    BlockMmad::WEIGHT_NZ_FORMAT,
                                                    static_cast<uint32_t>(sizeof(BType)),
                                                    t->groupListType};
    typename BlockMmad::Params mmParams{xGm,         weightGm, yGm,
                                        nullptr, // biasGmAddr
                                        groupListGm,
                                        nullptr, // workspaceGmAddr
                                        baseM,       baseN,    kL1, t->baseM, t->baseN, t->baseK,
                                        2U,                    // l1Stages
                                        t->dbL0C,    nullptr}; // scaleGmAddr
    typename BlockEpilogue::Params epilogueParams{};
    if constexpr (useUbAdd) {
        epilogueParams.baseM = t->baseM;
        epilogueParams.baseN = t->baseN;
        epilogueParams.buffer = 1U;       // mL1 == baseM in this tiling
        epilogueParams.addChunkRows = 0U; // epilogue auto sizing
    }
    // Shape construction requires local-memory values; direct reads from the __gm__ tiling
    // buffer keep the global address space qualifier.
    const int64_t problemM = t->m;
    const int64_t problemN = t->n;
    const int64_t problemK = t->k;
    ProblemShape problemShape{problemM, problemN, problemK, 1};
    typename Kernel::Params params{problemShape, mmParams, epilogueParams, schedulerParams, gmmParams};
    Kernel kernel;
    kernel(params);
}

struct DeviceInputs {
    std::unique_ptr<DeviceBuffer> x;
    std::unique_ptr<DeviceBuffer> weight;
    std::unique_ptr<DeviceBuffer> groupList;
    std::unique_ptr<DeviceBuffer> tiling;
    std::unique_ptr<DeviceBuffer> y;
};

DeviceInputs PrepareInputs(CaseConfig& config)
{
    DeviceInputs device{};

    // Raw single-tensor buffers: the inplace-add kernel takes x/weight/y as raw GM pointers.
    {
        const size_t bytes = static_cast<size_t>(config.k) * config.m * config.elemSize;
        device.x = std::make_unique<DeviceBuffer>(bytes);
        device.x->CopyFromFile(config.dataDir + "/input_a.bin", bytes);
    }
    {
        const size_t bytes = static_cast<size_t>(config.k) * config.n * config.elemSize;
        device.weight = std::make_unique<DeviceBuffer>(bytes);
        device.weight->CopyFromFile(config.dataDir + "/input_b.bin", bytes);
    }
    {
        const size_t bytes = static_cast<size_t>(config.groupNum) * config.m * config.n * 4U;
        device.y = std::make_unique<DeviceBuffer>(bytes);
        device.y->CopyFromFile(config.dataDir + "/y_input.bin", bytes);
    }

    device.groupList = std::make_unique<DeviceBuffer>(config.groupNum * sizeof(int64_t));
    device.groupList->CopyFromHost(config.groupList.data(), config.groupList.size() * sizeof(int64_t));

    GmmAddTilingData tiling{};
    tiling.groupNum = config.groupNum;
    tiling.groupType = GROUP_TYPE_SPLIT_K;
    tiling.groupListType = config.groupListType;
    tiling.singleX = SINGLE_X;
    tiling.singleWeight = config.singleWeight;
    tiling.singleY = config.singleY;
    tiling.hasBias = 0U;
    tiling.weightNoL2Cache = 0U;
    tiling.mTailCnt = 1U;
    tiling.nTailCnt = 1U;
    tiling.m = config.m;
    tiling.n = config.n;
    tiling.k = config.k;
    tiling.baseM = config.baseM;
    tiling.baseN = config.baseN;
    tiling.baseK = config.baseK;
    tiling.stepKa = 1U;
    tiling.stepKb = 1U;
    tiling.dbL0C = 1U;
    device.tiling = std::make_unique<DeviceBuffer>(sizeof(tiling));
    device.tiling->CopyFromHost(&tiling, sizeof(tiling));
    return device;
}

template <typename AType_, bool useUbAdd>
void RunTypedCase(const CaseConfig& config, DeviceInputs& device)
{
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));
    // The inplace-add kernel resolves x/weight/y as raw single-tensor GM pointers (the
    // production aclnn calling convention), so pass the data buffers directly.
    GmmAddKernel<AType_, AscendC::Te::DNExtLayoutPtn, AscendC::Te::NDExtLayoutPtn, useUbAdd>
        <<<config.coreNum, 0, stream>>>(device.x->Get(), device.weight->Get(), device.groupList->Get(), device.y->Get(),
                                        device.tiling->Get());
    ACL_CHECK(aclrtSynchronizeStream(stream));
    ACL_CHECK(aclrtDestroyStream(stream));

    const auto output = device.y->CopyToHost(static_cast<size_t>(config.groupNum) * config.m * config.n * 4U);
    WriteBinary(config.outputPath, output.data(), output.size());
}

template <typename AType_>
void RunLayoutCase(const CaseConfig& config, DeviceInputs& device)
{
    if (config.mode == 1U) {
        RunTypedCase<AType_, true>(config, device);
    } else {
        RunTypedCase<AType_, false>(config, device);
    }
}

void RunCase(CaseConfig& config)
{
    DeviceInputs device = PrepareInputs(config);
    if (config.dtype == "float16") {
        RunLayoutCase<half>(config, device);
    } else if (config.dtype == "bfloat16") {
        RunLayoutCase<bfloat16_t>(config, device);
    } else {
        RunLayoutCase<float>(config, device);
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 16) {
        PrintUsage(argv[0]);
        return 2;
    }

    try {
        CaseConfig config = ParseConfig(argv);
        LoadGroupList(config);
        if (!IsValidConfig(config)) {
            std::cerr << "invalid grouped matmul add case configuration" << std::endl;
            return 2;
        }
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(0));
        RunCase(config);
        ACL_CHECK(aclrtResetDevice(0));
        ACL_CHECK(aclFinalize());
        std::cout << "Grouped matmul add kernel completed, mode=" << (config.mode == 1U ? "ub" : "atomic")
                  << ", groupListType=" << config.groupListType << ", dtype=" << config.dtype
                  << ", result=" << config.outputPath << std::endl;
    } catch (const std::exception& error) {
        std::cerr << "Grouped matmul add example failed: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}
