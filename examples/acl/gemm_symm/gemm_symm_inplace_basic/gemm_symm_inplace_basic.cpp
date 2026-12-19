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
 * @file gemm_symm_inplace_basic.cpp
 * @brief Symmetric GEMM (inplace, input-symmetric) example demonstrating the
 *        ops-tensor Symm kernel interface:
 *
 *          C = alpha * (A_sym @ B) + beta * C
 *
 *        a: (batch, m, m) symmetric; only the fill_mode triangle (incl. the
 *           diagonal) carries valid data, the mirror may be garbage and is
 *           never read.
 *        b: (batch, m, n) dense.
 *        c: (batch, m, n) dense; in-place updated (cIn and c are the same
 *           buffer, matching the aclnn same-address binding).
 *
 * Supported dtypes: float16, bfloat16.
 *
 * This example is the canonical usage of the NEW Symm interfaces:
 *   - Blaze::Gemm::Block::BlockMmad<MatmulSymm<FillMode_, Side_>, ...> (params block/baseN/baseK)
 *   - Blaze::Gemm::Block::BlockSchedulerMatmulSymm<...>     (params block/baseN/isHf32)
 *   - Blaze::Gemm::Kernel::GemmUniversal<..., BlockSchedulerMatmulSymm>
 *
 * NOTE: this example uses the conservative SQUARE L0 tiling (baseN == baseK ==
 * block), which is a valid Symm config and keeps the example portable. The
 * production host tiling (ops-nn GemmSymmInplaceBaseTiling) additionally picks
 * an independent dense baseN and a thinner baseK for large M; set baseN/baseK
 * accordingly to exercise those paths.
 */

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <sys/stat.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

#include "acl/acl.h"
#include "blaze/epilogue/block/block_epilogue_fmm_with_scale_add.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_matmul_symm.h"
#include "blaze/gemm/block/block_scheduler_matmul_symm.h"
#include "blaze/gemm/kernel/kernel_matmul_symm.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "data_utils.h"
#include "kernel_basic_intf.h"
#include "platform/platform_ascendc.h"

/* ========================================================================== */
/* Tiling data (host -> device, single struct)                                */
/* ========================================================================== */

#pragma pack(push, 8)
struct alignas(8) GemmSymmTilingData {
    uint32_t m{0}; // symmetric A edge (== reduction K)
    uint32_t n{0}; // dense output N
    uint32_t k{0}; // == m (reduction over A's shared M axis)
    uint32_t batch{1};
    uint32_t block{16}; // square A edge == baseM == mL1 == kL1 (M grid step)
    uint32_t baseN{16}; // dense output N chunk (N grid step)
    uint32_t baseK{16}; // L0 K step (<= block)
    uint32_t coreNums{1};
    uint32_t pairsPerCore{1};
    float alpha{1.0F};
    float beta{1.0F};
};
#pragma pack(pop)

// Fixed L1 double buffering.
constexpr uint8_t SYMM_L1_STAGES = 2U;

/* ========================================================================== */
/* Device kernel                                                              */
/* ========================================================================== */

template <typename ElementType, uint8_t FillMode_, uint8_t Side_ = Blaze::Gemm::SYMM_SIDE_LEFT>
__global__ __aicore__ void GemmSymmKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cInGM, GM_ADDR cGM, GM_ADDR workspaceGM,
                                          GM_ADDR tilingGM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();

    GemmSymmTilingData t;
    const auto& gmTiling = *reinterpret_cast<__gm__ GemmSymmTilingData*>(tilingGM);
    t.m = gmTiling.m;
    t.n = gmTiling.n;
    t.k = gmTiling.k;
    t.batch = gmTiling.batch;
    t.block = gmTiling.block;
    t.baseN = gmTiling.baseN;
    t.baseK = gmTiling.baseK;
    t.coreNums = gmTiling.coreNums;
    t.pairsPerCore = gmTiling.pairsPerCore;
    t.alpha = gmTiling.alpha;
    t.beta = gmTiling.beta;

    using LayoutA = asc::te::nd_ext_layout_ptn;
    using LayoutB = asc::te::nd_ext_layout_ptn;
    using LayoutC = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulSymm<FillMode_, Side_>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulSymm<ProblemShape>;
    // CType (6th) is the fp32 L0C/UB accumulator; the 8th is the output type.
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, ElementType, LayoutA, ElementType, LayoutB, float,
                                                    LayoutC, ElementType, LayoutC>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFmmWithScaleAdd<DispatchPolicy, ElementType>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    const uint32_t block = t.block;
    const uint32_t baseN = (t.baseN != 0U) ? t.baseN : t.block;
    const uint32_t baseK = (t.baseK != 0U) ? t.baseK : t.block;

    KernelParams params = {{t.m, t.n, t.k, t.batch}, // problemShape
                                                     // mmadParams: symmetric A, dense B, diag workspace; block/baseK
                                                     // are the square A edge and <=block L0 K step.
                           {aGM, bGM, workspaceGM, t.m, block, baseK, SYMM_L1_STAGES, 0UL, t.pairsPerCore},
                           // epilogueParams: x3 == output == C, in-place read of beta*C and overwrite.
                           {cInGM, cGM, t.alpha, t.beta},
                           // schParams: square block (M grid) + independent baseN (N grid), no HF32.
                           {block, baseN, 0U}};
    params.epilogueParams.problemShape = params.problemShape;

    MatmulKernel kernel;
    kernel(params);
}

/* ========================================================================== */
/* Host-side tiling                                                           */
/* ========================================================================== */

struct SymmTiling {
    uint32_t block{16};
    uint32_t baseN{16};
    uint32_t baseK{16};
    uint32_t coreNums{1};
};

static constexpr int64_t BLOCK_16 = 16L;

static uint64_t FloorSqrt16(uint64_t capElems)
{
    uint64_t root = 16;
    while ((root + 16) * (root + 16) <= capElems) {
        root += 16;
    }
    return root;
}

static uint64_t FloorAlign16(uint64_t v) { return std::max<uint64_t>(v / 16UL * 16UL, 16UL); }

static SymmTiling ComputeTiling(const PlatformInfo& platform, size_t dtypeSize, int64_t m, int64_t n)
{
    SymmTiling tiling;
    // Conservative square block: block^2 <= L0C/2 (single fp32 accumulator).
    const uint64_t l0cBlockMax = FloorSqrt16(platform.l0cSize / 2UL / sizeof(float));
    // L1 budget for one double-buffer stage: (block^2 + block*baseN)*dtype <= L1/2.
    const uint64_t l1BlockMax = FloorSqrt16(platform.l1Size / 2UL / (2UL * dtypeSize));
    // L0A budget (block*baseK): with baseK == block -> block^2 <= L0A/2.
    const uint64_t l0BlockMax = FloorSqrt16(platform.l0aSize / 2UL / dtypeSize);
    const uint64_t mAlign = CeilAlign(static_cast<uint64_t>(m), static_cast<uint64_t>(BLOCK_16));
    const uint64_t hardCap = std::min({mAlign, l0cBlockMax, l1BlockMax, l0BlockMax});
    tiling.block = static_cast<uint32_t>(std::max<uint64_t>(std::min<uint64_t>(128UL, hardCap), 16UL));
    // Conservative square schedule (see file header note). baseN clamped to n.
    const uint64_t nAlign = CeilAlign(static_cast<uint64_t>(n), static_cast<uint64_t>(BLOCK_16));
    tiling.baseN = static_cast<uint32_t>(std::min<uint64_t>(tiling.block, std::max<uint64_t>(nAlign, 16UL)));
    tiling.baseK = tiling.block;
    tiling.coreNums = static_cast<uint32_t>(platform.aicNum);
    return tiling;
}

// Diagonal-workspace sizing: mirror the kernel/tiling core-local scheme. Each
// mix core builds pairsPerCore diagonal images of block^2 elements.
static uint64_t PairsPerCore(int64_t m, int64_t n, int64_t batch, uint64_t block, uint64_t baseN, uint64_t coreNums)
{
    const uint64_t mBlocks = (m + block - 1) / block;
    const uint64_t nBlocks = (n + baseN - 1) / baseN;
    const uint64_t slots = mBlocks * nBlocks * std::max<int64_t>(batch, 1);
    const uint64_t used = std::min<uint64_t>(slots, coreNums == 0 ? 1 : coreNums);
    const uint64_t tpc = used == 0 ? 0 : (slots + used - 1) / used;
    uint64_t pairsPerCore = 1;
    for (uint64_t c = 0; c < used; ++c) {
        const uint64_t s = c * tpc;
        if (s >= slots) {
            break;
        }
        const uint64_t e = std::min(s + tpc, slots) - 1;
        const uint64_t cnt = (e / nBlocks) - (s / nBlocks) + 1;
        pairsPerCore = std::max(pairsPerCore, cnt);
    }
    return pairsPerCore;
}

/* ========================================================================== */
/* CLI argument parsing                                                       */
/* ========================================================================== */

struct CliArgs {
    int64_t m{0};
    int64_t n{0};
    int64_t batch{1};
    double alpha{1.0};
    double beta{1.0};
    std::string dtype{"float16"};
    std::string fill{"up"}; // up | low
};

static bool ParseCliArgs(int argc, const char** argv, CliArgs& args)
{
    if (argc < 3) {
        std::cerr << "Error: Missing required arguments.\n";
        std::cerr << "Usage: " << argv[0] << " <m> <n> [batch] [alpha] [beta] [dtype] [fill]\n";
        return false;
    }
    args.m = std::atoll(argv[1]);
    args.n = std::atoll(argv[2]);
    if (argc >= 4) {
        args.batch = std::atoll(argv[3]);
    }
    if (argc >= 5) {
        args.alpha = std::atof(argv[4]);
    }
    if (argc >= 6) {
        args.beta = std::atof(argv[5]);
    }
    if (argc >= 7) {
        args.dtype = argv[6];
    }
    if (argc >= 8) {
        args.fill = argv[7];
    }
    if (args.m <= 0 || args.n <= 0 || args.batch <= 0) {
        std::cerr << "Error: m, n and batch must be positive integers.\n";
        return false;
    }
    if (args.dtype != "float16" && args.dtype != "bfloat16") {
        std::cerr << "Error: dtype must be float16 or bfloat16 (got '" << args.dtype << "')\n";
        return false;
    }
    if (args.fill != "up" && args.fill != "low") {
        std::cerr << "Error: fill must be up or low (got '" << args.fill << "')\n";
        return false;
    }
    return true;
}

/* ========================================================================== */
/* Host-side runner                                                           */
/* ========================================================================== */

static void Run(const CliArgs& args)
{
    aclrtStream stream{nullptr};

    PlatformInfo platform;
    if (!InitPlatformInfo(platform)) {
        std::cerr << "Failed to init platform info" << std::endl;
        return;
    }
    if (platform.aicNum == 0 || platform.aivNum != platform.aicNum * 2) {
        std::cerr << "GemmSymm requires a MIX 1 AIC : 2 AIV device (aicNum=" << platform.aicNum
                  << ", aivNum=" << platform.aivNum << ")" << std::endl;
        return;
    }

    size_t dtypeSize = (args.dtype == "bfloat16") ? sizeof(bfloat16_t) : sizeof(half);
    SymmTiling tiling = ComputeTiling(platform, dtypeSize, args.m, args.n);
    int64_t blockNum = static_cast<int64_t>(tiling.coreNums);

    ACLDeviceGuard guard(stream);

    const size_t sizeA = static_cast<size_t>(args.batch) * args.m * args.m * dtypeSize;
    const size_t sizeB = static_cast<size_t>(args.batch) * args.m * args.n * dtypeSize;
    const size_t sizeC = static_cast<size_t>(args.batch) * args.m * args.n * dtypeSize;
    const uint64_t ppu = PairsPerCore(args.m, args.n, args.batch, tiling.block, tiling.baseN, tiling.coreNums);
    const size_t sizeWorkspace = static_cast<size_t>(tiling.coreNums) * ppu * tiling.block * tiling.block * dtypeSize;

    const std::string inputDir = "./input";
    const std::string outputDir = "./output";

    struct stat st;
    const std::string pathA = inputDir + "/input_a.bin";
    const std::string pathB = inputDir + "/input_b.bin";
    const std::string pathC = inputDir + "/input_c.bin";
    if (stat(pathA.c_str(), &st) != 0 || stat(pathB.c_str(), &st) != 0 || stat(pathC.c_str(), &st) != 0) {
        std::cerr << "Input files not found: " << pathA << " / " << pathB << " / " << pathC << std::endl;
        return;
    }

    std::vector<uint8_t> hostA(sizeA);
    std::vector<uint8_t> hostB(sizeB);
    std::vector<uint8_t> hostC(sizeC);
    if (!ReadFile(pathA, hostA.data(), sizeA) || !ReadFile(pathB, hostB.data(), sizeB) ||
        !ReadFile(pathC, hostC.data(), sizeC)) {
        std::cerr << "Failed to read inputs" << std::endl;
        return;
    }

    uint8_t* deviceA{nullptr};
    uint8_t* deviceB{nullptr};
    uint8_t* deviceC{nullptr};
    uint8_t* deviceWorkspace{nullptr};
    uint8_t* deviceTiling{nullptr};

    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC), sizeC, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceWorkspace), sizeWorkspace, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(
        aclrtMalloc(reinterpret_cast<void**>(&deviceTiling), sizeof(GemmSymmTilingData), ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, hostA.data(), sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, hostB.data(), sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(deviceC, sizeC, hostC.data(), sizeC, ACL_MEMCPY_HOST_TO_DEVICE));

    GemmSymmTilingData tilingData;
    tilingData.m = static_cast<uint32_t>(args.m);
    tilingData.n = static_cast<uint32_t>(args.n);
    tilingData.k = static_cast<uint32_t>(args.m); // reduction == A's symmetric axis
    tilingData.batch = static_cast<uint32_t>(args.batch);
    tilingData.block = tiling.block;
    tilingData.baseN = tiling.baseN;
    tilingData.baseK = tiling.baseK;
    tilingData.coreNums = tiling.coreNums;
    tilingData.pairsPerCore = static_cast<uint32_t>(ppu);
    tilingData.alpha = static_cast<float>(args.alpha);
    tilingData.beta = static_cast<float>(args.beta);
    ACL_CHECK(aclrtMemcpy(deviceTiling, sizeof(GemmSymmTilingData), &tilingData, sizeof(GemmSymmTilingData),
                          ACL_MEMCPY_HOST_TO_DEVICE));

    std::cout << "============================================================" << std::endl;
    std::cout << "  GemmSymm Inplace Basic — Execution Summary" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "  Shape     : batch=" << args.batch << ", m=" << args.m << ", n=" << args.n
              << ", k(reduce)=" << args.m << std::endl;
    std::cout << "  Dtype     : " << args.dtype << std::endl;
    std::cout << "  fill      : " << args.fill << std::endl;
    std::cout << "  alpha/beta: " << args.alpha << " / " << args.beta << std::endl;
    std::cout << "  block     : " << tiling.block << std::endl;
    std::cout << "  baseN     : " << tiling.baseN << std::endl;
    std::cout << "  baseK     : " << tiling.baseK << std::endl;
    std::cout << "  coreNums  : " << tiling.coreNums << " (MIX 1 AIC : 2 AIV)" << std::endl;
    std::cout << "  workspace : " << sizeWorkspace << " bytes (ppu=" << ppu << ")" << std::endl;
    std::cout << "============================================================" << std::endl;

    // cIn and c bind the same buffer: in-place update. fill mode is a
    // dispatch-policy template parameter, selected at launch (not in tiling data).
    constexpr uint8_t kFillUp = static_cast<uint8_t>(Blaze::Gemm::SYRK_FILL_MODE_UP);
    constexpr uint8_t kFillLow = static_cast<uint8_t>(Blaze::Gemm::SYRK_FILL_MODE_LOW);
    if (args.dtype == "bfloat16") {
        if (args.fill == "low") {
            GemmSymmKernel<bfloat16_t, kFillLow>
                <<<blockNum, 0, stream>>>(deviceA, deviceB, deviceC, deviceC, deviceWorkspace, deviceTiling);
        } else {
            GemmSymmKernel<bfloat16_t, kFillUp>
                <<<blockNum, 0, stream>>>(deviceA, deviceB, deviceC, deviceC, deviceWorkspace, deviceTiling);
        }
    } else {
        if (args.fill == "low") {
            GemmSymmKernel<half, kFillLow>
                <<<blockNum, 0, stream>>>(deviceA, deviceB, deviceC, deviceC, deviceWorkspace, deviceTiling);
        } else {
            GemmSymmKernel<half, kFillUp>
                <<<blockNum, 0, stream>>>(deviceA, deviceB, deviceC, deviceC, deviceWorkspace, deviceTiling);
        }
    }

    ACL_CHECK(aclrtSynchronizeStream(stream));
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, deviceC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));

    const std::string outPath = outputDir + "/npu_out.bin";
    if (!WriteFile(outPath, hostC.data(), sizeC)) {
        std::cerr << "Failed to write output" << std::endl;
    }

    ACL_CHECK(aclrtFree(deviceA));
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceC));
    ACL_CHECK(aclrtFree(deviceWorkspace));
    ACL_CHECK(aclrtFree(deviceTiling));
}

int main(int argc, const char** argv)
{
    CliArgs args;
    if (!ParseCliArgs(argc, argv, args)) {
        return 1;
    }
    Run(args);
    return 0;
}
