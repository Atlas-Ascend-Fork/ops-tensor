/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file matmul_emu_bf16x9.cpp
 * \brief Direct-invoke example of the FP32-emulated BF16x9 matmul
 *        (C = A . B, all FP32 row-major) on the MIX 1 AIC : 2 AIV topology:
 *        AIV split -> workspace GM -> AIC 9-mmad -> workspace GM -> AIV merge,
 *        phase-synchronized by SyncAll full-core barriers (serial three-phase).
 *
 *        Usage: ./matmul_emu_bf16x9 <m> <k> <n> [kSplit] [singleKT] [baseM] [baseN] [kL1] [transX]
 *          [transW] [bias] [accCnt]
 *          m/k/n are any positive ints (set_copy_pad_val handles alignment);
 *          singleKT=0 (whole group
 *          per gemm chunk), baseM/baseN/kL1 = 128/128/64 (saturates L0C),
 *          accCnt=1 (GM accumulator chains per bucket, summed exactly in the
 *          merge), transX/transW accept true/false or 0/1 (row-major sources by
 *          default). transX=1 feeds x as the (k, m) storage of A^T (dn path),
 *          transW=1 feeds w as the (n, k) storage of B^T. bias is the bias size
 *          (0 or n). The tile must satisfy the on-chip budgets (see
 *          block_mmad_matmul_fp32_emu_bf16x9.h); the output is verified against a host
 *          FP64 reference GEMM (rtol 2e-4, atol 2e-3), then timed over
 *          EMU_WARMUP (3) + EMU_ITERS (10) launch+sync iterations (e2e);
 *          EMU_VERIFY=0 skips the CPU golden, EMU_DUMP_C=<file> writes the
 *          fp32 C for offline evaluation, EMU_INPUT=ref generates the
 *          bf16x9_fused_host.cpp LCG inputs (identical data for A/B sweeps),
 *          EMU_DATA_MODE selects the input distribution (0 uniform, 1 wide
 *          dynamic range, 2/3 tiny, 4 tiny-A / 5 tiny-B subnormal-residual
 *          regimes). The kernel uses the lossless normalized split (3 scale
 *          buckets, C = acc0 + acc1*2^-8 + acc2*2^-16).
 *          The last output line is a
 *          parseable "RESULT pass= time_ms= best_ms= tflops= tile= ..." record.
 *          Inputs come from ./input/{input_a,input_b,bias}.bin when those files
 *          exist (the run.sh CSV framework, whose gen_data.py writes them in
 *          storage order); otherwise they are generated as above. The FP32 C is
 *          always written to ./output/npu_out.bin for the framework's verify.
 */

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <sys/stat.h>

#include "acl/acl.h"
#include "blaze/epilogue/block/block_epilogue_fp32_emu_bf16.h"
#include "blaze/gemm/block/block_mmad_matmul_fp32_emu_bf16x9.h"
#include "blaze/gemm/block/block_scheduler_matmul_fp32_emu_bf16.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/common_utils.h"
#include "data_utils.h"
#include "kernel_basic_intf.h"
#include "platform/platform_ascendc.h"
#include "pto/common/kernel_meta.hpp"

/* ========================================================================== */
/* Tiling contract (host side of the kernel workspace layout)              */
/* ========================================================================== */

// Host-side defaults of this example (the kernel takes the tile geometry from
// the tiling data; these back the CLI fallbacks and the struct defaults).
constexpr uint32_t DEFAULT_BASE_M = 128U;
constexpr uint32_t DEFAULT_BASE_N = 128U;
constexpr uint32_t DEFAULT_K_L1 = 64U;
constexpr uint32_t BASEK_MAX = 64U; // default and device-verified cap of the K per L0 beat

// On-chip resource sizes and alignment rules behind the tile-geometry rules
// below (the kernel budgets are documented in block_mmad_matmul_fp32_emu_bf16x9.h).
constexpr uint32_t BF16_SIZE = 2U;               // bytes per bf16 element
constexpr uint32_t FP32_SIZE = 4U;               // bytes per fp32 element
constexpr uint32_t BASIC_BLOCK = 16U;            // cube fractal edge: baseM/baseN/kL1 and baseK are 16-multiples
constexpr uint32_t DOUBLE_BUFFER = 2U;           // the gemm block double-buffers its L1 segment slots
constexpr uint32_t L0A_L0B_BYTES = 64U * 1024U;  // L0A / L0B size of one AIC core
constexpr uint32_t L0C_BYTES = 256U * 1024U;     // L0C size of one AIC core
constexpr uint32_t L1_BYTES = 512U * 1024U;      // L1 size of one AIC core
constexpr uint32_t UB_BYTES = 248U * 1024U;      // UB size of one AIV context
constexpr uint32_t PROLOGUE_BYTES_PER_ELEM = 6U; // prologue UB per tile element: fp32 input + bf16 output
constexpr uint32_t BASEK_ALIGN_BYTES = 256U;     // baseK floor alignment (256B of bf16 = 128 elements)
constexpr uint32_t BASEK_ALIGN_ELEMS = BASEK_ALIGN_BYTES / BF16_SIZE;
constexpr uint32_t BASEK_CANDIDATES[] = {128U, 64U, 32U, 16U}; // baseK ladder when below the alignment
constexpr uint32_t AIV_PER_AIC = 2U;                           // MIX_AIC_1_2 launch: two AIV lanes per AIC core
constexpr size_t MIN_ALLOC_BYTES = 8U;                         // aclrtMalloc rejects size 0
constexpr int64_t GUARD_ROWS = 64;                             // >= the largest merge strip (baseM / 2)
constexpr uint8_t GUARD_BYTE = 0x5AU;                          // canary of the guard after the output

// Golden comparison and report limits of the example.
constexpr double GOLDEN_ATOL = 2e-3;             // NPU bf16x9 result vs the CPU FP64 reference
constexpr double GOLDEN_RTOL = 2e-4;             // tolerance = ATOL + RTOL*|ref|
constexpr double REF_DENOMINATOR_FLOOR = 1e-300; // guards the relative error against a zero reference
constexpr size_t MAX_PRINTED_MISMATCHES = 8U;    // per-mismatch print limit
constexpr uint32_t DEFAULT_WARMUP = 3U;          // EMU_WARMUP default
constexpr uint32_t DEFAULT_ITERS = 10U;          // EMU_ITERS default

// Tiling block handed to the kernel through a GM pointer: 8-byte packed and
// aligned so the kernel sees the same layout. Every fixed quantity (tile
// geometry and counts, tails, K split, chunk schedule, workspace strides and
// region bases) is precomputed here; the kernel scheduler only decodes the
// per-core, per-round addresses from it.
#pragma pack(push, 8)
struct alignas(8) EmuBf16x9TilingData {
    int64_t m{0};
    int64_t n{0};
    int64_t k{0};
    Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<asc::te::shape<int64_t, int64_t, int64_t, int64_t>>::Params
        sched{};
    uint32_t stepK{0};          // L0 beats per L1 segment = kL1/baseK
    uint32_t baseK{0};          // K per L0 beat (L1 -> L0A/L0B)
    uint32_t chunkCount{0};     // L0C chunks of a full K group (merge schedule)
    uint32_t lastChunkCount{0}; // L0C chunks of the last K group
    uint64_t compStrideA{0};
    uint64_t compStrideB{0};
    uint64_t offAcc[Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT]{0};
    uint8_t transX{0};
    uint8_t transW{0};
    uint8_t hasBias{0};
};
#pragma pack(pop)

static uint32_t EmuDivCeilH(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

static uint32_t EmuEnvUint(const char* name, uint32_t defaultVal)
{
    const char* v = std::getenv(name);
    return (v == nullptr || v[0] == '\0') ? defaultVal : static_cast<uint32_t>(std::atoi(v));
}

// baseK (K per L1 -> L0 beat) of the user tile, the host tiling rule (ASWT
// GetBaseK on the resident L0A/L0B slots): the component slots of
// max(baseM, baseN) x baseK bf16 must fit L0A/L0B; baseK is floor-aligned to
// BASEK_ALIGN_BYTES, else the first ladder value that fits, capped at the
// device-verified beat, CeilAlign(k, BASIC_BLOCK) and kL1.
static uint32_t EmuPickBaseKH(uint32_t baseM, uint32_t baseN, uint32_t kL1, int64_t k)
{
    constexpr uint32_t baseKMax = BASEK_MAX;
    constexpr uint32_t beatSlotBytes = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * BF16_SIZE;
    const uint32_t maxBaseK = L0A_L0B_BYTES / beatSlotBytes / std::max(baseM, baseN);
    const uint32_t kCeil = EmuDivCeilH(static_cast<uint32_t>(k), BASIC_BLOCK) * BASIC_BLOCK;
    uint32_t baseK = 0U;
    if (maxBaseK * BF16_SIZE >= BASEK_ALIGN_BYTES) {
        baseK = maxBaseK / BASEK_ALIGN_ELEMS * BASEK_ALIGN_ELEMS;
    } else {
        for (const uint32_t candidate : BASEK_CANDIDATES) {
            if (maxBaseK >= candidate) {
                baseK = candidate;
                break;
            }
        }
    }
    return std::max(std::min({baseK, kCeil, kL1, baseKMax}), BASIC_BLOCK);
}

// On-chip budgets of the tile geometry (see block_mmad_matmul_fp32_emu_bf16x9.h): the gemm
// block streams L1 -> L0 in baseK-sized beats (stepK per kL1), so L0A/L0B bound only the beat; the L1
// double buffer (component slots x 2) and the prologue UB bound the tile.
static bool EmuCheckTileH(uint32_t baseM, uint32_t baseN, uint32_t kL1, uint32_t baseK)
{
    if (baseM == 0U || baseN == 0U || kL1 == 0U) {
        return false;
    }
    if (baseM % BASIC_BLOCK != 0U || baseN % BASIC_BLOCK != 0U || kL1 % BASIC_BLOCK != 0U) {
        return false;
    }
    // L0C: MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT fp32 buckets per tile.
    const uint64_t l0cTileCap = L0C_BYTES / (FP32_SIZE * Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT);
    if (static_cast<uint64_t>(baseM) * baseN > l0cTileCap) {
        return false;
    }
    // L0A/L0B: one baseK-wide beat slot per component.
    const uint64_t l0BeatCap = L0A_L0B_BYTES / (Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * BF16_SIZE);
    if (static_cast<uint64_t>(baseM) * baseK > l0BeatCap || static_cast<uint64_t>(baseK) * baseN > l0BeatCap) {
        return false;
    }
    // L1: component slots of A and B, double buffered.
    const uint64_t l1Slots = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * DOUBLE_BUFFER;
    if (l1Slots * (static_cast<uint64_t>(baseM) * kL1 + static_cast<uint64_t>(kL1) * baseN) * BF16_SIZE > L1_BYTES) {
        return false;
    }
    // Prologue UB: fp32 input + bf16 output of the larger tile kind.
    const uint64_t tileElems = std::max(static_cast<uint64_t>(baseM) * kL1, static_cast<uint64_t>(kL1) * baseN);
    if (PROLOGUE_BYTES_PER_ELEM * tileElems > UB_BYTES) {
        return false;
    }
    return true;
}

// Host tiling: every fixed quantity the kernel needs (scheduler params, the gemm
// beat/chunk helpers and the merge schedule). K split -> actual group parameters:
// kSplit clamps to [1, kCnt], kLen segments per group, the last group may be
// shorter; the chunk schedule is singleKT clamped per group kind.
template <class TilingData>
static void EmuMakeParamsH(TilingData& t, uint32_t kSplit, uint32_t singleKT, uint32_t baseM, uint32_t baseN,
                           uint32_t kL1, uint32_t baseK, uint32_t accCnt)
{
    auto& p = t.sched;
    p.baseM = baseM;
    p.baseN = baseN;
    p.kL1 = kL1;
    p.mCnt = EmuDivCeilH(static_cast<uint32_t>(t.m), baseM);
    p.nCnt = EmuDivCeilH(static_cast<uint32_t>(t.n), baseN);
    p.kCnt = EmuDivCeilH(static_cast<uint32_t>(t.k), kL1);
    p.mTail = static_cast<uint32_t>(t.m) - (p.mCnt - 1U) * baseM;
    p.nTail = static_cast<uint32_t>(t.n) - (p.nCnt - 1U) * baseN;
    p.kTail = static_cast<uint32_t>(t.k) - (p.kCnt - 1U) * kL1;
    uint32_t ks = (kSplit == 0U) ? 1U : kSplit; // 0 -> a single K group
    if (ks > p.kCnt) {
        ks = p.kCnt;
    }
    if (ks == 0U) {
        ks = 1U;
    }
    p.kLen = EmuDivCeilH(p.kCnt, ks);
    p.gCnt = EmuDivCeilH(p.kCnt, p.kLen);
    p.kLastLen = p.kCnt - (p.gCnt - 1U) * p.kLen;
    p.accCnt = (accCnt == 0U) ? 1U : accCnt;
    // singleKT = kL1 segments per L0C chunk, 0 = whole group; clamped per group kind.
    p.chunkSegs = (singleKT == 0U || singleKT > p.kLen) ? p.kLen : singleKT;
    p.lastChunkSegs = (singleKT == 0U || singleKT > p.kLastLen) ? p.kLastLen : singleKT;
    t.chunkCount = EmuDivCeilH(p.kLen, p.chunkSegs);
    t.lastChunkCount = EmuDivCeilH(p.kLastLen, p.lastChunkSegs);
    p.teA = static_cast<uint64_t>(baseM) * kL1;
    p.teB = static_cast<uint64_t>(kL1) * baseN;
    p.teC = static_cast<uint64_t>(baseM) * baseN;
    p.gSpan = static_cast<uint64_t>(p.mCnt) * p.nCnt * p.teC;
    p.chainSpan = static_cast<uint64_t>(p.gCnt) * p.gSpan;
    p.compStrideA = static_cast<uint64_t>(p.mCnt) * p.kCnt * p.teA;
    p.compStrideB = static_cast<uint64_t>(p.kCnt) * p.nCnt * p.teB;
    p.stripRows = baseM / Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE;
    p.stripElems = p.stripRows * baseN;
    p.lastStrip0Rows = std::min<uint32_t>(p.stripRows, p.mTail);
    p.lastStrip1Rows = (p.mTail > p.stripRows) ? p.mTail - p.stripRows : 0U;
    // Workspace regions: [A0 | A1 | A2 | B0 | B1 | B2] bf16, then the fp32 buckets.
    const uint64_t aRegion = static_cast<uint64_t>(p.mCnt) * p.kCnt * p.teA;
    const uint64_t bRegion = static_cast<uint64_t>(p.kCnt) * p.nCnt * p.teB;
    p.offA0 = 0U;
    p.offB0 = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * aRegion;
    const uint64_t compBytes = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * (aRegion + bRegion) * BF16_SIZE;
    const uint64_t offAcc0 = compBytes / FP32_SIZE;
    for (uint32_t j = 0U; j < Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT; ++j) {
        t.offAcc[j] = offAcc0 + static_cast<uint64_t>(j) * p.accCnt * p.gCnt * p.gSpan;
    }
    t.stepK = kL1 / baseK;
    t.baseK = baseK;
    t.compStrideA = p.compStrideA;
    t.compStrideB = p.compStrideB;
}

// Workspace bytes: bf16 component region + fp32 MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT-bucket accumulator region.
template <class TilingData>
static uint64_t EmuWksBytesH(const TilingData& t)
{
    const auto& p = t.sched;
    const uint64_t compBytes = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT *
                               (static_cast<uint64_t>(p.mCnt) * p.kCnt * p.teA +
                                static_cast<uint64_t>(p.kCnt) * p.nCnt * p.teB) *
                               BF16_SIZE;
    const uint64_t accBytes = static_cast<uint64_t>(p.accCnt) * p.gCnt * p.mCnt * p.nCnt *
                              Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT * p.teC * FP32_SIZE;
    return compBytes + accBytes;
}

/* ========================================================================== */
/* Device-side kernel                                                         */
/* ========================================================================== */

// MIX mixed deployment meta: ktype=MIX_AIC_MAIN, task ration 1 AIC : 2 AIV.
// The SyncAll hardware barrier requires this registration (the bf16x9_fused
// reference convention; the emu_syncall_probe mode 9 verified it).
PTO_SYNCALL_MIX_AIC_KERNEL_META(emu_meta_no_match, 1, 2);

__global__ __aicore__ void matmul_emu_bf16x9_kernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                    GM_ADDR wksGM, GM_ADDR tilingGM)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();

    // Copy the __gm__ tiling fields to local scalars before building params.
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using SchedulerT = Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<ProblemShape>;
    EmuBf16x9TilingData t;
    const auto& gmTiling = *reinterpret_cast<const __gm__ EmuBf16x9TilingData*>(tilingGM);
    t.m = gmTiling.m;
    t.n = gmTiling.n;
    t.k = gmTiling.k;
    {
        auto& p = t.sched;
        const auto& g = gmTiling.sched;
        p.baseM = g.baseM;
        p.baseN = g.baseN;
        p.kL1 = g.kL1;
        p.mCnt = g.mCnt;
        p.nCnt = g.nCnt;
        p.kCnt = g.kCnt;
        p.mTail = g.mTail;
        p.nTail = g.nTail;
        p.kTail = g.kTail;
        p.kLen = g.kLen;
        p.kLastLen = g.kLastLen;
        p.gCnt = g.gCnt;
        p.accCnt = g.accCnt;
        p.chunkSegs = g.chunkSegs;
        p.lastChunkSegs = g.lastChunkSegs;
        p.teA = g.teA;
        p.teB = g.teB;
        p.teC = g.teC;
        p.gSpan = g.gSpan;
        p.chainSpan = g.chainSpan;
        p.compStrideA = g.compStrideA;
        p.compStrideB = g.compStrideB;
        p.stripRows = g.stripRows;
        p.stripElems = g.stripElems;
        p.lastStrip0Rows = g.lastStrip0Rows;
        p.lastStrip1Rows = g.lastStrip1Rows;
        p.offA0 = g.offA0;
        p.offB0 = g.offB0;
        p.transA = gmTiling.transX != 0;
        p.transB = gmTiling.transW != 0;
    }
    t.stepK = gmTiling.stepK;
    t.baseK = gmTiling.baseK;
    t.chunkCount = gmTiling.chunkCount;
    t.lastChunkCount = gmTiling.lastChunkCount;
    t.compStrideA = gmTiling.compStrideA;
    t.compStrideB = gmTiling.compStrideB;
    for (uint32_t j = 0U; j < Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT; ++j) {
        t.offAcc[j] = gmTiling.offAcc[j];
    }
    t.transX = gmTiling.transX;
    t.transW = gmTiling.transW;
    t.hasBias = gmTiling.hasBias;

    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using LayoutND = asc::te::nd_layout_ptn;
    using LayoutDN = asc::te::dn_ext_layout_ptn;

// The example passes the bias GM address alongside the tiled kernel args.
#define MATMUL_EMU_BF16X9_LAUNCH(x, w, bias, y, wks, tiling) \
    matmul_emu_bf16x9_kernel<<<blockNum, 0, stream>>>(x, w, bias, y, wks, tiling)

#define MATMUL_EMU_BF16X9_DISPATCH(layoutA, layoutB)                                                              \
    do {                                                                                                          \
        using MmadT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulFp32EmuBf16Policy, float, layoutA, float,  \
                                                    layoutB, float, LayoutND, float, LayoutND>;                   \
        using EpilogueT = Blaze::Epilogue::Block::BlockEpilogueFp32EmuBf16<Blaze::Gemm::MatmulFp32EmuBf16Policy>; \
        using KernelT = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, MmadT, EpilogueT, SchedulerT>;           \
        typename KernelT::Params params{};                                                                        \
        params.problemShape = ProblemShape{t.m, t.n, t.k, 1};                                                     \
        params.biasGmAddr = (t.hasBias != 0) ? biasGM : nullptr;                                                  \
        params.schedulerParams = t.sched;                                                                         \
        params.prologueParams.aGmAddr = aGM;                                                                      \
        params.prologueParams.bGmAddr = bGM;                                                                      \
        params.prologueParams.wksGmAddr = wksGM;                                                                  \
        params.blockMmadParams.wksGmAddr = wksGM;                                                                 \
        params.blockMmadParams.baseM = t.sched.baseM;                                                             \
        params.blockMmadParams.baseN = t.sched.baseN;                                                             \
        params.blockMmadParams.kL1 = t.sched.kL1;                                                                 \
        params.blockMmadParams.baseK = t.baseK;                                                                   \
        params.blockMmadParams.stepK = t.stepK;                                                                   \
        params.blockMmadParams.accCnt = t.sched.accCnt;                                                           \
        params.blockMmadParams.teA = t.sched.teA;                                                                 \
        params.blockMmadParams.teB = t.sched.teB;                                                                 \
        params.blockMmadParams.compStrideA = t.compStrideA;                                                       \
        params.blockMmadParams.compStrideB = t.compStrideB;                                                       \
        params.blockMmadParams.offAcc0 = t.offAcc[0];                                                             \
        params.blockMmadParams.offAcc1 = t.offAcc[1];                                                             \
        params.blockMmadParams.offAcc2 = t.offAcc[2];                                                             \
        params.epilogueParams.wksGmAddr = wksGM;                                                                  \
        params.epilogueParams.cGmAddr = cGM;                                                                      \
        params.epilogueParams.baseN = t.sched.baseN;                                                              \
        params.epilogueParams.stripRows = t.sched.stripRows;                                                      \
        params.epilogueParams.gCnt = t.sched.gCnt;                                                                \
        params.epilogueParams.accCnt = t.sched.accCnt;                                                            \
        params.epilogueParams.chunkCount = t.chunkCount;                                                          \
        params.epilogueParams.lastChunkCount = t.lastChunkCount;                                                  \
        params.epilogueParams.gSpan = t.sched.gSpan;                                                              \
        params.epilogueParams.chainSpan = t.sched.chainSpan;                                                      \
        params.epilogueParams.offAcc0 = t.offAcc[0];                                                              \
        params.epilogueParams.offAcc1 = t.offAcc[1];                                                              \
        params.epilogueParams.offAcc2 = t.offAcc[2];                                                              \
        KernelT kernel;                                                                                           \
        kernel(params);                                                                                           \
    } while (0)

    if (t.transX == 0 && t.transW == 0) {
        MATMUL_EMU_BF16X9_DISPATCH(LayoutND, LayoutND);
    } else if (t.transX == 0 && t.transW != 0) {
        MATMUL_EMU_BF16X9_DISPATCH(LayoutND, LayoutDN);
    } else if (t.transX != 0 && t.transW == 0) {
        MATMUL_EMU_BF16X9_DISPATCH(LayoutDN, LayoutND);
    } else {
        MATMUL_EMU_BF16X9_DISPATCH(LayoutDN, LayoutDN);
    }
#undef MATMUL_EMU_BF16X9_DISPATCH
}

/* ========================================================================== */
/* Host-side runner                                                           */
/* ========================================================================== */

// Accepts the CSV framework's true/false and the manual 0/1 spelling.
static bool ParseBool(const char* s)
{
    const std::string str(s);
    return str == "true" || str == "1" || str == "True";
}

static bool VerifyAgainstReference(const std::vector<float>& a, const std::vector<float>& b,
                                   const std::vector<float>& bias, const std::vector<float>& c, int64_t m, int64_t n,
                                   int64_t k)
{
    const double absTol = GOLDEN_ATOL;
    const double relTol = GOLDEN_RTOL;
    size_t mismatches = 0;
    double maxAbsErr = 0.0;
    double maxRelErr = 0.0;
    double sumRel = 0.0;
    // Golden accumulates in FP64: the reported error is the kernel's true
    // error, not the reference's own FP32 rounding.
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double ref = static_cast<double>(bias[static_cast<size_t>(j)]);
            for (int64_t p = 0; p < k; ++p) {
                ref += static_cast<double>(a[static_cast<size_t>(i) * k + p]) *
                       static_cast<double>(b[static_cast<size_t>(p) * n + j]);
            }
            const size_t idx = static_cast<size_t>(i) * n + j;
            const float got = c[idx];
            const double err = std::fabs(static_cast<double>(got) - ref);
            const double rel = err / std::max(std::fabs(ref), REF_DENOMINATOR_FLOOR);
            maxAbsErr = std::max<double>(maxAbsErr, err);
            maxRelErr = std::max<double>(maxRelErr, rel);
            sumRel += rel;
            const double tol = absTol + relTol * std::fabs(ref);
            if (!std::isfinite(got) || err > tol) {
                if (mismatches < MAX_PRINTED_MISMATCHES) {
                    std::cerr << "  mismatch (" << i << "," << j << "): got=" << got << " ref=" << ref << std::endl;
                }
                ++mismatches;
            }
        }
    }
    const double meanRel = sumRel / (static_cast<double>(m) * static_cast<double>(n));
    std::cout.precision(6);
    std::cout << "  max abs error: " << std::scientific << maxAbsErr << ", max rel error: " << maxRelErr
              << ", mean rel error: " << meanRel << ", mismatches: " << mismatches << "/" << m * n << std::endl;
    return mismatches == 0;
}

static int Run(int64_t m, int64_t k, int64_t n, uint32_t kSplit, uint32_t singleKT, uint32_t baseM, uint32_t baseN,
               uint32_t kL1, uint32_t baseK, uint32_t accCnt, bool transX, bool transW, int64_t bias)
{
    aclrtStream stream{nullptr};

    PlatformInfo platform;
    if (!InitPlatformInfo(platform)) {
        std::cerr << "Failed to init platform info" << std::endl;
        return 1;
    }
    if (platform.aicNum == 0 || platform.aivNum != platform.aicNum * AIV_PER_AIC) {
        std::cerr << "matmul_emu_bf16x9 requires a MIX 1 AIC : 2 AIV device (aicNum=" << platform.aicNum
                  << ", aivNum=" << platform.aivNum << ")" << std::endl;
        return 1;
    }
    const bool useBias = bias > 0;

    const int64_t blockNum = static_cast<int64_t>(platform.aicNum);
    EmuBf16x9TilingData layout;
    layout.m = m;
    layout.n = n;
    layout.k = k;
    EmuMakeParamsH(layout, kSplit, singleKT, baseM, baseN, kL1, baseK, accCnt);
    const uint64_t wksBytes = EmuWksBytesH(layout);

    ACLDeviceGuard guard(stream);

    const size_t sizeA = static_cast<size_t>(m) * k * sizeof(float);
    const size_t sizeB = static_cast<size_t>(k) * n * sizeof(float);
    const size_t sizeC = static_cast<size_t>(m) * n * sizeof(float);

    // Deterministic xorshift generator: <random> pulls libm symbols that the
    // bisheng host link does not resolve. EMU_INPUT=ref switches to the
    // bf16x9_fused_host.cpp LCG (same seeds) so both kernels see identical data.
    const bool refInput = (std::getenv("EMU_INPUT") != nullptr && std::getenv("EMU_INPUT")[0] == 'r');
    // Fixed seeds: every run sees identical data, so A/B sweeps compare like
    // with like.
    constexpr uint32_t SEED = 42U;
    constexpr uint32_t SEED_A = 20260101U;
    constexpr uint32_t SEED_B = 20261031U;
    uint32_t seed = SEED;
    uint32_t seedA = SEED_A;
    uint32_t seedB = SEED_B;
    // xorshift32 (standard shifts 13/17/5) mapped to uniform [-1, 1) in 1e-6 steps.
    auto nextUniform = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<float>(seed % 2000001U) / 1000000.0F - 1.0F;
    };
    // Numerical-Recipes LCG, bit-identical to bf16x9_fused_host.cpp (EMU_INPUT=ref).
    auto nextUniformRef = [](uint32_t& state) {
        state = state * 1664525U + 1013904223U;
        return static_cast<float>(state >> 9U) / 8388608.0F * 2.0F - 1.0F;
    };
    auto baseValue = [&](uint32_t& refSeed) { return refInput ? nextUniformRef(refSeed) : nextUniform(); };
    // EMU_DATA_MODE: input distribution for the precision comparison.
    //   0 = uniform [-1, 1] (default)
    //   1 = uniform [-1, 1] * 2^[-60, 60] (wide dynamic range)
    //   2 = uniform [-1, 1] * 2^-120 (near the BF16 subnormal boundary)
    //   3 = uniform [-1, 1] * 2^-134 (FP32 subnormal)
    //   4 = A * 2^-120, B * 2^60 (tiny-A residual regime, output stays fp32)
    //   5 = A * 2^60,  B * 2^-120 (tiny-B residual regime, output stays fp32)
    const uint32_t dataMode = EmuEnvUint("EMU_DATA_MODE", 0U);
    uint32_t eSeed = 0x9E3779B9U; // golden-ratio seed of the exponent stream
    // Uniform exponent in [-60, 60] (121 values) for the wide-range mode.
    auto nextExponent = [&eSeed]() {
        eSeed ^= eSeed << 13;
        eSeed ^= eSeed >> 17;
        eSeed ^= eSeed << 5;
        return static_cast<int>(eSeed % 121U) - 60;
    };
    auto nextValue = [&](uint32_t& refSeed) {
        const float u = baseValue(refSeed);
        if (dataMode == 1U) {
            return std::ldexp(u, nextExponent());
        }
        if (dataMode == 2U) {
            return std::ldexp(u, -120);
        }
        if (dataMode == 3U) {
            return std::ldexp(u, -134);
        }
        return u;
    };
    std::vector<float> hostA(sizeA / sizeof(float)); // logical (m, k)
    std::vector<float> hostB(sizeB / sizeof(float)); // logical (k, n)
    std::vector<float> hostC(sizeC / sizeof(float), 0.0F);
    std::vector<float> hostBias(static_cast<size_t>(n), 0.0F);
    // Storage-order payloads: transX feeds x as the (k, m) storage of A^T,
    // transW feeds w as the (n, k) storage of B^T (the dn source paths).
    std::vector<float> hostAT;
    std::vector<float> hostBT;

    // Input mode: the run.sh CSV framework provides ./input/*.bin (written in
    // storage order by the op-level gen_data.py); without them the inputs are
    // the synthetic streams below.
    const std::string inputDir = "./input";
    const std::string pathA = inputDir + "/input_a.bin";
    const std::string pathB = inputDir + "/input_b.bin";
    const std::string pathBias = inputDir + "/bias.bin";
    struct stat st;
    const bool fileInput = (stat(pathA.c_str(), &st) == 0 && stat(pathB.c_str(), &st) == 0);
    if (fileInput) {
        if (transX) {
            hostAT.resize(static_cast<size_t>(k) * m);
            if (!ReadFile(pathA, hostAT.data(), sizeA)) {
                return 1;
            }
            for (int64_t i = 0; i < m; ++i) {
                for (int64_t p = 0; p < k; ++p) {
                    hostA[static_cast<size_t>(i) * k + p] = hostAT[static_cast<size_t>(p) * m + i];
                }
            }
        } else if (!ReadFile(pathA, hostA.data(), sizeA)) {
            return 1;
        }
        if (transW) {
            hostBT.resize(static_cast<size_t>(n) * k);
            if (!ReadFile(pathB, hostBT.data(), sizeB)) {
                return 1;
            }
            for (int64_t p = 0; p < k; ++p) {
                for (int64_t j = 0; j < n; ++j) {
                    hostB[static_cast<size_t>(p) * n + j] = hostBT[static_cast<size_t>(j) * k + p];
                }
            }
        } else if (!ReadFile(pathB, hostB.data(), sizeB)) {
            return 1;
        }
        if (useBias) {
            if (stat(pathBias.c_str(), &st) == 0) {
                if (!ReadFile(pathBias, hostBias.data(), static_cast<size_t>(n) * sizeof(float))) {
                    return 1;
                }
            } else {
                std::cout << "[INFO] Bias file not found, using zero-initialized bias" << std::endl;
            }
        }
    } else {
        for (auto& v : hostA) {
            if (dataMode == 4U) {
                v = std::ldexp(baseValue(seedA), -120);
            } else if (dataMode == 5U) {
                v = std::ldexp(baseValue(seedA), 60);
            } else {
                v = nextValue(seedA);
            }
        }
        for (auto& v : hostB) {
            if (dataMode == 4U) {
                v = std::ldexp(baseValue(seedB), 60);
            } else if (dataMode == 5U) {
                v = std::ldexp(baseValue(seedB), -120);
            } else {
                v = nextValue(seedB);
            }
        }
        for (auto& v : hostBias) {
            v = useBias ? nextValue(seed) : 0.0F;
        }
        if (transX) {
            hostAT.assign(static_cast<size_t>(k) * m, 0.0F);
            for (int64_t i = 0; i < k; ++i) {
                for (int64_t j = 0; j < m; ++j) {
                    hostAT[static_cast<size_t>(i) * m + j] = hostA[static_cast<size_t>(j) * k + i];
                }
            }
        }
        if (transW) {
            hostBT.assign(static_cast<size_t>(n) * k, 0.0F);
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < k; ++j) {
                    hostBT[static_cast<size_t>(i) * k + j] = hostB[static_cast<size_t>(j) * n + i];
                }
            }
        }
    }
    const float* aPayload = transX ? hostAT.data() : hostA.data();
    const float* bPayload = transW ? hostBT.data() : hostB.data();

    const size_t sizeBias = useBias ? static_cast<size_t>(n) * sizeof(float) : MIN_ALLOC_BYTES;
    uint8_t* deviceA{nullptr};
    uint8_t* deviceB{nullptr};
    uint8_t* deviceBias{nullptr};
    uint8_t* deviceC{nullptr};
    uint8_t* deviceWks{nullptr};
    uint8_t* deviceTiling{nullptr};
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceA), sizeA, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceB), sizeB, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceBias), sizeBias, ACL_MEM_MALLOC_HUGE_FIRST));
    // Guard after the m x n output: the merge must never write past it.
    const size_t sizeGuard = static_cast<size_t>(GUARD_ROWS) * static_cast<size_t>(n) * sizeof(float);
    std::vector<uint8_t> guardInit(sizeGuard, GUARD_BYTE);
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceC), sizeC + sizeGuard, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void**>(&deviceWks), wksBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(
        aclrtMalloc(reinterpret_cast<void**>(&deviceTiling), sizeof(EmuBf16x9TilingData), ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(deviceA, sizeA, aPayload, sizeA, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(deviceB, sizeB, bPayload, sizeB, ACL_MEMCPY_HOST_TO_DEVICE));
    if (useBias) {
        ACL_CHECK(aclrtMemcpy(deviceBias, sizeBias, hostBias.data(), sizeBias, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    ACL_CHECK(aclrtMemset(deviceC, sizeC, 0, sizeC));
    ACL_CHECK(aclrtMemcpy(deviceC + sizeC, sizeGuard, guardInit.data(), sizeGuard, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemset(deviceWks, wksBytes, 0, wksBytes));

    EmuBf16x9TilingData tilingData;
    tilingData.m = m;
    tilingData.n = n;
    tilingData.k = k;
    tilingData = layout;
    tilingData.transX = static_cast<uint8_t>(transX);
    tilingData.transW = static_cast<uint8_t>(transW);
    tilingData.hasBias = static_cast<uint8_t>(useBias);
    ACL_CHECK(aclrtMemcpy(deviceTiling, sizeof(EmuBf16x9TilingData), &tilingData, sizeof(EmuBf16x9TilingData),
                          ACL_MEMCPY_HOST_TO_DEVICE));

    std::cout << "============================================================" << std::endl;
    std::cout << "  MatmulEmuBf16x9 — Execution Summary" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "  Shape     : M=" << m << ", K=" << k << ", N=" << n << " (fp32 = bf16x9)" << std::endl;
    std::cout << "  Schedule  : kSplit=" << kSplit << ", singleKT=" << singleKT << std::endl;
    std::cout << "  Tile      : baseM=" << baseM << ", baseN=" << baseN << ", kL1=" << kL1 << ", baseK=" << baseK
              << ", accCnt=" << accCnt << ", transX=" << transX << ", transW=" << transW << std::endl;
    std::cout << "  Split     : lossless_norm, buckets=" << Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT
              << ", dataMode=" << dataMode << std::endl;
    std::cout << "  Input     : " << (fileInput ? "files (./input)" : "synthetic") << ", bias: " << bias << std::endl;
    std::cout << "  Workspace : " << wksBytes / 1024 << " KB, BlockNum : " << blockNum << " (MIX 1 AIC : 2 AIV)"
              << std::endl;
    std::cout << "============================================================" << std::endl;

    auto launch = [&]() {
        matmul_emu_bf16x9_kernel<<<blockNum, 0, stream>>>(deviceA, deviceB, deviceBias, deviceC, deviceWks,
                                                          deviceTiling);
        ACL_CHECK(aclrtSynchronizeStream(stream));
    };
    launch();

    // The CSV framework compares ./output/npu_out.bin against its own golden.
    // Correctness against the host FP64 reference (EMU_VERIFY=0 skips the CPU
    // golden); EMU_DUMP_C=<file> writes the raw fp32 C (m x n row-major) for
    // offline evaluation.
    const char* verifyEnv = std::getenv("EMU_VERIFY");
    const char* dumpPath = std::getenv("EMU_DUMP_C");
    const bool doVerify = (verifyEnv == nullptr || verifyEnv[0] != '0');
    bool pass = true;
    ACL_CHECK(aclrtMemcpy(hostC.data(), sizeC, deviceC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST));
    std::vector<uint8_t> guardOut(sizeGuard);
    ACL_CHECK(aclrtMemcpy(guardOut.data(), sizeGuard, deviceC + sizeC, sizeGuard, ACL_MEMCPY_DEVICE_TO_HOST));
    if (guardOut != guardInit) {
        pass = false;
        std::cout << "  RESULT: FAIL (output overflow: bytes past the m*n output were written)" << std::endl;
    }
    if (mkdir("./output", S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH) != 0 && errno != EEXIST) {
        std::cerr << "Error: cannot create ./output" << std::endl;
        return 1;
    }
    if (!WriteFile("./output/npu_out.bin", hostC.data(), sizeC)) {
        return 1;
    }
    if (dumpPath != nullptr) {
        FILE* fo = std::fopen(dumpPath, "wb");
        if (fo == nullptr || std::fwrite(hostC.data(), sizeof(float), hostC.size(), fo) != hostC.size()) {
            std::cerr << "Error: cannot write C dump to " << dumpPath << std::endl;
            std::exit(2);
        }
        std::fclose(fo);
    }
    if (doVerify) {
        pass = pass && VerifyAgainstReference(hostA, hostB, hostBias, hostC, m, n, k);
    }
    std::cout << (pass ? "  RESULT: PASS" : "  RESULT: FAIL") << std::endl;

    // Timing: EMU_WARMUP / EMU_ITERS e2e (launch + sync) iterations.
    const uint32_t warmup = EmuEnvUint("EMU_WARMUP", DEFAULT_WARMUP);
    const uint32_t iters = EmuEnvUint("EMU_ITERS", DEFAULT_ITERS);
    double sumMs = 0.0;
    double bestMs = 0.0;
    for (uint32_t i = 0U; i < warmup; ++i) {
        launch();
    }
    for (uint32_t i = 0U; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        launch();
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        sumMs += ms;
        bestMs = (i == 0U) ? ms : std::min(bestMs, ms);
    }
    const double avgMs = (iters > 0U) ? sumMs / iters : 0.0;
    // 2*m*n*k FLOPs (one FMA per MAC), ms -> s, FLOP/s -> TFLOP/s.
    const double tflops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) /
                          (avgMs * 1e-3) / 1e12;
    printf("RESULT pass=%d time_ms=%.4f best_ms=%.4f tflops=%.4f tile=%u/%u/%u baseK=%u kSplit=%u singleKT=%u "
           "accCnt=%u buckets=%u data=%u\n",
           pass ? 1 : 0, avgMs, bestMs, tflops, baseM, baseN, kL1, baseK, kSplit, singleKT, accCnt,
           Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT, dataMode);

    ACL_CHECK(aclrtFree(deviceA));
    ACL_CHECK(aclrtFree(deviceB));
    ACL_CHECK(aclrtFree(deviceBias));
    ACL_CHECK(aclrtFree(deviceC));
    ACL_CHECK(aclrtFree(deviceWks));
    ACL_CHECK(aclrtFree(deviceTiling));
    return pass ? 0 : 1;
}

int main(int argc, const char** argv)
{
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <m> <k> <n> [kSplit=1] [singleKT=0] [baseM=128] [baseN=128]"
                  << " [kL1=64] [transX=false] [transW=false] [bias=0] [accCnt=1]" << std::endl;
        return 1;
    }
    const int64_t m = std::atoll(argv[1]);
    const int64_t k = std::atoll(argv[2]);
    const int64_t n = std::atoll(argv[3]);
    if (m <= 0 || k <= 0 || n <= 0) {
        std::cerr << "Error: M, K, N must be positive integers." << std::endl;
        return 1;
    }
    const uint32_t kSplit = argc > 4 ? static_cast<uint32_t>(std::atoi(argv[4])) : 1U;
    const uint32_t singleKT = argc > 5 ? static_cast<uint32_t>(std::atoi(argv[5])) : 0U;
    const uint32_t baseM = argc > 6 ? static_cast<uint32_t>(std::atoi(argv[6])) : DEFAULT_BASE_M;
    const uint32_t baseN = argc > 7 ? static_cast<uint32_t>(std::atoi(argv[7])) : DEFAULT_BASE_N;
    const uint32_t kL1 = argc > 8 ? static_cast<uint32_t>(std::atoi(argv[8])) : DEFAULT_K_L1;
    const bool transX = argc > 9 ? ParseBool(argv[9]) : false;
    const bool transW = argc > 10 ? ParseBool(argv[10]) : false;
    const int64_t bias = argc > 11 ? std::atoll(argv[11]) : 0;
    if (bias != 0 && bias != n) {
        std::cerr << "Error: bias must be 0 or n." << std::endl;
        return 1;
    }
    const uint32_t accCnt = argc > 12 ? static_cast<uint32_t>(std::atoi(argv[12])) : 1U;
    const uint32_t baseK = EmuPickBaseKH(baseM, baseN, kL1, k);
    if (!EmuCheckTileH(baseM, baseN, kL1, baseK)) {
        const uint64_t l0cTileCap = L0C_BYTES / (FP32_SIZE * Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT);
        const uint64_t l0BeatCap = L0A_L0B_BYTES / (Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * BF16_SIZE);
        const uint64_t l1Slots = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * DOUBLE_BUFFER;
        std::cerr << "Error: tile must be multiples of " << BASIC_BLOCK
                  << " within the on-chip budgets: baseM*baseN <= " << l0cTileCap << " (L0C),"
                  << " baseM*baseK/baseK*baseN <= " << l0BeatCap << " (L0A/L0B),"
                  << " " << l1Slots << "*(teA+teB) bf16 <= " << L1_BYTES / 1024U << "KB (L1),"
                  << " " << PROLOGUE_BYTES_PER_ELEM << "*max(teA,teB) <= " << UB_BYTES / 1024U << "KB (UB)."
                  << std::endl;
        return 1;
    }
    return Run(m, k, n, kSplit, singleKT, baseM, baseN, kL1, baseK, accCnt, transX, transW, bias);
}
