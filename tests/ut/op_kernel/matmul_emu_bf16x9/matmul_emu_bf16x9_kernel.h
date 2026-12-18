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
 * \file matmul_emu_bf16x9_kernel.h
 * \brief Kernel entry and tiling contract for the FP32-emulated BF16x9 matmul
 *        UT (workspace-GM data path, SyncAll phase barriers). The tiling
 *        struct carries the shape and every host-precomputed fixed quantity
 *        (scheduler params, gemm beat/component strides, bucket bases).
 */

#pragma once

#include "kernel_operator.h"
#include "blaze/epilogue/block/block_epilogue_fp32_emu_bf16.h"
#include "blaze/gemm/block/block_scheduler_matmul_fp32_emu_bf16.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/utils/common_utils.h"
#include <algorithm>

namespace MatmulEmuBf16x9UT {

// Tile-geometry defaults of the UT cases (the kernel takes them from the tiling data).
constexpr uint32_t DEFAULT_BASE_M = 128U;
constexpr uint32_t DEFAULT_BASE_N = 128U;
constexpr uint32_t DEFAULT_K_L1 = 64U;
constexpr uint32_t DEFAULT_BASEK = 64U;

struct EmuBf16x9TilingData {
    int64_t m{0};
    int64_t n{0};
    int64_t k{0};
    Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<asc::te::shape<int64_t, int64_t, int64_t, int64_t>>::Params
        sched{};
    uint32_t stepK{0};
    uint32_t baseK{0};
    uint32_t chunkCount{0};
    uint32_t lastChunkCount{0};
    uint64_t compStrideA{0};
    uint64_t compStrideB{0};
    uint64_t offAcc[Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT]{0};
    uint8_t transX{0};
    uint8_t transW{0};
    uint8_t hasBias{0};
};

constexpr uint64_t WKS_ACC = Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT; // 3 scale buckets of the lossless split

inline uint32_t EmuCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

// Host mirror: every fixed quantity from the tile geometry and the K/chunk schedule
// (kSplit clamps to [1, kCnt], kLen segments per group, the last group may be shorter;
// singleKT = kL1 segments per L0C chunk, 0 = whole group, clamped per group kind).
inline EmuBf16x9TilingData EmuMakeTiling(int64_t m, int64_t n, int64_t k, uint32_t kSplit, uint32_t singleKT,
                                         uint32_t baseM, uint32_t baseN, uint32_t kL1, uint32_t baseK, uint32_t accCnt)
{
    EmuBf16x9TilingData t;
    t.m = m;
    t.n = n;
    t.k = k;
    auto& p = t.sched;
    p.baseM = baseM;
    p.baseN = baseN;
    p.kL1 = kL1;
    p.mCnt = EmuCeilDiv(static_cast<uint32_t>(m), baseM);
    p.nCnt = EmuCeilDiv(static_cast<uint32_t>(n), baseN);
    p.kCnt = EmuCeilDiv(static_cast<uint32_t>(k), kL1);
    p.mTail = static_cast<uint32_t>(m) - (p.mCnt - 1U) * baseM;
    p.nTail = static_cast<uint32_t>(n) - (p.nCnt - 1U) * baseN;
    p.kTail = static_cast<uint32_t>(k) - (p.kCnt - 1U) * kL1;
    uint32_t ks = (kSplit == 0U) ? 1U : kSplit; // 0 -> a single K group
    ks = (ks > p.kCnt) ? p.kCnt : ks;
    ks = (ks == 0U) ? 1U : ks;
    p.kLen = EmuCeilDiv(p.kCnt, ks);
    p.gCnt = EmuCeilDiv(p.kCnt, p.kLen);
    p.kLastLen = p.kCnt - (p.gCnt - 1U) * p.kLen;
    p.accCnt = (accCnt == 0U) ? 1U : accCnt;
    p.chunkSegs = (singleKT == 0U || singleKT > p.kLen) ? p.kLen : singleKT;
    p.lastChunkSegs = (singleKT == 0U || singleKT > p.kLastLen) ? p.kLastLen : singleKT;
    t.chunkCount = EmuCeilDiv(p.kLen, p.chunkSegs);
    t.lastChunkCount = EmuCeilDiv(p.kLastLen, p.lastChunkSegs);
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
    const uint64_t aRegion = static_cast<uint64_t>(p.mCnt) * p.kCnt * p.teA;
    const uint64_t bRegion = static_cast<uint64_t>(p.kCnt) * p.nCnt * p.teB;
    p.offA0 = 0U;
    p.offB0 = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * aRegion;
    const uint64_t offAcc0 = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * (aRegion + bRegion) *
                             sizeof(uint16_t) / sizeof(float);
    for (uint32_t j = 0U; j < WKS_ACC; ++j) {
        t.offAcc[j] = offAcc0 + static_cast<uint64_t>(j) * p.accCnt * p.gCnt * p.gSpan;
    }
    t.stepK = kL1 / baseK;
    t.baseK = baseK;
    t.compStrideA = p.compStrideA;
    t.compStrideB = p.compStrideB;
    return t;
}

// bf16 component region (3 A + 3 B blocks) + fp32 accumulator region.
inline uint64_t EmuWksBytes(const EmuBf16x9TilingData& t)
{
    const auto& p = t.sched;
    const uint64_t compBytes = Blaze::Gemm::MATMUL_FP32_EMU_BF16_COMPONENT_COUNT *
                               (static_cast<uint64_t>(p.mCnt) * p.kCnt * p.teA +
                                static_cast<uint64_t>(p.kCnt) * p.nCnt * p.teB) *
                               sizeof(uint16_t);
    const uint64_t accBytes = static_cast<uint64_t>(p.accCnt) * p.gCnt * p.mCnt * p.nCnt * WKS_ACC * p.teC *
                              sizeof(float);
    return compBytes + accBytes;
}

using ShapeT = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using MmadT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulFp32EmuBf16Policy, float, asc::te::nd_layout_ptn, float,
                                            asc::te::nd_layout_ptn, float, asc::te::nd_layout_ptn, float,
                                            asc::te::nd_layout_ptn>;
using MmadTransT = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulFp32EmuBf16Policy, float,
                                                 asc::te::dn_ext_layout_ptn, float, asc::te::dn_ext_layout_ptn, float,
                                                 asc::te::nd_layout_ptn, float, asc::te::nd_layout_ptn>;
using EpilogueT = Blaze::Epilogue::Block::BlockEpilogueFp32EmuBf16<Blaze::Gemm::MatmulFp32EmuBf16Policy>;
using SchedulerT = Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<ShapeT>;
using KernelT = Blaze::Gemm::Kernel::GemmUniversal<ShapeT, MmadT, EpilogueT, SchedulerT>;
using KernelTransT = Blaze::Gemm::Kernel::GemmUniversal<ShapeT, MmadTransT, EpilogueT, SchedulerT>;

template <class Kernel, bool WITH_BIAS = false>
__aicore__ inline void MatmulEmuBf16x9KernelEntry(__gm__ uint8_t* aGm, __gm__ uint8_t* bGm, __gm__ uint8_t* biasGm,
                                                  __gm__ uint8_t* cGm, __gm__ uint8_t* wksGm, __gm__ uint8_t* tilingGm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();
    const auto* tiling = reinterpret_cast<const __gm__ EmuBf16x9TilingData*>(tilingGm);
    typename Kernel::Params params{};
    params.problemShape = ShapeT{tiling->m, tiling->n, tiling->k, 1};
    params.biasGmAddr = (WITH_BIAS && tiling->hasBias != 0) ? biasGm : nullptr;
    // The host-precomputed params, field by field from the GM tiling block.
    auto& sp = params.schedulerParams;
    sp.baseM = tiling->sched.baseM;
    sp.baseN = tiling->sched.baseN;
    sp.kL1 = tiling->sched.kL1;
    sp.mCnt = tiling->sched.mCnt;
    sp.nCnt = tiling->sched.nCnt;
    sp.kCnt = tiling->sched.kCnt;
    sp.mTail = tiling->sched.mTail;
    sp.nTail = tiling->sched.nTail;
    sp.kTail = tiling->sched.kTail;
    sp.kLen = tiling->sched.kLen;
    sp.kLastLen = tiling->sched.kLastLen;
    sp.gCnt = tiling->sched.gCnt;
    sp.accCnt = tiling->sched.accCnt;
    sp.chunkSegs = tiling->sched.chunkSegs;
    sp.lastChunkSegs = tiling->sched.lastChunkSegs;
    sp.teA = tiling->sched.teA;
    sp.teB = tiling->sched.teB;
    sp.teC = tiling->sched.teC;
    sp.gSpan = tiling->sched.gSpan;
    sp.chainSpan = tiling->sched.chainSpan;
    sp.compStrideA = tiling->sched.compStrideA;
    sp.compStrideB = tiling->sched.compStrideB;
    sp.stripRows = tiling->sched.stripRows;
    sp.stripElems = tiling->sched.stripElems;
    sp.lastStrip0Rows = tiling->sched.lastStrip0Rows;
    sp.lastStrip1Rows = tiling->sched.lastStrip1Rows;
    sp.offA0 = tiling->sched.offA0;
    sp.offB0 = tiling->sched.offB0;
    sp.transA = tiling->transX != 0;
    sp.transB = tiling->transW != 0;
    params.prologueParams.aGmAddr = aGm;
    params.prologueParams.bGmAddr = bGm;
    params.prologueParams.wksGmAddr = wksGm;
    params.blockMmadParams.wksGmAddr = wksGm;
    params.blockMmadParams.baseM = sp.baseM;
    params.blockMmadParams.baseN = sp.baseN;
    params.blockMmadParams.kL1 = sp.kL1;
    params.blockMmadParams.baseK = tiling->baseK;
    params.blockMmadParams.stepK = tiling->stepK;
    params.blockMmadParams.accCnt = sp.accCnt;
    params.blockMmadParams.teA = sp.teA;
    params.blockMmadParams.teB = sp.teB;
    params.blockMmadParams.compStrideA = tiling->compStrideA;
    params.blockMmadParams.compStrideB = tiling->compStrideB;
    params.blockMmadParams.offAcc0 = tiling->offAcc[0];
    params.blockMmadParams.offAcc1 = tiling->offAcc[1];
    params.blockMmadParams.offAcc2 = tiling->offAcc[2];
    params.epilogueParams.wksGmAddr = wksGm;
    params.epilogueParams.cGmAddr = cGm;
    params.epilogueParams.baseN = sp.baseN;
    params.epilogueParams.stripRows = sp.stripRows;
    params.epilogueParams.gCnt = sp.gCnt;
    params.epilogueParams.accCnt = sp.accCnt;
    params.epilogueParams.chunkCount = tiling->chunkCount;
    params.epilogueParams.lastChunkCount = tiling->lastChunkCount;
    params.epilogueParams.gSpan = sp.gSpan;
    params.epilogueParams.chainSpan = sp.chainSpan;
    params.epilogueParams.offAcc0 = tiling->offAcc[0];
    params.epilogueParams.offAcc1 = tiling->offAcc[1];
    params.epilogueParams.offAcc2 = tiling->offAcc[2];
    Kernel kernel;
    kernel(params);
}

} // namespace MatmulEmuBf16x9UT
