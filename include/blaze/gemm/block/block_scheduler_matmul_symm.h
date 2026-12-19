/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_scheduler_matmul_symm.h
 * \brief Row-panel x N-chunk grid scheduler for symm (C = alpha * A_sym @ B + beta * C).
 *
 * The work item is the output tile (row-panel i, N-chunk nc): the baseM
 * reduces over the full M axis of the symmetric A inside one item (the
 * q-loop is the K loop), so every item costs the same cube work and plain
 * stride polling keeps all cores balanced. Within a batch the linear index
 * walks the (i, nc) grid row-major with a snake scan over nc so that
 * consecutive items on one core reuse either the A row panel or the B
 * column chunk out of L2.
 *
 * Host contract (same spirit as the syrk tiling): one symmetric square A
 * baseM (baseM == mL1 == kL1) while baseN is the independent dense
 * output N chunk, and a single tail baseM per axis that carries the full
 * remainder (no per-core tail splitting).
 */

#pragma once

#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/policy/dispatch_policy.h"

namespace Blaze {
namespace Gemm {
namespace Block {

template <class ProblemShape_>
class BlockSchedulerMatmulSymm {
public:
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = asc::te::coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;

    struct Params {
        // baseM is the symmetric square A edge (baseM == mL1 == kL1) and the M
        // grid step; baseN is the independent dense output N chunk (N grid
        // step). The L0 baseK step (<= baseM) lives in the mmad params.
        uint32_t baseM = 0; // square A edge (== baseM == mL1 == kL1)
        uint32_t baseN = 0; // dense output N chunk (nL1)
        // HF32 (TF32-mantissa) cube mode for FP32 inputs, mirrors the
        // BlockSchedulerMatmulBasic param consumed by Blaze::Gemm::SetHF32.
        uint8_t isHf32 = 0;
    };

public:
    __aicore__ inline BlockSchedulerMatmulSymm(const ProblemShape& shape, const Params& params)
    {
        batch_ = AscendC::Std::max(asc::te::get<MNK_B>(shape), 1L);
        blockNum_ = AscendC::GetBlockNum();
        const int64_t m = asc::te::get<MNK_M>(shape);
        const int64_t n = asc::te::get<MNK_N>(shape);
        mL1_ = params.baseM;
        nL1_ = params.baseN;
        mBlockNums_ = CeilDiv(static_cast<uint32_t>(m), params.baseM);
        nBlockNums_ = CeilDiv(static_cast<uint32_t>(n), static_cast<uint32_t>(nL1_));
        if (blockNum_ <= 0 || mBlockNums_ <= 0 || nBlockNums_ <= 0) {
            return;
        }
        slotsPerBatch_ = mBlockNums_ * nBlockNums_;
        // Single tail baseM per axis: the last baseM carries the full remainder.
        tailM_ = m - (mBlockNums_ - 1) * mL1_;
        tailN_ = n - (nBlockNums_ - 1) * nL1_;
    }

    __aicore__ inline int64_t GetBlockNums() { return slotsPerBatch_ * batch_; }

    __aicore__ inline int64_t GetCoreNums()
    {
        const int64_t total = GetBlockNums();
        return total < blockNum_ ? total : blockNum_;
    }

    template <bool TransB_ = false, class BType_>
    __aicore__ inline BlockShape GetBlockShape(int64_t blockIdx)
    {
        UpdateBlockIdx(blockIdx);
        const int64_t blkM = mBlockIdx_ == (mBlockNums_ - 1) ? tailM_ : mL1_;
        const int64_t blkN = nBlockIdx_ == (nBlockNums_ - 1) ? tailN_ : nL1_;
        // The K extent of one reduction step is the baseM size; the baseM
        // clamps it against the physical tail per q iteration.
        return {blkM, blkN, mL1_, batch_};
    }

    __aicore__ inline BlockCoord GetBlockCoord(int64_t blockIdx)
    {
        UpdateBlockIdx(blockIdx);
        const int64_t batchIdx = batch_ > 1 ? blockIdx / slotsPerBatch_ : 0;
        return {mBlockIdx_ * mL1_, nBlockIdx_ * nL1_, 0, batchIdx};
    }

private:
    __aicore__ inline void UpdateBlockIdx(int64_t blockIdx)
    {
        if (lastSlot_ == blockIdx) {
            return;
        }
        lastSlot_ = blockIdx;
        const int64_t batchIdx = batch_ > 1 ? blockIdx / slotsPerBatch_ : 0;
        const int64_t slot = batch_ > 1 ? blockIdx % slotsPerBatch_ : blockIdx;
        mBlockIdx_ = slot / nBlockNums_;
        const int64_t d = slot % nBlockNums_;
        // Snake over the N chunks: even A row-panels scan left-to-right, odd
        // ones right-to-left, keeping consecutive slots L2-adjacent.
        nBlockIdx_ = (mBlockIdx_ % 2 == 0) ? d : (nBlockNums_ - 1 - d);
    }

private:
    int64_t mBlockNums_{0};
    int64_t nBlockNums_{0};
    int64_t slotsPerBatch_{0};
    int64_t blockNum_{0};
    int64_t batch_{1};
    int64_t mL1_{0};
    int64_t nL1_{0};
    int64_t tailM_{0};
    int64_t tailN_{0};
    int64_t mBlockIdx_{0};
    int64_t nBlockIdx_{0};
    int64_t lastSlot_{-1};
};

} // namespace Block
} // namespace Gemm
} // namespace Blaze
