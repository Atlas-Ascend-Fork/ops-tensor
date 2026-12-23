/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_scheduler_iterbatch_broadcast.h
 * \brief Scheduler for IterBatch-Broadcast path: batch grouping + broadcast axis info
 */

#pragma once

#include "blaze/gemm/utils/common_utils.h"

namespace Blaze {
namespace Gemm {
namespace Block {

template <class ProblemShape_>
class BlockSchedulerIterBatchBroadcast {
public:
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = asc::te::coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;

    struct Params {
        uint32_t baseM = 1;
        uint32_t baseN = 1;
        uint32_t baseK = 1;
        uint32_t iterBatchL1 = 1;
        uint32_t iterBatchL0 = 1;
        uint32_t broadcastAxisA = 1;
        uint32_t broadcastAxisB = 1;
        uint32_t aBatchDim0 = 1;
        uint32_t aBatchDim1 = 1;
        uint32_t aBatchDim2 = 1;
        uint32_t aBatchDim3 = 1;
        uint32_t bBatchDim0 = 1;
        uint32_t bBatchDim1 = 1;
        uint32_t bBatchDim2 = 1;
        uint32_t bBatchDim3 = 1;
        uint32_t cBatchDim0 = 1;
        uint32_t cBatchDim1 = 1;
        uint32_t cBatchDim2 = 1;
        uint32_t cBatchDim3 = 1;
        uint8_t isHf32 = 0;
        // Appended 8D batch axes (dim0 outermost); keep positional init compatible.
        uint32_t aBatchDim4 = 1;
        uint32_t bBatchDim4 = 1;
        uint32_t cBatchDim4 = 1;
        uint32_t aBatchDim5 = 1;
        uint32_t bBatchDim5 = 1;
        uint32_t cBatchDim5 = 1;
    };

public:
    __aicore__ inline BlockSchedulerIterBatchBroadcast(const ProblemShape& shape, const Params& params)
    {
        m_ = asc::te::get<MNK_M>(shape);
        n_ = asc::te::get<MNK_N>(shape);
        k_ = asc::te::get<MNK_K>(shape);
        b_ = asc::te::get<MNK_B>(shape);
        baseM_ = params.baseM;
        baseN_ = params.baseN;
        baseK_ = params.baseK;
        iterBatchL1_ = params.iterBatchL1;
        iterBatchL0_ = params.iterBatchL0;
        broadcastAxisA_ = params.broadcastAxisA;
        broadcastAxisB_ = params.broadcastAxisB;
        const int64_t aBatchDims[MAX_BATCH_DIM] = {ClampDim(params.aBatchDim0), ClampDim(params.aBatchDim1),
                                                   ClampDim(params.aBatchDim2), ClampDim(params.aBatchDim3),
                                                   ClampDim(params.aBatchDim4), ClampDim(params.aBatchDim5)};
        const int64_t bBatchDims[MAX_BATCH_DIM] = {ClampDim(params.bBatchDim0), ClampDim(params.bBatchDim1),
                                                   ClampDim(params.bBatchDim2), ClampDim(params.bBatchDim3),
                                                   ClampDim(params.bBatchDim4), ClampDim(params.bBatchDim5)};
        const int64_t cBatchDims[MAX_BATCH_DIM] = {ClampDim(params.cBatchDim0), ClampDim(params.cBatchDim1),
                                                   ClampDim(params.cBatchDim2), ClampDim(params.cBatchDim3),
                                                   ClampDim(params.cBatchDim4), ClampDim(params.cBatchDim5)};
        for (uint64_t i = 0; i < MAX_BATCH_DIM; ++i) {
            aBatchDims_[i] = aBatchDims[i];
            bBatchDims_[i] = bBatchDims[i];
            cBatchDims_[i] = cBatchDims[i];
        }
        InitBatchUnit();
    }

    __aicore__ inline static int64_t ClampDim(uint32_t dim) { return (dim == 0U) ? 1 : static_cast<int64_t>(dim); }

    // broadcastAxis == MAX_BATCH_DIM means no broadcast; keep in sync with ops-nn.
    __aicore__ inline void InitBatchUnit()
    {
        bool isBroadcastA = broadcastAxisA_ < static_cast<int64_t>(MAX_BATCH_DIM);
        int64_t bcAxis = isBroadcastA ? broadcastAxisA_ : broadcastAxisB_;
        const int64_t* cBatchDims = cBatchDims_;
        if (bcAxis >= static_cast<int64_t>(MAX_BATCH_DIM)) {
            batchBroadcast_ = 1;
            innerProduct_ = 1;
            batchUnit_ = (b_ <= 0) ? 1 : b_;
            batchUnitCnt_ = CeilDiv(batchUnit_, iterBatchL1_);
            return;
        }
        batchBroadcast_ = cBatchDims[bcAxis];
        innerProduct_ = 1;
        for (int64_t i = bcAxis + 1; i < static_cast<int64_t>(MAX_BATCH_DIM); ++i) {
            innerProduct_ *= cBatchDims[i];
        }
        batchUnit_ = (innerProduct_ == 1) ? batchBroadcast_ : innerProduct_;
        batchUnitCnt_ = CeilDiv(batchUnit_, iterBatchL1_);
    }

    __aicore__ inline int64_t GetBlockNums()
    {
        // tile never crosses batchUnit_ boundary: (b_ / batchUnit_) units, each split into batchUnitCnt_ segments
        return (b_ / batchUnit_) * batchUnitCnt_;
    }

    __aicore__ inline int64_t GetCoreNums(int64_t blockNum)
    {
        int64_t tileNum = GetBlockNums();
        return (tileNum < blockNum) ? tileNum : blockNum;
    }

    __aicore__ inline BlockShape GetBlockShape(int64_t tileIdx, int64_t tileNum)
    {
        int64_t segIdx = tileIdx % batchUnitCnt_;
        uint64_t curIterBatchL1 = (segIdx + 1 == batchUnitCnt_) ? (batchUnit_ - segIdx * iterBatchL1_) : iterBatchL1_;
        return {m_, n_, k_, curIterBatchL1};
    }

    __aicore__ inline BlockCoord GetBlockCoord(int64_t tileIdx)
    {
        int64_t batchUnitIdx = tileIdx / batchUnitCnt_;
        int64_t segIdx = tileIdx % batchUnitCnt_;
        return {0, 0, 0, batchUnitIdx * batchUnit_ + segIdx * iterBatchL1_};
    }

    // Split C batch index over the batch axes (dim0 outermost) and fold into A/B indices.
    enum class BatchSide : uint8_t { A = 0, B = 1 };

    __aicore__ inline int64_t ComputeBatchIndex(int64_t cBatchIdx, BatchSide side) const
    {
        return ComputeBroadcastIndex(cBatchIdx, side == BatchSide::A ? aBatchDims_ : bBatchDims_);
    }

    __aicore__ inline bool IsBroadcastSideSingleBatch() const
    {
        bool isBroadcastA = broadcastAxisA_ < static_cast<int64_t>(MAX_BATCH_DIM);
        int64_t bcAxis = isBroadcastA ? broadcastAxisA_ : broadcastAxisB_;
        if (bcAxis >= static_cast<int64_t>(MAX_BATCH_DIM)) {
            return false;
        }
        return innerProduct_ == 1;
    }

private:
    __aicore__ inline int64_t ComputeBroadcastIndex(int64_t cBatchIdx, const int64_t* batchDims) const
    {
        int64_t batchCIdx[MAX_BATCH_DIM];
        int64_t remain = cBatchIdx;
        for (int64_t i = MAX_BATCH_DIM - 1; i >= 0; --i) {
            batchCIdx[i] = remain % cBatchDims_[i];
            remain /= cBatchDims_[i];
        }
        int64_t batchIndex = 0;
        for (int64_t i = 0; i < static_cast<int64_t>(MAX_BATCH_DIM); ++i) {
            batchIndex = batchIndex * batchDims[i] + batchCIdx[i] % batchDims[i];
        }
        return batchIndex;
    }

private:
    int64_t m_{0};
    int64_t n_{0};
    int64_t k_{0};
    int64_t b_{0};
    int64_t iterBatchL1_{1};
    int64_t iterBatchL0_{1};
    int64_t baseM_{1};
    int64_t baseN_{1};
    int64_t baseK_{1};
    int64_t broadcastAxisA_{1};
    int64_t broadcastAxisB_{1};
    int64_t aBatchDims_[MAX_BATCH_DIM] = {1, 1, 1, 1, 1, 1};
    int64_t bBatchDims_[MAX_BATCH_DIM] = {1, 1, 1, 1, 1, 1};
    int64_t cBatchDims_[MAX_BATCH_DIM] = {1, 1, 1, 1, 1, 1};
    int64_t batchUnit_{1};
    int64_t batchUnitCnt_{1};
    int64_t batchBroadcast_{1};
    int64_t innerProduct_{1};
};

} // namespace Block
} // namespace Gemm
} // namespace Blaze
