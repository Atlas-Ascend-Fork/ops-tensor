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
 * \file block_scheduler_wqgmm_n_resplit.h
 * \brief MX weight-quant N-resplit schedulers, with legacy and incremental traversal.
 */

#pragma once
#include "kernel_basic_intf.h"
#include "tensor_api/tensor.h"
#include "blaze/gemm/utils/common_utils.h"

namespace Blaze {
namespace Gemm {
namespace Block {
// Preserve N main/tail partitions and rotate each expert's first block across cores.
// Column-first and incremental traversal are compile-time policies of this one scheduler.
template <typename ProblemShape_, bool ColumnFirst = false, bool Incremental = false>
class BlockSchedulerWqgmmNResplit {
public:
    struct Params {
        uint64_t mainBlockCount;
        uint64_t mainBlockSize;
        uint64_t firstTailBlockCount;
        uint64_t firstTailBlockSize;
        uint64_t secondTailBlockCount;
        uint64_t secondTailBlockSize;
        uint64_t coreNum;
        uint64_t cubeNumBlocksN;
        int32_t baseM;
        uint64_t nSize;
        uint64_t mAlignment{1UL};
    };

    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = asc::te::coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;

    __aicore__ inline explicit BlockSchedulerWqgmmNResplit(const Params& params) : params_(params)
    {
        cubeBlockIdx_ = GetCurrentBlockIdx();
        nBlockNum_ = params_.mainBlockCount + params_.firstTailBlockCount + params_.secondTailBlockCount;
        seg01Count_ = params_.mainBlockCount + params_.firstTailBlockCount;
        seg1Base_ = params_.mainBlockCount * params_.mainBlockSize;
        seg2Base_ = seg1Base_ + params_.firstTailBlockCount * params_.firstTailBlockSize;
    }

    // Initialize the per-group scheduling state before enumerating that group's tiles.
    __aicore__ inline void UpdateNextProblem(const ProblemShape& problemShape)
    {
        startBasicBlockId_ = (startBasicBlockId_ + prevBlockNums_) % params_.coreNum;
        mSize_ = asc::te::get<MNK_M>(problemShape);
        mBlkNum_ = CeilDiv(mSize_, static_cast<uint64_t>(params_.baseM));
        const uint64_t baseM = static_cast<uint64_t>(params_.baseM);
        // Single and complete M tiles do not need a second dynamic division.
        if constexpr (ColumnFirst || Incremental) {
            mStep_ = mBlkNum_ <= 1 ? mSize_ : (mSize_ == mBlkNum_ * baseM ? baseM : CeilDiv(mSize_, mBlkNum_));
        } else {
            // Keep legacy scheduling arithmetic; an empty expert has no blocks to enumerate.
            mStep_ = mBlkNum_ == 0 ? 0 : CeilDiv(mSize_, mBlkNum_);
        }
        if (params_.mAlignment > 1UL && mBlkNum_ > 0UL) {
            const uint64_t alignedBaseM = baseM / params_.mAlignment * params_.mAlignment;
            if (alignedBaseM > 0UL) {
                const uint64_t alignedStep = CeilAlign(mStep_, params_.mAlignment);
                mStep_ = alignedStep < alignedBaseM ? alignedStep : alignedBaseM;
                mBlkNum_ = CeilDiv(mSize_, mStep_);
            }
        }
        blockNums_ = mBlkNum_ * nBlockNum_;

        const uint64_t first = cubeBlockIdx_ >= startBasicBlockId_ ? cubeBlockIdx_ : cubeBlockIdx_ + params_.coreNum;
        blockIdx_ = first - startBasicBlockId_;
        prevBlockNums_ = blockNums_;
        // Idle cores never enumerate this group; avoid their division/remainder setup.
        if (Incremental && blockIdx_ < blockNums_) {
            const uint64_t innerCount = ColumnFirst ? mBlkNum_ : nBlockNum_;
            if (innerCount == 1) {
                outerTileIdx_ = blockIdx_;
                innerTileIdx_ = 0;
                outerTileStep_ = params_.coreNum;
                innerTileStep_ = 0;
            } else {
                outerTileIdx_ = blockIdx_ / innerCount;
                innerTileIdx_ = blockIdx_ % innerCount;
                outerTileStep_ = params_.coreNum / innerCount;
                innerTileStep_ = params_.coreNum % innerCount;
            }
        }
    }

    // Return the next element coordinate assigned to this cube core.
    __aicore__ inline bool GetTileIdx(BlockCoord& blockCoord)
    {
        BlockShape unusedShape;
        return GetTileIdx(blockCoord, unusedShape);
    }

    __aicore__ inline bool GetTileIdx(BlockCoord& blockCoord, BlockShape& shape)
    {
        if (blockIdx_ >= blockNums_) {
            return false;
        }

        const uint64_t innerCount = ColumnFirst ? mBlkNum_ : nBlockNum_;
        const uint64_t outer = Incremental ? outerTileIdx_ : blockIdx_ / innerCount;
        const uint64_t inner = Incremental ? innerTileIdx_ : blockIdx_ % innerCount;
        const uint64_t mIdx = ColumnFirst ? inner : outer;
        const uint64_t nIdx = ColumnFirst ? outer : inner;
        const uint64_t mOffset = mIdx * mStep_;
        uint64_t nOffset = 0UL;
        uint64_t segmentSize = params_.secondTailBlockSize;

        if (nIdx < params_.mainBlockCount) {
            nOffset = nIdx * params_.mainBlockSize;
            segmentSize = params_.mainBlockSize;
        } else if (nIdx < seg01Count_) {
            const uint64_t localIdx = nIdx - params_.mainBlockCount;
            nOffset = seg1Base_ + localIdx * params_.firstTailBlockSize;
            segmentSize = params_.firstTailBlockSize;
        } else {
            const uint64_t localIdx = nIdx - seg01Count_;
            nOffset = seg2Base_ + localIdx * params_.secondTailBlockSize;
        }

        AscendC::Std::get<MNK_M>(blockCoord) = static_cast<int64_t>(mOffset);
        AscendC::Std::get<MNK_N>(blockCoord) = static_cast<int64_t>(nOffset);

        shape = {static_cast<int64_t>(mOffset + mStep_ > mSize_ ? mSize_ - mOffset : mStep_),
                 static_cast<int64_t>(nOffset + segmentSize > params_.nSize ? params_.nSize - nOffset : segmentSize), 0,
                 0};
        AdvanceTile();
        return true;
    }

    // Resolve the true M/N tile shape for a previously returned coordinate.
    __aicore__ inline BlockShape GetBlockShape(const BlockCoord& blockCoord) const
    {
        const uint64_t mOffset = static_cast<uint64_t>(asc::te::get<MNK_M>(blockCoord));
        const uint64_t nOffset = static_cast<uint64_t>(asc::te::get<MNK_N>(blockCoord));
        const uint64_t rows = mOffset + mStep_ > mSize_ ? mSize_ - mOffset : mStep_;
        uint64_t columns = params_.secondTailBlockSize;
        if (nOffset < seg1Base_) {
            columns = params_.mainBlockSize;
        } else if (nOffset < seg2Base_) {
            columns = params_.firstTailBlockSize;
        }
        columns = nOffset + columns > params_.nSize ? params_.nSize - nOffset : columns;
        return {static_cast<int64_t>(rows), static_cast<int64_t>(columns), 0, 0};
    }

private:
    __aicore__ inline void AdvanceTile()
    {
        blockIdx_ += params_.coreNum;
        if constexpr (!Incremental) {
            return;
        }
        outerTileIdx_ += outerTileStep_;
        innerTileIdx_ += innerTileStep_;
        const uint64_t innerCount = ColumnFirst ? mBlkNum_ : nBlockNum_;
        if (innerTileIdx_ >= innerCount) {
            innerTileIdx_ -= innerCount;
            ++outerTileIdx_;
        }
    }

    Params params_;

    uint64_t cubeBlockIdx_{0};

    // N-segment constants derived from host tiling.
    uint64_t seg01Count_{0};
    uint64_t seg1Base_{0};
    uint64_t seg2Base_{0};
    uint64_t nBlockNum_{0};

    // Per-group runtime state.
    uint64_t mSize_{0};
    uint64_t mBlkNum_{0};
    uint64_t mStep_{0};
    uint64_t blockNums_{0};
    uint64_t blockIdx_{0};
    uint64_t innerTileIdx_{0};
    uint64_t outerTileIdx_{0};
    uint64_t innerTileStep_{0};
    uint64_t outerTileStep_{0};

    // Cross-group rolling state.
    uint64_t startBasicBlockId_{0};
    uint64_t prevBlockNums_{0};
};
} // namespace Block

namespace Kernel {
// Source compatibility for callers using the pre-refactor scheduler name.
template <typename ProblemShape>
using BlockSchedulerWqgmmNResplit = Block::BlockSchedulerWqgmmNResplit<ProblemShape>;
namespace MxPipeline {
// Compatibility alias for optimized callers using the previous qualified name.
template <typename ProblemShape, bool ColumnFirst = false, bool Incremental = false>
using BlockSchedulerWqgmmNResplit = Block::BlockSchedulerWqgmmNResplit<ProblemShape, ColumnFirst, Incremental>;
} // namespace MxPipeline
} // namespace Kernel
} // namespace Gemm
} // namespace Blaze
