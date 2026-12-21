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
 * \file block_epilogue_iterbatch.h
 * \brief AIV-side ND epilogue for the IterBatch path (adaptive ND_FIXPIPE_1_1/1_2)
 */

#pragma once
#include "kernel_basic_intf.h"
#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

template <typename DataTypeOut_, typename DataTypeIn_>
class BlockEpilogueIterbatch {
public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    static constexpr uint16_t AIC_SYNC_AIV_MODE_4 = 4;
    static constexpr uint32_t CV_RATIO = Gemm::MIX_CV_RATIO;

    struct Params {
        GM_ADDR cGmAddr{nullptr};
        TileShape problemShape{};
        uint64_t totalTiles{0};
        uint64_t ubDB{1};
    };

    using AccumulatorTensorParams = Blaze::Epilogue::Block::AccumulatorTensorParams;

    __aicore__ inline BlockEpilogueIterbatch();
    __aicore__ inline void Init(const Params& params);
    __aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
    __aicore__ inline void operator()(int64_t offsetC, uint64_t baseM, uint64_t baseN, uint64_t curIterBatchL1,
                                      uint64_t mainIterBatchL0, uint64_t innerBatch = 1);

private:
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t totalTiles_{0};
    uint64_t ubDB_{1};
    uint64_t subBlockIdx_{0};
    uint64_t l0CEventId_{0};
    __gm__ DataTypeOut* cGmAddr_ = nullptr;
};

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline BlockEpilogueIterbatch<DataTypeOut_, DataTypeIn_>::BlockEpilogueIterbatch()
{}

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline void BlockEpilogueIterbatch<DataTypeOut_, DataTypeIn_>::Init(const Params& params)
{
    cGmAddr_ = reinterpret_cast<__gm__ DataTypeOut*>(params.cGmAddr);
    m_ = static_cast<uint64_t>(asc::te::get<0>(params.problemShape));
    n_ = static_cast<uint64_t>(asc::te::get<1>(params.problemShape));
    totalTiles_ = params.totalTiles;
    ubDB_ = params.ubDB;
    subBlockIdx_ = static_cast<uint64_t>(AscendC::GetSubBlockIdx());
}

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline auto BlockEpilogueIterbatch<DataTypeOut_, DataTypeIn_>::GetAccumulatorTensor(
    const AccumulatorTensorParams& params) const
{
    const int64_t alignN = Gemm::CeilAlign(params.cols, static_cast<int64_t>(Gemm::BLOCK_CUBE));
    return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, DataTypeIn>(0),
                                Gemm::MakeNDExtLayout<DataTypeIn>(params.rows, params.cols, alignN));
}

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline void BlockEpilogueIterbatch<DataTypeOut_, DataTypeIn_>::operator()(int64_t offsetC, uint64_t baseM,
                                                                                     uint64_t baseN,
                                                                                     uint64_t curIterBatchL1,
                                                                                     uint64_t mainIterBatchL0,
                                                                                     uint64_t innerBatch)
{
    const uint64_t rowStride = innerBatch * n_;
    const uint64_t ackReuseStride = static_cast<uint64_t>(CV_RATIO) * ubDB_;
    const uint64_t batchStride = innerBatch == 1 ? m_ * n_ : n_;
    uint64_t mL0Cnt = Gemm::CeilDiv(m_, baseM);
    uint64_t nL0Cnt = Gemm::CeilDiv(n_, baseN);
    uint64_t stepIterBatchL1L0 = Gemm::CeilDiv(curIterBatchL1, mainIterBatchL0);
    for (uint64_t iter1 = 0; iter1 < stepIterBatchL1L0; ++iter1) {
        uint64_t curIterBatchL0 = (iter1 + 1 == stepIterBatchL1L0) ? (curIterBatchL1 - mainIterBatchL0 * iter1) :
                                                                     mainIterBatchL0;
        for (uint64_t iterNL0 = 0; iterNL0 < nL0Cnt; ++iterNL0) {
            uint64_t curNL0 = (iterNL0 == nL0Cnt - 1) ? (n_ - (nL0Cnt - 1) * baseN) : baseN;
            for (uint64_t iterML0 = 0; iterML0 < mL0Cnt; ++iterML0) {
                if ((l0CEventId_ % CV_RATIO) == subBlockIdx_) {
                    const uint64_t localTileIdx = l0CEventId_ / CV_RATIO;
                    uint64_t curML0 = (iterML0 == mL0Cnt - 1) ? (m_ - (mL0Cnt - 1) * baseM) : baseM;
                    // BMN copies all frames together; MBN writes one batch at a time.
                    const uint64_t copyBatch = innerBatch == 1 ? curIterBatchL0 : 1UL;
                    uint64_t rows = copyBatch * curML0;
                    uint64_t alignNL0 = Gemm::CeilAlign(curNL0, Gemm::BLOCK_CUBE);

                    const uint16_t ubSlot = static_cast<uint16_t>(localTileIdx % ubDB_);
                    const uint64_t ubOffset = static_cast<uint64_t>(ubSlot) * (AscendC::TOTAL_UB_SIZE / ubDB_);
                    auto copyUB2GM = asc::te::make_copy(asc::te::copy_ub_to_gm{});
                    Gemm::Sync::WaitForCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(
                        static_cast<uint16_t>(Gemm::Sync::FIXPIPE_AIC_READY_FLAG_BASE + ubSlot));
                    for (uint64_t batchIdx = 0; batchIdx < curIterBatchL0; batchIdx += copyBatch) {
                        uint64_t offsetCGMOfCopyOut = (iter1 * mainIterBatchL0 + batchIdx) * batchStride +
                                                      iterML0 * baseM * rowStride + iterNL0 * baseN;
                        auto ubOut = asc::te::make_tensor(
                            asc::te::make_mem_ptr<asc::te::location::ub, DataTypeIn>(
                                ubOffset + batchIdx * curML0 * alignNL0 * sizeof(DataTypeIn)),
                            Gemm::MakeNDExtLayout<DataTypeIn>(static_cast<int64_t>(rows), static_cast<int64_t>(curNL0),
                                                              static_cast<int64_t>(alignNL0)));
                        auto gmOut = asc::te::make_tensor(
                            asc::te::make_mem_ptr<asc::te::location::gm>(cGmAddr_ + static_cast<uint64_t>(offsetC) +
                                                                         offsetCGMOfCopyOut),
                            Gemm::MakeNDExtLayout<DataTypeOut>(static_cast<int64_t>(rows), static_cast<int64_t>(curNL0),
                                                               static_cast<int64_t>(rowStride)));
                        asc::te::copy(copyUB2GM, gmOut, ubOut);
                    }
                    // Suppress the release after this AIV's last use of the UB slot so every set/wait pair closes
                    // exactly.
                    if (l0CEventId_ + ackReuseStride < totalTiles_) {
                        Gemm::Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(
                            static_cast<uint16_t>(Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + ubSlot));
                    }
                }
                l0CEventId_++;
            }
        }
    }
}

} // namespace Block
} // namespace Epilogue
} // namespace Blaze
