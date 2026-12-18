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
 * \file block_epilogue_gelu_fixpipe.h
 * \brief AIV GELU-tanh epilogue for grouped matmul: shared UB fixpipe output -> GELU -> GM.
 */

#pragma once

#include "kernel_basic_intf.h"
#include "c_api/utils/sys_var.h"
#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/epilogue/tile/compute.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

template <typename DataTypeOut_, typename DataTypeIn_ = float>
class BlockEpilogueGeluFixpipe {
public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;

    struct Params {
        Params() = default;
        // 0: one AIV handles all M rows. 1: two AIVs split the rows across their local UBs.
        uint64_t splitM{1};
    };

    // For a 256 x 256 tile with FP16/BF16 output, the caller must provide enough UB per AIV.
    // Single AIV: 256 KiB FP32 input + 128 KiB output = 384 KiB.
    // Split M: 128 KiB FP32 input + 64 KiB output = 192 KiB per AIV.
    static constexpr uint8_t UB_BUFFER_DEPTH = 1;
    static constexpr uint32_t ROW_PITCH_GRANULARITY = static_cast<uint32_t>(asc_get_vf_len() / sizeof(float));

    using AccumulatorTensorParams = Blaze::Epilogue::Block::AccumulatorTensorParams;

    __aicore__ inline BlockEpilogueGeluFixpipe();
    __aicore__ inline void Init(const Params& params);
    __aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
    __aicore__ inline void operator()(__gm__ DataTypeOut* blockCPtr, int64_t blockM, int64_t blockN, int64_t n,
                                      int64_t baseN);

private:
    static constexpr int64_t SPLIT_M_ALIGN = 2;
    static constexpr uint8_t GELU_V_MTE3_EVENT_ID = 1;
    bool splitM_{true};
    uint64_t blockCnt_{0};
};

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline BlockEpilogueGeluFixpipe<DataTypeOut_, DataTypeIn_>::BlockEpilogueGeluFixpipe()
{
    static_assert(AscendC::Std::is_same_v<DataTypeIn, float>, "GMM GELU Fixpipe input must be FP32.");
    static_assert(AscendC::Std::is_same_v<DataTypeOut, float> || AscendC::Std::is_same_v<DataTypeOut, bfloat16_t> ||
                      AscendC::Std::is_same_v<DataTypeOut, half>,
                  "GMM GELU Fixpipe output must be float, bfloat16_t or half.");
}

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline void BlockEpilogueGeluFixpipe<DataTypeOut_, DataTypeIn_>::Init(const Params& params)
{
    splitM_ = params.splitM != 0;
}

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline auto BlockEpilogueGeluFixpipe<DataTypeOut_, DataTypeIn_>::GetAccumulatorTensor(
    const AccumulatorTensorParams& params) const
{
    const int64_t rowPitch = Gemm::CeilAlign(params.cols, static_cast<int64_t>(ROW_PITCH_GRANULARITY));
    const uint64_t offset = static_cast<uint64_t>(params.slot) * AscendC::TOTAL_UB_SIZE / UB_BUFFER_DEPTH;
    return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, DataTypeIn>(offset),
                                Gemm::MakeNDExtLayout<DataTypeIn>(params.rows, rowPitch, rowPitch));
}

template <typename DataTypeOut_, typename DataTypeIn_>
__aicore__ inline void BlockEpilogueGeluFixpipe<DataTypeOut_, DataTypeIn_>::operator()(__gm__ DataTypeOut* blockCPtr,
                                                                                       int64_t blockM, int64_t blockN,
                                                                                       int64_t n, int64_t baseN)
{
    const int64_t subBlockIdx = asc_get_sub_block_id();
    if (!splitM_ && subBlockIdx != 0) {
        return;
    }

    const int64_t rowsPerAiv = splitM_ ? Gemm::CeilDiv(blockM, asc_get_sub_block_num()) : blockM;
    const int64_t localMOffset = splitM_ ? subBlockIdx * rowsPerAiv : 0L;
    const int64_t localRows = Gemm::Min(rowsPerAiv, blockM - localMOffset);
    // Fixpipe writes each half to its own UB and pads the single-AIV input to an even row count.
    const int64_t srcRegionRows = splitM_ ? rowsPerAiv : Gemm::CeilAlign(blockM, SPLIT_M_ALIGN);
    const int64_t curBaseN = Gemm::Min(blockN, baseN);
    const int64_t nIter = Gemm::CeilDiv(blockN, curBaseN);
    constexpr int64_t UB_SLOT_BYTES = static_cast<int64_t>(AscendC::TOTAL_UB_SIZE / UB_BUFFER_DEPTH);
    auto copyUbToGm = asc::te::make_copy(asc::te::copy_ub_to_gm{});

    for (int64_t nIdx = 0; nIdx < nIter; ++nIdx) {
        const int64_t tileN = nIdx + 1 == nIter ? blockN - curBaseN * nIdx : curBaseN;
        const int64_t rowPitch = Gemm::CeilAlign(tileN, static_cast<int64_t>(ROW_PITCH_GRANULARITY));
        const uint16_t slot = UB_BUFFER_DEPTH > 1U ? static_cast<uint16_t>(blockCnt_ & 1UL) : 0U;
        const int64_t srcOffsetBytes = static_cast<int64_t>(slot) * UB_SLOT_BYTES;
        int64_t dstOffsetBytes = srcOffsetBytes;
        if constexpr (!AscendC::Std::is_same_v<DataTypeOut, DataTypeIn>) {
            // The narrowed output follows the entire padded FP32 input region in the same UB slot.
            const int64_t rowBytes = rowPitch * static_cast<int64_t>(sizeof(DataTypeIn));
            dstOffsetBytes += Gemm::CeilAlign(srcRegionRows * rowBytes, static_cast<int64_t>(AscendC::ONE_BLK_SIZE));
        }

        Gemm::Sync::WaitForCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(Gemm::Sync::FIXPIPE_AIC_READY_FLAG_BASE + slot);
        if (localRows > 0) {
            auto ubGeluSrcLayout = Gemm::MakeNDExtLayout<DataTypeIn>(localRows, rowPitch, rowPitch);
            auto ubGeluSrc = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub, DataTypeIn>(srcOffsetBytes), ubGeluSrcLayout);
            auto ubGeluDstLayout = Gemm::MakeNDExtLayout<DataTypeOut>(localRows, rowPitch, rowPitch);
            auto ubGeluDst = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub, DataTypeOut>(dstOffsetBytes), ubGeluDstLayout);
            Tile::Gelu<Tile::GeluTanhTag>::Run(ubGeluSrc, ubGeluDst);
        }

        // Even an empty split-M half must order its MTE3 ACK after the V-side READY wait.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(GELU_V_MTE3_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(GELU_V_MTE3_EVENT_ID);
        if (localRows > 0) {
            const int64_t gmOffset = localMOffset * n + nIdx * curBaseN;
            auto gmLayout = Gemm::MakeNDExtLayout<DataTypeOut>(localRows, tileN, n);
            auto gmTile = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(blockCPtr + gmOffset),
                                               gmLayout);
            auto ubCopyLayout = Gemm::MakeNDExtLayout<DataTypeOut>(localRows, tileN, rowPitch);
            auto ubCopy = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub, DataTypeOut>(dstOffsetBytes), ubCopyLayout);
            asc::te::copy(copyUbToGm, gmTile, ubCopy);
        }
        Gemm::Sync::NotifyCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_MTE3>(Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot);
        ++blockCnt_;
    }
}

} // namespace Block
} // namespace Epilogue
} // namespace Blaze
