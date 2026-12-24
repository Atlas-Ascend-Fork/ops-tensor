/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*! \file block_epilogue_inplace_add.h
 * \brief FP32 Fixpipe UB result + existing GM output -> UB add -> GM
 */

#pragma once

#include "kernel_basic_intf.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/gemm/utils/buffer_manager.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"

namespace Blaze::Epilogue::Block {

class BlockEpilogueInplaceAdd {
public:
    using AccumulatorTensorParams = Blaze::Epilogue::Block::AccumulatorTensorParams;

    static constexpr int64_t MAX_CHUNK_ROWS = 64;
    static constexpr uint16_t MAX_SLOTS = Gemm::Sync::FIXPIPE_MAX_SLOT_COUNT;

    struct Params {
        int64_t baseM{128};
        int64_t baseN{128};
        int64_t ubPanelM{0};
        uint64_t buffer{2};
        // Non-zero value specifies the rows accumulated per add chunk; 0 derives it from the UB budget.
        uint64_t addChunkRows{0};
    };

    __aicore__ inline void Init(const Params& params)
    {
        buffer_ = static_cast<uint16_t>(
            Blaze::Gemm::Min(Blaze::Gemm::Max<uint64_t>(params.buffer, 1UL), static_cast<uint64_t>(MAX_SLOTS)));
        config_ = MakeBufferConfig(params.baseM, params.baseN, static_cast<int64_t>(AscendC::TOTAL_UB_SIZE),
                                   params.ubPanelM, static_cast<int64_t>(params.addChunkRows));
        if (config_.stageM <= 0) {
            return;
        }
        if ASCEND_IS_AIV {
            for (uint16_t slot = 0; slot < buffer_; ++slot) {
                Gemm::Sync::NotifyCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE +
                                                                            slot);
            }
        }
    }

    __aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const
    {
        const uint16_t slot = static_cast<uint16_t>(params.slot % buffer_);
        const int64_t rows = (Gemm::Min(params.rows, static_cast<int64_t>(Blaze::Gemm::MIX_CV_RATIO) * config_.stageM) +
                              1) &
                             ~static_cast<int64_t>(1);
        const int64_t rowPitch = Gemm::CeilAlign(params.cols, static_cast<int64_t>(ROW_PITCH_GRANULARITY));
        return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(slot * config_.resultBytes),
                                    Gemm::MakeNDExtLayout<float>(rows, params.cols, rowPitch));
    }

    __aicore__ inline ~BlockEpilogueInplaceAdd()
    {
        if (config_.stageM <= 0) {
            return;
        }
        if ASCEND_IS_AIC {
            for (uint16_t slot = 0; slot < buffer_; ++slot) {
                Gemm::Sync::WaitForVector<Gemm::Sync::SYNC_MODE_INTRA, PIPE_FIX>(
                    Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot, Blaze::Gemm::MIX_CV_RATIO != 1U);
            }
        }
    }

    template <typename TensorUbC, typename TensorC>
    __aicore__ inline void operator()(const TensorUbC& ubResult, const TensorC& gmC, int64_t m, int64_t n,
                                      uint64_t panelIndex = 0);

private:
    static constexpr uint32_t ROW_PITCH_GRANULARITY = 64;

    struct BufferConfig {
        int64_t chunkRows{0};
        int64_t stageM{0};
        int64_t resultBytes{0};
        int64_t chunkBytes{0};
    };

    // UB layout, per AIV lane (result slots and input chunks both live in each
    // lane's local UB): [result 0 .. result buffer-1][old C 0 .. old C buffer-1].
    // In padded FP32 rows the per-slot budget is panelRows + inputChunkRows
    // (plus one guard vector per chunk) <= totalRows / buffer.
    // The 1:2 split-M fixpipe writes each panel's halves to both AIV lanes at
    // the same slot offset; each AIV drains its own half chunk by chunk
    // (MTE2 -> V -> MTE3). The 1:1 lane runs the same layout with DB prefetch.
    __aicore__ inline BufferConfig MakeBufferConfig(int64_t baseM, int64_t baseN, int64_t ubBytes, int64_t ubPanelM,
                                                    int64_t addChunkRows) const
    {
        constexpr int64_t PANEL_ROW_ALIGNMENT = 16;
        constexpr int64_t INPUT_RESERVE_ROWS = 16;
        constexpr int64_t INPUT_RESERVE_TOTAL_ROWS = 32;
        constexpr int64_t GUARD_BYTES = asc_get_vf_len();
        BufferConfig config{};
        if (baseM <= 0 || baseN <= 0 || ubBytes <= 0 || addChunkRows < 0 || ubPanelM < 0 || ubPanelM > baseM) {
            return config;
        }
        const int64_t rowPitch = Gemm::CeilAlign(baseN, static_cast<int64_t>(ROW_PITCH_GRANULARITY));
        const int64_t rowBytes = rowPitch * sizeof(float);
        const int64_t totalRows = ubBytes / rowBytes;
        // Each slot needs at least one result row and one old-C row.
        if (totalRows < 2 * static_cast<int64_t>(buffer_)) {
            return config;
        }
        const int64_t rowsPerSlot = totalRows / buffer_;
        const int64_t reserveLimit = rowsPerSlot / 2;
        const int64_t reservePerChunk = INPUT_RESERVE_TOTAL_ROWS / buffer_;
        const int64_t reservedInputRows = Gemm::Min(Gemm::Min(INPUT_RESERVE_ROWS, reservePerChunk), reserveLimit);
        const int64_t desiredRows = Blaze::Gemm::CeilDiv(baseM, static_cast<int64_t>(Blaze::Gemm::MIX_CV_RATIO));
        const int64_t initialInputRows = Gemm::Min(desiredRows, reservedInputRows);
        const int64_t maxPanelRows = rowsPerSlot - initialInputRows;
        int64_t panelRows = desiredRows;
        if (desiredRows > maxPanelRows) {
            const int64_t halfTileRows = (desiredRows + 1) / 2;
            const int64_t alignedHalfTileRows = (halfTileRows + PANEL_ROW_ALIGNMENT - 1) / PANEL_ROW_ALIGNMENT *
                                                PANEL_ROW_ALIGNMENT;
            const int64_t alignedCapacity = maxPanelRows >= PANEL_ROW_ALIGNMENT ?
                                                maxPanelRows / PANEL_ROW_ALIGNMENT * PANEL_ROW_ALIGNMENT :
                                                maxPanelRows;
            panelRows = alignedHalfTileRows < alignedCapacity ? alignedHalfTileRows : alignedCapacity;
        }
        if (ubPanelM > 0) {
            if (ubPanelM >= rowsPerSlot) {
                return config;
            }
            panelRows = ubPanelM;
        }
        // One guard vector per chunk slot: the last unmasked row read of a
        // packed chunk may fetch a full vector past its valid rows.
        const int64_t guardRows = (GUARD_BYTES + rowBytes - 1) / rowBytes;
        // The even-padded result slot and its guard band must still leave one input
        // row: clamp the panel so every valid config keeps chunkRows >= 1.
        const int64_t maxResultRows = (rowsPerSlot - guardRows - 1) & ~static_cast<int64_t>(1);
        panelRows = Gemm::Min(panelRows, maxResultRows);
        if (panelRows <= 0) {
            return config;
        }
        // Even-rounded rows: the split-M fixpipe pads odd M, so the slot layout
        // and the remaining-row budget both use the padded count.
        const int64_t resultRows = (panelRows + 1) & ~static_cast<int64_t>(1);
        const int64_t remainingInputRows = rowsPerSlot - resultRows;
        const int64_t budgetedInputRows = remainingInputRows > guardRows ? remainingInputRows - guardRows : 0;
        const int64_t chunkRowsCap = addChunkRows > 0 ? addChunkRows : MAX_CHUNK_ROWS;
        const int64_t cappedInputRows = budgetedInputRows < chunkRowsCap ? budgetedInputRows : chunkRowsCap;
        const int64_t inputChunkRows = cappedInputRows < panelRows ? cappedInputRows : panelRows;
        config.stageM = panelRows;
        config.chunkRows = inputChunkRows;
        config.resultBytes = resultRows * rowBytes;
        config.chunkBytes = inputChunkRows * rowBytes + GUARD_BYTES;
        return config;
    }

    __aicore__ inline Gemm::BufferSlot GetInputSlot(uint16_t buffer, int64_t inputBase) const
    {
        const int64_t offset = inputBase + buffer * config_.chunkBytes;
        return {static_cast<uint64_t>(offset), static_cast<uint8_t>(buffer)};
    }

    __aicore__ inline auto MakeInputTensor(uint16_t buffer, int64_t rows, int64_t n, int64_t rowPitch,
                                           int64_t inputBase) const
    {
        return asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub, float>(GetInputSlot(buffer, inputBase).Addr()),
            Gemm::MakeNDExtLayout<float>(rows, n, rowPitch));
    }

    // DB path only (1:1): prefetch-ahead - MTE2 loads the following chunks'
    // old-y before the ready wait.
    template <typename TensorC>
    __aicore__ inline void Prefetch(const TensorC& gmC, int64_t row, int64_t m, int64_t n, int64_t rowPitch,
                                    uint16_t buffer, int64_t inputBase) const
    {
        const int64_t rows = Gemm::Min(config_.chunkRows, m - row);
        auto oldChunk = MakeInputTensor(buffer, rows, n, rowPitch, inputBase);
        auto gmChunk = gmC.slice(asc::te::make_coord(row, 0L), asc::te::make_shape(rows, n));
        const auto inputSlot = GetInputSlot(buffer, inputBase);
        Gemm::LockMte2(inputSlot.Id());
        asc::te::copy(asc::te::make_copy(asc::te::copy_gm_to_ub{}), oldChunk, gmChunk);
        Gemm::UnLockMte2(inputSlot.Id());
    }

    static __simd_vf__ inline void AddChunk(__ubuf__ float* old, __ubuf__ float* delta, uint32_t rows, uint32_t n,
                                            uint32_t rowPitch)
    {
        constexpr uint32_t FLOATS_PER_VECTOR = AscendC::GetVecLen() / sizeof(float);
        // A contiguous multirow chunk needs only one vector loop. Keep the row
        // loop for padded N tails so padding never participates in the output.
        const uint32_t rowCount = n == rowPitch ? 1U : rows;
        const uint32_t elements = n == rowPitch ? rows * n : n;
        const uint16_t repeats = static_cast<uint16_t>((elements + FLOATS_PER_VECTOR - 1) / FLOATS_PER_VECTOR);
        for (uint32_t row = 0; row < rowCount; ++row) {
            uint32_t remaining = elements;
            for (uint16_t i = 0; i < repeats; ++i) {
                auto mask = AscendC::Reg::UpdateMask<float>(remaining);
                const uint32_t offset = row * rowPitch + i * FLOATS_PER_VECTOR;
                AscendC::Reg::RegTensor<float> oldReg;
                AscendC::Reg::RegTensor<float> deltaReg;
                AscendC::Reg::DataCopy(oldReg, old + offset);
                AscendC::Reg::DataCopy(deltaReg, delta + offset);
                AscendC::Reg::Add(oldReg, oldReg, deltaReg, mask);
                AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(old + offset, oldReg, mask);
            }
        }
    }

    uint16_t buffer_{MAX_SLOTS};
    BufferConfig config_{};

    template <typename TensorC>
    __aicore__ inline void ProcessChunksAdd(const TensorC& gmC, __ubuf__ float* deltaBase, int64_t rowStart,
                                            int64_t rows, int64_t n, int64_t rowPitch, int64_t chunkCount,
                                            uint16_t readyFlag, int64_t inputBase);
};

template <typename TensorUbC, typename TensorC>
__aicore__ inline void BlockEpilogueInplaceAdd::operator()(const TensorUbC& ubResult, const TensorC& gmC, int64_t m,
                                                           int64_t n, uint64_t panelIndex)
{
    using ElementType = asc::te::get_attribute_element_type<typename TensorC::element_type*>;
    static_assert(AscendC::Std::is_same_v<ElementType, float>, "InplaceAdd requires FP32 output.");
    static_assert(AscendC::Std::is_same_v<asc::te::get_mem_location<TensorUbC>, asc::te::location::ub>,
                  "InplaceAdd matmul intermediate tensor must be located in UB.");

    const uint16_t slot = static_cast<uint16_t>(panelIndex % buffer_);
    const uint16_t readyFlag = Gemm::Sync::FIXPIPE_AIC_READY_FLAG_BASE + slot;
    const uint16_t ackFlag = Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot;
    __ubuf__ float* deltaBase = ubResult.data().get();
    const int64_t rowPitch = Gemm::CeilAlign(n, static_cast<int64_t>(ROW_PITCH_GRANULARITY));

    // Row split derives from the launch topology constant: MIX_CV_RATIO is the
    // actual launch topology; a GetTaskRation() mismatch is an illegal launch.
    const int64_t subBlockIdx = static_cast<int64_t>(AscendC::GetSubBlockIdx());
    const int64_t halfM = Blaze::Gemm::CeilDiv(m, static_cast<int64_t>(Blaze::Gemm::MIX_CV_RATIO));
    const int64_t rowStart = subBlockIdx * halfM;
    const int64_t rows = Blaze::Gemm::Max(static_cast<int64_t>(0), Blaze::Gemm::Min(halfM, m - rowStart));

    const int64_t inputBase = static_cast<int64_t>(buffer_) * config_.resultBytes;

    if (config_.chunkRows <= 0) {
        Gemm::Sync::WaitForCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(readyFlag);
        Gemm::Sync::NotifyCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(ackFlag);
        return;
    }

    const int64_t chunkCount = Gemm::CeilDiv(rows, config_.chunkRows);
    ProcessChunksAdd(gmC, deltaBase, rowStart, rows, n, rowPitch, chunkCount, readyFlag, inputBase);
    Gemm::Sync::NotifyCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(ackFlag);
}

// Per-chunk consumption: the V add and the MTE3 storeback stages are shared; input
// chunks rotate across buffer_ buffers (adjacent chunks use disjoint flag groups,
// so the hardware can overlap them). The GM->UB load is the only path difference:
// the DB path (1:1) prefetches ahead, the 1:2 path loads inline in the loop.
template <typename TensorC>
__aicore__ inline void BlockEpilogueInplaceAdd::ProcessChunksAdd(const TensorC& gmC, __ubuf__ float* deltaBase,
                                                                 int64_t rowStart, int64_t rows, int64_t n,
                                                                 int64_t rowPitch, int64_t chunkCount,
                                                                 uint16_t readyFlag, int64_t inputBase)
{
    const int64_t endBound = rowStart + rows;
    if constexpr (Blaze::Gemm::MIX_CV_RATIO == 1U) {
        for (uint16_t buffer = 0; buffer < buffer_ && buffer < chunkCount; ++buffer) {
            Prefetch(gmC, rowStart + buffer * config_.chunkRows, endBound, n, rowPitch, buffer, inputBase);
        }
    }
    Gemm::Sync::WaitForCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(readyFlag);
    for (int64_t chunk = 0; chunk < chunkCount; ++chunk) {
        const uint16_t buffer = static_cast<uint16_t>(chunk % buffer_);
        const int64_t row = chunk * config_.chunkRows;
        const int64_t chunkRows = Gemm::Min(config_.chunkRows, rows - row);
        auto oldChunk = MakeInputTensor(buffer, chunkRows, n, rowPitch, inputBase);
        auto gmChunk = gmC.slice(asc::te::make_coord(rowStart + row, 0L), asc::te::make_shape(chunkRows, n));
        const auto inputSlot = GetInputSlot(buffer, inputBase);
        if constexpr (Blaze::Gemm::MIX_CV_RATIO != 1U) {
            Gemm::LockMte2(inputSlot.Id());
            asc::te::copy(asc::te::make_copy(asc::te::copy_gm_to_ub{}), oldChunk, gmChunk);
            Gemm::UnLockMte2(inputSlot.Id());
        }
        {
            Gemm::LockV(inputSlot.Id());
            asc_vf_call<AddChunk>(oldChunk.data().get(), deltaBase + row * rowPitch, static_cast<uint32_t>(chunkRows),
                                  static_cast<uint32_t>(n), static_cast<uint32_t>(rowPitch));
            Gemm::UnLockV(inputSlot.Id());
        }
        {
            Gemm::LockMte3(inputSlot.Id());
            asc::te::copy(asc::te::make_copy(asc::te::copy_ub_to_gm{}), gmChunk, oldChunk);
            Gemm::UnLockMte3(inputSlot.Id());
        }
        if constexpr (Blaze::Gemm::MIX_CV_RATIO == 1U) {
            const int64_t nextRow = (chunk + buffer_) * config_.chunkRows;
            if (nextRow < rows) {
                Prefetch(gmC, rowStart + nextRow, endBound, n, rowPitch, buffer, inputBase);
            }
        }
    }
}

} // namespace Blaze::Epilogue::Block
