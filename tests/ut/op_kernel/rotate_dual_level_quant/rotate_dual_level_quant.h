/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#ifdef ASCENDC_CPU_DEBUG
#include "blaze_kernel_stub.h"
#endif
#include "kernel_operator.h"
#include "blaze/epilogue/block/block_epilogue_rotate_quant.h"
#include "blaze/gemm/kernel/kernel_universal.h"

#ifdef ASCENDC_CPU_DEBUG
#undef half
#endif

namespace RotateDualLevelQuantUT {
namespace Gemm = Blaze::Gemm;
using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using SchedulerShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t, int64_t>;
constexpr uint32_t LEVEL0_COLS = 512;
constexpr uint32_t MX_COLS = 32;
constexpr uint32_t AIV_COUNT = 2;
constexpr uint32_t FIXPIPE_READ_GUARD = 512;
// Keep both L0B weight tiles within capacity for all rotation widths, including K=256.
constexpr uint32_t MAX_BASE_K = 64;

struct CaseTiling {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t baseM;
    uint32_t rotations;
    uint32_t slots;
    uint32_t groupCount;
    uint32_t groupListType;
    bool clamp{false};
    bool useFoldedPanels{false};
};

struct Buffers {
    GM_ADDR x;
    GM_ADDR rotation;
    GM_ADDR groups;
    GM_ADDR y;
    GM_ADDR scale0;
    GM_ADDR scale1;
    GM_ADDR visits;
};

enum class Callback { COMPLETE, FOLDED, GROUP_TAIL };
struct Visit {
    uint32_t count;
    Callback callback;
};

template <class OutputType_>
using QuantEpilogue = Blaze::Epilogue::Block::BlockEpilogueRotateQuant<
    bfloat16_t, OutputType_, fp8_e8m0_t, Blaze::Epilogue::Fusion::DefaultFusion<OutputType_, bfloat16_t>, true>;

// Keep the production Cube, scheduler and slot protocol. Record which logical Level0 blocks
// the kernel submits to each AIV without relying on simulated RegBase arithmetic.
template <class OutputType_>
class RecordingEpilogue {
public:
    using Public = QuantEpilogue<OutputType_>;
    using DataTypeIn = bfloat16_t;
    using BlockCoord = typename Public::BlockCoord;
    using BlockShape = typename Public::BlockShape;
    static constexpr bool ENABLE_LEVEL0 = true;
    static constexpr uint32_t NORMALIZED_COLS = Public::NORMALIZED_COLS;
    struct Params : Public::Params {
        GM_ADDR visits{};
    };

    __aicore__ inline auto GetAccumulatorTensor(const Blaze::Epilogue::Block::AccumulatorTensorParams& p) const
    {
        return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(
                                        p.slot * (AscendC::TOTAL_UB_SIZE / Gemm::DOUBLE_BUFFER_COUNT)),
                                    asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(p.rows, p.cols));
    }

    __aicore__ inline void Init(const Params& p)
    {
        k_ = p.level0.rotK;
        cols_ = asc::te::get<Gemm::MNK_N>(p.mx.problemShape);
        blocksPerRow_ = p.level0.scalesPerRow;
        blocks_ = asc::te::get<Gemm::MNK_M>(p.mx.problemShape) * blocksPerRow_;
        slots_ = p.mx.ubDB;
        folded_ = p.level0.rqPanels;
        visits_ = reinterpret_cast<__gm__ Visit*>(p.visits) + AscendC::GetBlockIdx() * (blocks_ + 1);
    }

    __aicore__ inline void operator()(const BlockShape& shape, const BlockCoord& coord)
    {
        const int64_t rows = asc::te::get<Gemm::MNK_M>(shape);
        const int64_t first = asc::te::get<Gemm::MNK_M>(coord);
        if (folded_) {
            const int64_t tileCols = asc::te::get<Gemm::MNK_N>(shape);
            if (tileCols > asc::te::get<Gemm::MNK_K>(shape)) {
                ConsumeSlices(tileCols / k_);
                Record(first * blocksPerRow_ + asc::te::get<Gemm::MNK_N>(coord) / LEVEL0_COLS, Callback::GROUP_TAIL);
                return;
            }
            ConsumeSlices(1);
            const int64_t width = Gemm::Min<int64_t>(cols_, LEVEL0_COLS);
            const int64_t firstHalf = Gemm::CeilDiv(rows, int64_t{AIV_COUNT});
            if ((first * k_) % width != 0 || (rows * k_) % width != 0 || (firstHalf * k_) % width != 0) {
                Record(blocks_, Callback::FOLDED); // Extra entry records a split Level0 block.
                return;
            }
            for (int64_t i = 0; i < rows * k_ / width; ++i) {
                Record(first * k_ / width + i, Callback::FOLDED);
            }
        } else {
            const int64_t col = asc::te::get<Gemm::MNK_N>(coord);
            ConsumeSlices(asc::te::get<Gemm::MNK_N>(shape) / k_);
            for (int64_t row = first; row < first + rows; ++row) {
                Record(row * blocksPerRow_ + col / LEVEL0_COLS, Callback::COMPLETE);
            }
        }
    }

private:
    __aicore__ inline void Record(int64_t index, Callback kind)
    {
        auto& visit = visits_[index >= 0 && index < blocks_ ? index : blocks_];
        ++visit.count;
        visit.callback = kind;
    }

    __aicore__ inline void ConsumeSlices(int64_t count)
    {
        for (int64_t i = 0; i < count; ++i) {
            const uint32_t slot = sequence_++ % slots_;
            Gemm::Sync::WaitForCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(Gemm::Sync::FIXPIPE_AIC_READY_FLAG_BASE +
                                                                         slot);
            // The probe reads no UB data. Wait and acknowledge on the same pipe.
            Gemm::Sync::NotifyCube<Gemm::Sync::SYNC_MODE_INTRA, PIPE_V>(Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot);
        }
    }

    int64_t blocks_{};
    int64_t blocksPerRow_{};
    int64_t cols_{};
    uint32_t k_{};
    uint32_t slots_{};
    uint32_t sequence_{};
    bool folded_{};
    __gm__ Visit* visits_{};
};

template <class InputType_, class OutputType_, bool Grouped_, bool RecordVisits_>
__global__ __aicore__ void KernelEntry(CaseTiling tile, Buffers gm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using Layout = asc::te::nd_ext_layout_ptn;
    using Policy = Gemm::MatmulMultiBlockFixpipeOpti<Gemm::ND_ALIG_1V2_FIXPIPE, Gemm::OP_TYPE_QUANT,
                                                     Gemm::KernelMmadRotateDualLevelQuant, 0>;
    using Mmad = Gemm::Block::BlockMmad<Policy, InputType_, Layout, InputType_, Layout, bfloat16_t, Layout, InputType_,
                                        Layout>;
    using Epilogue = AscendC::Std::conditional_t<RecordVisits_, RecordingEpilogue<OutputType_>,
                                                 QuantEpilogue<OutputType_>>;
    using NormalScheduler = Gemm::Block::BlockSchedulerMatmulBasic<SchedulerShape>;
    using Scheduler = AscendC::Std::conditional_t<Grouped_, Gemm::Block::BlockSchedulerGmmNoQuant, NormalScheduler>;
    using Kernel = Gemm::Kernel::GemmUniversal<Shape, Mmad, Epilogue, Scheduler>;
    constexpr uint32_t C0_BF16 = AscendC::ONE_BLK_SIZE / sizeof(bfloat16_t);
    const Shape original{tile.m, tile.n, tile.k, tile.rotations};
    const int64_t foldedM = static_cast<int64_t>(tile.m) * (tile.n / tile.k);
    const uint32_t rowsPerAiv = Gemm::CeilDiv(tile.baseM, AIV_COUNT);
    const uint32_t receiveBytes = rowsPerAiv * tile.k * sizeof(bfloat16_t) + FIXPIPE_READ_GUARD;
    typename Kernel::Params params{};
    params.mmadParams = {gm.x,
                         gm.rotation,
                         nullptr,
                         nullptr,
                         gm.groups,
                         nullptr,
                         tile.k,
                         tile.baseM,
                         tile.k,
                         tile.k,
                         tile.baseM,
                         tile.k,
                         Gemm::Min(tile.k, MAX_BASE_K),
                         /*l1Stages=*/2,
                         /*l0cStages=*/2,
                         /*splitM=*/1,
                         static_cast<uint8_t>(tile.slots),
                         0,
                         C0_BF16};
    auto& epilogue = params.epilogueParams;
    const uint32_t bankStride = tile.slots == Gemm::DOUBLE_BUFFER_COUNT ? AscendC::TOTAL_UB_SIZE / tile.slots : 0;
    constexpr int64_t RINT = 4;
    constexpr int64_t SCALE_ALG = AscendC::IsSameType<OutputType_, fp4x2_e2m1_t>::value ? 0 : 1;
    epilogue.mx = {gm.y, gm.scale1, original, {}, false, -1, RINT, SCALE_ALG, 0, 0, tile.slots, true};
    epilogue.level0 = {gm.scale0,
                       Gemm::CeilDiv(tile.n, LEVEL0_COLS),
                       rowsPerAiv,
                       tile.k,
                       receiveBytes,
                       tile.k,
                       0,
                       QuantEpilogue<OutputType_>::NORMALIZED_WORKSPACE_BYTES,
                       bfloat16_t(0.5f),
                       tile.clamp,
                       bankStride,
                       tile.useFoldedPanels};
    if constexpr (RecordVisits_) {
        epilogue.visits = gm.visits;
    }
    params.foldedGroupPanels = tile.useFoldedPanels;
    params.problemShape = original;
    if constexpr (Grouped_) {
        using MatrixView = typename Scheduler::MatrixView;
        params.groupListGmAddr = gm.groups;
        params.schedulerParams = {static_cast<int32_t>(tile.baseM),
                                  static_cast<int32_t>(tile.useFoldedPanels ? tile.k : LEVEL0_COLS),
                                  1,
                                  1,
                                  1,
                                  1,
                                  0,
                                  tile.groupCount,
                                  tile.useFoldedPanels ? foldedM : tile.m,
                                  true,
                                  true,
                                  true,
                                  false,
                                  false,
                                  sizeof(InputType_),
                                  tile.groupListType,
                                  tile.useFoldedPanels ? MatrixView::BatchTransposedA : MatrixView::Matrix};
    } else {
        params.schedulerParams = {tile.baseM, LEVEL0_COLS, tile.k, tile.baseM, LEVEL0_COLS, tile.k, 1, 1};
    }
    Kernel kernel;
    kernel(params);
}
} // namespace RotateDualLevelQuantUT
