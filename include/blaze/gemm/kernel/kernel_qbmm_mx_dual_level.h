/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */
#pragma once
#include "blaze/gemm/kernel/kernel_universal_decl.h"
#include "kernel_basic_intf.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "tensor_api/tensor.h"

namespace Blaze::Gemm::Kernel {
// QBMM dual-level MX specialization. Each output tile owns the complete K reduction.
template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler,
                    AscendC::Std::enable_if_t<AscendC::Std::is_same_v<
                        KernelQbmmWithDualLevelScaleMx, typename BlockMmad::DispatchPolicy::ScheduleType>>> {
public:
    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutB = typename BlockMmad::LayoutB;
    using BlockShape = typename BlockMmad::BlockShape;
    using BlockCoord = typename BlockScheduler::BlockCoord;
    using BlockMmadParams = typename BlockMmad::Params;
    using BlockSchedulerParams = typename BlockScheduler::Params;
    using EpilogueParams = typename BlockEpilogue::Params;
    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockSchedulerParams schParams;
        EpilogueParams epilogueParams;
    };

private:
    static constexpr uint64_t LEVEL0_K = 512;        // Level-0 quantization segment width in K elements.
    static constexpr uint64_t SCALE_WINDOW_K = 4096; // K range covered by one Level-1 scale window cached in L1.
    static constexpr uint32_t PARTIAL_BUFFERS = 2;   // UB ping-pong slot count for FP32 partial handoff.
    static_assert(IsFp4E2M1<AType>() && IsFp4E2M1<BType>());
    static_assert(!IsTrans<LayoutA>::value && IsTrans<LayoutB>::value && IsWeightNz<LayoutB>::value);
    static_assert(PARTIAL_BUFFERS <= Sync::FIXPIPE_MAX_SLOT_COUNT);
    class PartialTiles {
    public:
        struct Tile {
            int64_t m;
            int64_t n;
            int64_t rows;
            int64_t cols;
        };
        __aicore__ inline PartialTiles(int64_t rows, int64_t cols) : rows_(rows), cols_(cols) {}
        __aicore__ inline bool Next(Tile& tile)
        {
            if (rows_ <= 0 || n_ >= cols_) {
                return false;
            }
            tile = {m_, n_, Min(BlockMmad::DUAL_LEVEL_L0_BASE_M, rows_ - m_),
                    Min(BlockMmad::DUAL_LEVEL_L0_BASE_N, cols_ - n_)};
            m_ += BlockMmad::DUAL_LEVEL_L0_BASE_M;
            if (m_ >= rows_) {
                m_ = 0;
                n_ += BlockMmad::DUAL_LEVEL_L0_BASE_N;
            }
            return true;
        }

    private:
        int64_t rows_, cols_;
        int64_t m_{0}, n_{0};
    };
    // Sequence remains continuous across output tiles on AIC and both AIVs.
    class PartialChannel {
    public:
        __aicore__ inline uint32_t BufferIndex() const { return sequence_ % PARTIAL_BUFFERS; }
        __aicore__ inline void InitConsumer() const
        {
            for (uint32_t i = 0; i < PARTIAL_BUFFERS; ++i) {
                Sync::NotifyCube(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + i);
            }
        }
        __aicore__ inline void Acquire() const
        {
            Sync::WaitForVector(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + BufferIndex(), true);
        }
        __aicore__ inline void Publish()
        {
            Sync::NotifyVector(Sync::FIXPIPE_AIC_READY_FLAG_BASE + BufferIndex(), true);
            ++sequence_;
        }
        __aicore__ inline void WaitReady() const
        {
            Sync::WaitForCube(Sync::FIXPIPE_AIC_READY_FLAG_BASE + BufferIndex());
        }
        __aicore__ inline void Release()
        {
            Sync::NotifyCube(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + BufferIndex());
            ++sequence_;
        }
        __aicore__ inline void DrainProducer() const
        {
            for (uint32_t i = 0; i < PARTIAL_BUFFERS; ++i) {
                Sync::WaitForVector(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + i, true);
            }
        }

    private:
        uint64_t sequence_{0};
    };
    using MakeLayoutA = asc::te::frame_layout_format<LayoutA, AscendC::Std::Int<C0_SIZE_B4>>;
    using MakeLayoutB = asc::te::frame_layout_format<LayoutB, AscendC::Std::Int<C0_SIZE_B4>>;
    using MakeScaleA = asc::te::frame_layout_format<asc::te::scalea_nd_layout_ptn, AscendC::Std::Int<SCALE_C0>>;
    using MakeScaleB = asc::te::frame_layout_format<typename BlockMmad::LayoutScaleB, AscendC::Std::Int<SCALE_C0>>;

public:
    __aicore__ inline void operator()(const Params& params)
    {
        const auto m = asc::te::get<MNK_M>(params.problemShape);
        const auto n = asc::te::get<MNK_N>(params.problemShape);
        const auto k = asc::te::get<MNK_K>(params.problemShape);
        const auto baseM = params.schParams.baseM;
        const auto baseN = params.schParams.baseN;
        const int64_t segmentCount = CeilDiv(k, static_cast<int64_t>(LEVEL0_K));
        const int64_t scaleK = CeilDiv(k, static_cast<int64_t>(MXFP_DIVISOR_SIZE)) * MXFP_MULTI_BASE_SIZE;
        if ASCEND_IS_AIC {
            // M/N configure L1 capacity; internal MMAD micro tiles are at most 128x128.
            const typename BlockMmad::MmadParams config{BlockShape{baseM, baseN, static_cast<int64_t>(LEVEL0_K), 0},
                                                        {LEVEL0_K, LEVEL0_K, SCALE_WINDOW_K},
                                                        false,
                                                        true,
                                                        DOUBLE_BUFFER_COUNT};
            blockMmad_.Init(params.problemShape, config);
        }
        if ASCEND_IS_AIV {
            channel_.InitConsumer();
        }
        auto epilogueParams = params.epilogueParams;
        epilogueParams.segmentCount = segmentCount;
        // Both roles initialize the UB view before AIC requests the partial buffers.
        epilogue_.template Init<BlockMmad::DUAL_LEVEL_L0_BASE_M, BlockMmad::DUAL_LEVEL_L0_BASE_N,
                                BlockMmad::SPLIT_M_ALIGN, PARTIAL_BUFFERS>(epilogueParams);
        const auto& inputs = params.mmadParams;
        auto gmA = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ AType*>(inputs.aGmAddr)),
            MakeLayoutA{}(m, k));
        auto gmB = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ BType*>(inputs.bGmAddr)),
            MakeLayoutB{}(k, n));
        auto gmScaleA = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ fp8_e8m0_t*>(inputs.scaleAGmAddr)),
            MakeScaleA{}(m, scaleK));
        auto gmScaleB = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ fp8_e8m0_t*>(inputs.scaleBGmAddr)),
            MakeScaleB{}(scaleK, n));
        BlockScheduler scheduler(params.problemShape, params.schParams);
        if (params.schParams.mTailTile > 1 || params.schParams.nTailTile > 1) {
            scheduler.UpdateTailTile(params.schParams.mTailTile, params.schParams.nTailTile);
        }
        BlockCoord coord;
        while (scheduler.GetTileIdx(coord)) {
            const auto tile = scheduler.template GetBlockShape<QuantMode::MX_PERGROUP_MODE, QuantMode::MX_PERGROUP_MODE,
                                                               IsWeightNz<LayoutB>::value>(coord);
            const int64_t rows = asc::te::get<IDX_M_TILEIDX>(tile);
            const int64_t cols = asc::te::get<IDX_N_TILEIDX>(tile);
            if (rows <= 0 || cols <= 0) {
                continue;
            }
            int64_t row = 0, col = 0;
            scheduler.GetTileCoord(coord, row, col);
            const BlockShape shape{rows, cols, k, 0};
            if ASCEND_IS_AIC {
                auto blockA = gmA.slice(asc::te::make_coord(row, 0L), asc::te::make_shape(rows, k));
                auto blockB = gmB.slice(asc::te::make_coord(0L, col), asc::te::make_shape(k, cols));
                auto blockSa = gmScaleA.slice(asc::te::make_coord(row, 0L), asc::te::make_shape(rows, scaleK));
                auto blockSb = gmScaleB.slice(asc::te::make_coord(0L, col), asc::te::make_shape(scaleK, cols));
                constexpr auto microM = BlockMmad::DUAL_LEVEL_L0_BASE_M;
                constexpr auto microN = BlockMmad::DUAL_LEVEL_L0_BASE_N;
                using PartialView = decltype(epilogue_.GetAccumulatorTensor({microM, microN, 0}));
                const PartialView buffers[]{epilogue_.GetAccumulatorTensor({microM, microN, 0}),
                                            epilogue_.GetAccumulatorTensor({microM, microN, 1})};
                blockMmad_.template operator()<PartialTiles>(blockA, blockB, blockSa, blockSb, buffers, shape, k,
                                                             LEVEL0_K, channel_);
            }
            if ASCEND_IS_AIV {
                epilogue_.template operator()<PartialTiles>(shape, row * segmentCount, col, col, row * n + col,
                                                            epilogueParams.bias != nullptr, channel_);
            }
        }
        if ASCEND_IS_AIC {
            channel_.DrainProducer();
        }
        // Epilogue destructor waits for the final AIV output DMA and reclaims local events.
    }

private:
    BlockMmad blockMmad_;
    BlockEpilogue epilogue_;
    PartialChannel channel_;
};
} // namespace Blaze::Gemm::Kernel
