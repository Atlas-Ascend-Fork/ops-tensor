/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_matmul_syrk.h
 * \brief Symmetric rank-k update kernel: C = alpha * (A @ A^T) + beta * C.
 *
 * Iterates the compact upper-triangle index space (BlockSchedulerSyrkTriangular,
 * every core receives slots/cores +- 1 tiles). Each processed slot drives one BlockMmadSyrk call that
 * computes C[i, j] from two shared nd2nz L1 fetches (a single Mmad chain per
 * pair, halved cube work). In full mode the scale-add epilogue consumes both
 * fp32 accumulator images: on the 1:2 CV pairing each AIV sub-block receives
 * one image at its own UB base (sub 0 the (i, j) ND fixpipe, sub 1 the (j, i)
 * DN-transposed fixpipe, hardware nz2dn); on the 1:1 pairing the single AIV
 * lane hosts both images in consecutive block-sized slots (slot 0 primary,
 * slot 1 mirror). The mirror epilogue reads the genuine beta * C[j, i] rows --
 * no GM read-back and no symmetric-C assumption anywhere. In up/low mode a
 * single DUAL_DST_SPLIT_M image is emitted and the two AIVs split its rows
 * (half each) over the same triangular tile. Lower-triangle slots are skipped
 * instantly, so the per-core work stays balanced while both GM->L1 traffic
 * and cube work are halved.
 *
 * fill_mode (compile-time template parameter, carried by BlockMmad's
 * DispatchPolicy): "full" writes both triangles as above; "up" writes only
 * the (i, j) ND image; "low" fetches the two row blocks swapped so the cube
 * accumulates the transposed tile directly and writes it at (coordN, coordM).
 * "up"/"low" therefore produce a single ND image and split its rows across
 * the two AIVs (DUAL_DST_SPLIT_M fixpipe, half the rows per sub-block,
 * including the odd-M tail); the NZ2DN + dual-dst combination is not
 * supported by the fixpipe.
 *
 * Host tiling contract (see block_mmad_matmul_syrk.h): the block geometry
 * collapses into one symmetric square (mL1 == nL1 == baseM == baseN ==
 * block), no per-core tail splitting (a single tail block per axis), and
 * block * block * sizeof(float) <= L0C_SIZE / 2 for full / L0C_SIZE for
 * up/low (UB hosts the fp32 accumulator image(s) plus both AIVs' staging).
 */

#pragma once

#include "kernel_basic_intf.h"

#include "blaze/epilogue/block/block_epilogue_fmm_with_scale_add.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_matmul_syrk.h"
#include "blaze/gemm/block/block_scheduler_matmul_syrk.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "blaze/gemm/kernel/kernel_universal_decl.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Kernel {

template <class ProblemShape_, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class GemmUniversal<ProblemShape_, BlockMmad_, BlockEpilogue_, BlockScheduler_,
                    AscendC::Std::enable_if_t<
                        AscendC::Std::is_same_v<KernelMmadSyrk, typename BlockMmad_::DispatchPolicy::ScheduleType>>> {
public:
    using BlockMmad = BlockMmad_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;
    using BlockMmadParams = typename BlockMmad::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using BlockSchedulerParams = typename BlockScheduler::Params;
    using AType = typename BlockMmad::AType;
    using CType = typename BlockMmad::CType;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutC = typename BlockMmad::LayoutC;
    using BlockShape = typename BlockScheduler::BlockShape;
    using TupleShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using MakeLayoutA = asc::te::frame_layout_format<LayoutA, AscendC::Std::Int<asc::te::c0_element<AType>>>;
    using MakeLayoutC = asc::te::frame_layout_format<LayoutC, AscendC::Std::Int<asc::te::c0_element<CType>>>;

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        Params() = default;
    };

    __aicore__ inline GemmUniversal()
    {
        if ASCEND_IS_AIV {
            for (uint32_t cycle = 0U; cycle < IMAGES_PER_LANE; ++cycle) {
                Sync::NotifyCube<MIX_SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);
            }
        }
    }

    __aicore__ inline ~GemmUniversal()
    {
        if ASCEND_IS_AIC {
            for (uint32_t cycle = 0U; cycle < IMAGES_PER_LANE; ++cycle) {
                Sync::WaitForVector<MIX_SYNC_MODE, PIPE_FIX>(AIV_SYNC_AIC_FLAG, true);
            }
        }
    }

    __aicore__ inline void operator()(const Params& params)
    {
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        Init(params);
        if ASCEND_IS_AIV {
            // Both AIV sub-blocks participate: sub 0 runs the (i, j)
            // epilogue, sub 1 the transposed (j, i) epilogue.
            curBlockIdx /= AscendC::GetTaskRation();
        }

        BlockScheduler bs(params.problemShape, params.schParams);
        if (curBlockIdx >= bs.GetCoreNums()) {
            return;
        }

        // FP32 inputs run in HF32 (TF32-mantissa) cube mode; no-op for the
        // 16-bit element types (mirrors the basic matmul kernel).
        Blaze::Gemm::SetHF32(params.schParams.isHf32);

        BlockEpilogue epilogueOp;
        BlockMmad blockMmad;
        auto epilogueParams = params.epilogueParams;
        epilogueParams.baseM = static_cast<int64_t>(params.schParams.block);
        epilogueParams.baseN = static_cast<int64_t>(params.schParams.block);
        epilogueOp.Init(epilogueParams);
        if ASCEND_IS_AIC {
            blockMmad.Init(params.mmadParams);
        }
        MatmulProcess(params, epilogueOp, blockMmad, bs, curBlockIdx, AscendC::GetBlockNum(), bs.GetBlockNums());
        Blaze::Gemm::UnsetHF32(params.schParams.isHf32);
    }

private:
    static constexpr uint8_t FILL_MODE = BlockMmad::DispatchPolicy::FILL_MODE;
    // DUAL_DST_SPLIT_M is only used by the 1:2 pairing; the 1:1 single lane
    // consumes one whole image and masks the triangle element-wise.
    static constexpr bool SPLIT_M = (FILL_MODE != SYRK_FILL_MODE_FULL) && (MIX_CV_RATIO != 1U);
    // Initial free / final drain credits per AIV lane and slot. "full" has
    // two accumulator images ((i,j) and (j,i)); up/low emits a single image.
    static constexpr uint32_t IMAGES_PER_SLOT = 2U;
    static constexpr uint32_t IMAGES_PER_LANE = (FILL_MODE == SYRK_FILL_MODE_FULL) ? (IMAGES_PER_SLOT / MIX_CV_RATIO) :
                                                                                     1U;

    __aicore__ inline auto MakePrimaryTensor(const BlockEpilogue& epilogueOp, int64_t shapeMA, int64_t shapeN) const
    {
        constexpr uint64_t c0 = static_cast<uint64_t>(asc::te::c0_element<CType>);
        int64_t rows = shapeMA;
        int64_t cols = shapeN;
        if constexpr (FILL_MODE == SYRK_FILL_MODE_LOW) {
            rows = shapeN;
            cols = shapeMA;
        }
        const uint64_t paddedRows = (SPLIT_M && (static_cast<uint64_t>(rows) & 1UL) != 0UL) ?
                                        static_cast<uint64_t>(rows) + 1UL :
                                        static_cast<uint64_t>(rows);
        const uint64_t alignedCols = Blaze::Gemm::CeilAlign(static_cast<uint64_t>(cols), c0);
        return epilogueOp.template GetAccumulatorTensor<asc::te::nd_ext_layout_ptn>(
            {static_cast<int64_t>(paddedRows), static_cast<int64_t>(alignedCols), 0U});
    }

    template <typename TensorC>
    __aicore__ inline auto MakeMirrorTensor(const BlockEpilogue& epilogueOp, TensorC& ubTensorC, int64_t shapeMA,
                                            int64_t shapeN) const
    {
        if constexpr (FILL_MODE == SYRK_FILL_MODE_FULL) {
            constexpr uint32_t mirrorSlot = (MIX_CV_RATIO == 1U) ? 1U : 0U;
            const int64_t mirrorRows = static_cast<int64_t>(Blaze::Gemm::CeilAlign(
                static_cast<uint64_t>(shapeMA), static_cast<uint64_t>(asc::te::c0_element<CType>)));
            return epilogueOp.template GetAccumulatorTensor<asc::te::dn_ext_layout_ptn>(
                {mirrorRows, shapeN, mirrorSlot});
        } else {
            return ubTensorC;
        }
    }

    __aicore__ inline void MatmulProcess(const Params& params, BlockEpilogue& epilogueOp, BlockMmad& blockMmad,
                                         BlockScheduler& bs, int64_t curBlockIdx, int64_t coreNums,
                                         int64_t totalBlockNums)
    {
        auto layoutA = MakeLayoutA{}(m_, k_);
        for (int64_t blockIdx = curBlockIdx; blockIdx < totalBlockNums; blockIdx += coreNums) {
            auto blockShape = bs.template GetBlockShape<false, AType>(blockIdx);
            auto blockCoord = bs.GetBlockCoord(blockIdx);
            const int64_t coordM = asc::te::get<MNK_M>(blockCoord);
            const int64_t coordN = asc::te::get<MNK_N>(blockCoord);
            const int64_t batchIdx = asc::te::get<MNK_B>(blockCoord);
            const int64_t shapeM = asc::te::get<MNK_M>(blockShape);
            int64_t shapeN = asc::te::get<MNK_N>(blockShape);
            const int64_t shapeK = asc::te::get<MNK_K>(blockShape);
            shapeN = AscendC::Std::min(shapeN, static_cast<int64_t>(n_) - coordN);
            const bool isDiagonal = (coordN == coordM);
            const bool splitM = SPLIT_M;
            const int64_t shapeMA = AscendC::Std::min(shapeM, static_cast<int64_t>(m_) - coordM);
            if (shapeMA <= 0 || shapeN <= 0) {
                continue;
            }
            TupleShape tileShape{shapeMA, shapeN, shapeK, 1};

            const uint64_t batchOffsetA = static_cast<uint64_t>(batchIdx) * m_ * k_;
            auto gmA = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(aGmAddr_ + batchOffsetA),
                                            layoutA);
            TupleShape tileCoord{coordM, coordN, 0, batchIdx};

            const int64_t offsetC = (batchIdx * static_cast<int64_t>(m_) + coordM) * static_cast<int64_t>(n_) + coordN;
            const int64_t offsetCTransposed = (batchIdx * static_cast<int64_t>(m_) + coordN) *
                                                  static_cast<int64_t>(n_) +
                                              coordM;

            // The fixpipe images carry the NZ-fractal padding of the L0C
            // accumulator: the fractal row is padded to M_ALIGN (2 fp32
            // elements, 8B rows) and the fractal column to C0_ALIGN (the
            // 16-element C0 frame), so the UB image bytes follow the same
            // alignment as the L0C source.
            const int64_t accBytes0 = static_cast<int64_t>(
                Blaze::Gemm::CeilAlign(static_cast<uint64_t>(shapeMA), M_ALIGN) *
                Blaze::Gemm::CeilAlign(static_cast<uint64_t>(shapeN), C0_ALIGN) * sizeof(float));
            const int64_t accBytes1 = static_cast<int64_t>(
                Blaze::Gemm::CeilAlign(static_cast<uint64_t>(shapeN), M_ALIGN) *
                Blaze::Gemm::CeilAlign(static_cast<uint64_t>(shapeMA), C0_ALIGN) * sizeof(float));
            const int64_t splitRows0 = Blaze::Gemm::CeilAlign(Blaze::Gemm::CeilDiv(static_cast<uint64_t>(shapeMA), 2UL),
                                                              M_ALIGN);
            const int64_t splitRows1 = Blaze::Gemm::CeilAlign(Blaze::Gemm::CeilDiv(static_cast<uint64_t>(shapeN), 2UL),
                                                              M_ALIGN);
            const int64_t accBytes0Split = static_cast<int64_t>(
                splitRows0 * Blaze::Gemm::CeilAlign(static_cast<uint64_t>(shapeN), C0_ALIGN) * sizeof(float));
            const int64_t accBytes1Split = static_cast<int64_t>(
                splitRows1 * Blaze::Gemm::CeilAlign(static_cast<uint64_t>(shapeMA), C0_ALIGN) * sizeof(float));
            const int64_t accBase0 = splitM ? accBytes0Split : accBytes0;
            const int64_t accBase1 = splitM ? accBytes1Split : accBytes1;
            // With the 1:1 pairing the single lane hosts BOTH full-mode images;
            // up/low emits one image, so the staging starts right after it.
            // Each image slot is block * block fp32 elements (matching the
            // epilogue's slot stride).
            constexpr bool DUAL_IMAGE_SINGLE_LANE = (FILL_MODE == SYRK_FILL_MODE_FULL) && (MIX_CV_RATIO == 1U);
            const int64_t blockSlotBytes = static_cast<int64_t>(static_cast<uint64_t>(params.schParams.block) *
                                                                static_cast<uint64_t>(params.schParams.block) *
                                                                sizeof(float));
            int64_t staging0Base = accBase0;
            int64_t staging1Base = accBase1;
            if constexpr (DUAL_IMAGE_SINGLE_LANE) {
                staging0Base = blockSlotBytes * 2;
                staging1Base = staging0Base;
            }
            const int64_t staging0Bytes = static_cast<int64_t>(AscendC::TOTAL_UB_SIZE) - staging0Base -
                                          UB_TOP_RESERVED_BYTES;
            const int64_t staging1Bytes = static_cast<int64_t>(AscendC::TOTAL_UB_SIZE) - staging1Base -
                                          UB_TOP_RESERVED_BYTES;
            // Both UB destination tensors are constructed here with the fixpipe
            // destination layout already applied (ND for the primary image, DN
            // for the FULL mirror image).
            auto ubTensorC = MakePrimaryTensor(epilogueOp, shapeMA, shapeN);
            auto ubTensorMirror = MakeMirrorTensor(epilogueOp, ubTensorC, shapeMA, shapeN);
            if ASCEND_IS_AIC {
                for (uint32_t cycle = 0U; cycle < IMAGES_PER_LANE; ++cycle) {
                    Sync::WaitForVector<MIX_SYNC_MODE, PIPE_FIX>(AIV_SYNC_AIC_FLAG, true);
                }
                if constexpr (FILL_MODE == SYRK_FILL_MODE_LOW) {
                    // "low" writes C^T at (coordN, coordM): fetch the two row
                    // blocks swapped so the cube accumulates the transposed
                    // tile directly, then the ND fixpipe can split its rows
                    // across the AIVs (NZ2DN + dual-dst is unsupported).
                    TupleShape tileShapeT{shapeN, shapeMA, shapeK, 1};
                    TupleShape tileCoordT{coordN, coordM, 0, batchIdx};
                    blockMmad(gmA, ubTensorC, ubTensorMirror, tileShapeT, tileCoordT, isDiagonal);
                } else {
                    blockMmad(gmA, ubTensorC, ubTensorMirror, tileShape, tileCoord, isDiagonal);
                }
                for (uint32_t cycle = 0U; cycle < IMAGES_PER_LANE; ++cycle) {
                    Sync::NotifyVector<MIX_SYNC_MODE, PIPE_FIX>(AIC_SYNC_AIV_FLAG, true);
                }
            }
            if ASCEND_IS_AIV {
                // up/low emits a single image; on the 1:2 pairing both lanes
                // split its rows (splitM), on the 1:1 single lane one call
                // covers the whole tile and the epilogue masks the diagonal.
                if constexpr (FILL_MODE == SYRK_FILL_MODE_UP) {
                    const uint8_t triMask = isDiagonal ? 1 : 0;
                    epilogueOp(ubTensorC, tileShape, offsetC, splitM, params.schParams.block, params.schParams.block,
                               staging0Base, staging0Bytes, false, triMask);
                } else if constexpr (FILL_MODE == SYRK_FILL_MODE_LOW) {
                    const TupleShape tileShapeT{shapeN, shapeMA, shapeK, 1};
                    const uint8_t triMask = isDiagonal ? 2 : 0;
                    epilogueOp(ubTensorC, tileShapeT, offsetCTransposed, splitM, params.schParams.block,
                               params.schParams.block, staging1Base, staging1Bytes, false, triMask);
                } else {
                    if (AscendC::GetSubBlockIdx() == 0) {
                        epilogueOp(ubTensorC, tileShape, offsetC, false, params.schParams.block, params.schParams.block,
                                   staging0Base, staging0Bytes, false, 0);
                    }
                    if (AscendC::GetSubBlockIdx() == 1 || MIX_CV_RATIO == 1U) {
                        const TupleShape tileShapeT{shapeN, shapeMA, shapeK, 1};
                        const bool diagonalSkip = isDiagonal;
                        epilogueOp(ubTensorMirror, tileShapeT, offsetCTransposed, false, params.schParams.block,
                                   params.schParams.block, staging1Base, staging1Bytes, diagonalSkip, 0);
                    }
                }
            }
        }
    }

    __aicore__ inline void Init(const Params& params)
    {
        problemShape_ = params.problemShape;
        m_ = static_cast<uint64_t>(asc::te::get<MNK_M>(params.problemShape));
        n_ = static_cast<uint64_t>(asc::te::get<MNK_N>(params.problemShape));
        k_ = static_cast<uint64_t>(asc::te::get<MNK_K>(params.problemShape));
        aGmAddr_ = reinterpret_cast<__gm__ AType*>(params.mmadParams.aGmAddr);
    }

private:
    static constexpr uint16_t AIV_SYNC_AIC_FLAG = 4;
    static constexpr uint16_t AIC_SYNC_AIV_FLAG = 6;
    // UB top headroom kept out of the epilogue staging budget: the historical
    // transpose path reserved two 512B scratch tiles there; the current nz2dn
    // fixpipe no longer reads it, the reservation stays as safety margin
    // against UB overflow.
    static constexpr int64_t UB_TOP_RESERVED_BYTES = 1024;
    // NZ-fractal alignment of the fp32 accumulator images (see accBytes).
    static constexpr uint64_t M_ALIGN = 2UL;
    static constexpr uint64_t C0_ALIGN = 16UL;

    __gm__ AType* aGmAddr_{nullptr};
    TupleShape problemShape_{};
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
};

} // namespace Kernel
} // namespace Gemm
} // namespace Blaze
