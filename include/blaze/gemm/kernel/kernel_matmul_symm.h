/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_matmul_symm.h
 * \brief Symmetric-matrix multiply kernel: C = alpha * (A_sym @ B) + beta * C
 * (cublas symm, side = 'L', uplo from fill_mode).
 *
 * The scheduler enumerates (row-panel i, N-chunk nc) output tiles; the AIC
 * runs BlockMmadSymm whose internal q loop reduces over A's M axis with
 * triangle-aware fetches (the mirrored triangle is never read; transposed
 * operands come from the NZ/ZN fractal duality, no software transpose). The
 * fp32 accumulator is fixpiped out with the DUAL_DST_SPLIT_M distribution
 * so both AIV sub-blocks cooperatively run the scale-add epilogue over
 * their row halves of C[i, nc].
 *
 * Host tiling contract (see block_mmad_matmul_symm.h): one symmetric square
 * A baseM (baseM == mL1 == kL1) with baseN the independent dense
 * output N chunk, baseM^2 * sizeof(float) <= L0C_SIZE / 2, one stage's A + B
 * images ((baseM^2 + baseM * baseN) * dtype) fit an L1 half, and a single tail
 * baseM per axis (no per-core tail splitting).
 */

#pragma once

#include "kernel_basic_intf.h"

#include "adv_api/transpose/confusion_transpose.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "blaze/epilogue/block/block_epilogue_fmm_with_scale_add.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_matmul_symm.h"
#include "blaze/gemm/block/block_scheduler_matmul_symm.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "blaze/gemm/kernel/kernel_universal_decl.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Kernel {

namespace SymmDetail {
// Micro-instruction prefix merge for one AIV lane's row band.
// For each diagonal-image row r, copy the first r words ([0, r), using a
// raw unsigned word with the same byte width as AType) from the
// source image into the destination image. The diagonal entry at column r is
// identical in T and T^T, so only the strict prefix [0, r) is copied; the rest
// of the destination row already holds the stored triangle.
template <typename Word>
__simd_vf__ inline void MergeDiagPrefixVf(__ubuf__ Word* dstRowBase, __ubuf__ Word* srcRowBase, uint32_t rowBandBegin,
                                          uint32_t rowBandEnd, uint32_t paddedEdge, uint32_t wordsPerVec)
{
    for (uint32_t imageRow = rowBandBegin; imageRow < rowBandEnd; ++imageRow) {
        __ubuf__ Word* dstRow = dstRowBase + static_cast<uint64_t>(imageRow) * paddedEdge;
        __ubuf__ Word* srcRow = srcRowBase + static_cast<uint64_t>(imageRow) * paddedEdge;
        for (uint32_t wordOffset = 0; wordOffset < imageRow; wordOffset += wordsPerVec) {
            uint32_t remainingWords = imageRow - wordOffset;
            AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<Word>(remainingWords);
            AscendC::Reg::RegTensor<Word> mergeValue;
            AscendC::Reg::DataCopy(mergeValue, srcRow + wordOffset);
            AscendC::Reg::DataCopy(dstRow + wordOffset, mergeValue, mask);
        }
    }
}
} // namespace SymmDetail

template <class ProblemShape_, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class GemmUniversal<ProblemShape_, BlockMmad_, BlockEpilogue_, BlockScheduler_,
                    AscendC::Std::enable_if_t<
                        AscendC::Std::is_same_v<KernelMmadSymm, typename BlockMmad_::DispatchPolicy::ScheduleType>>> {
public:
    using BlockMmad = BlockMmad_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;
    using BlockMmadParams = typename BlockMmad::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using BlockSchedulerParams = typename BlockScheduler::Params;
    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutB = typename BlockMmad::LayoutB;
    using LayoutC = typename BlockMmad::LayoutC;
    using BlockShape = typename BlockScheduler::BlockShape;
    using TupleShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using MakeLayoutA = asc::te::frame_layout_format<LayoutA, AscendC::Std::Int<asc::te::c0_element<AType>>>;
    using MakeLayoutB = asc::te::frame_layout_format<LayoutB, AscendC::Std::Int<asc::te::c0_element<BType>>>;
    using MakeLayoutC = asc::te::frame_layout_format<LayoutC, AscendC::Std::Int<asc::te::c0_element<CType>>>;

    static_assert(AscendC::Std::is_same_v<typename BlockMmad::DispatchPolicy::ScheduleType, KernelMmadSymm>,
                  "GemmUniversal<KernelMmadSymm>: BlockMmad must be specialized with ScheduleType KernelMmadSymm");
    static_assert(AscendC::Std::is_same_v<typename BlockEpilogue::DispatchPolicy, typename BlockMmad::DispatchPolicy>,
                  "GemmUniversal<KernelMmadSymm>: BlockEpilogue dispatch policy must match BlockMmad (MatmulSymm)");
    static_assert(AscendC::Std::is_same_v<typename BlockEpilogue::X3Type, typename BlockMmad::AType> &&
                      AscendC::Std::is_same_v<typename BlockEpilogue::OutputType, typename BlockMmad::AType>,
                  "GemmUniversal<KernelMmadSymm>: epilogue X3/output dtype must match BlockMmad A dtype");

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
            Sync::NotifyCube<MIX_SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);
        }
    }

    __aicore__ inline ~GemmUniversal()
    {
        if ASCEND_IS_AIC {
            Sync::WaitForVector<MIX_SYNC_MODE, PIPE_FIX>(AIV_SYNC_AIC_FLAG, true);
        }
    }

    __aicore__ inline void operator()(const Params& params)
    {
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        Init(params);
        if ASCEND_IS_AIV {
            // Both AIV sub-blocks participate: the split-M fixpipe
            // distributes the accumulator rows across them.
            curBlockIdx /= AscendC::GetTaskRation();
        }

        BlockScheduler bs(params.problemShape, params.schParams);
        if (curBlockIdx >= bs.GetCoreNums()) {
            return;
        }

        // Core-local diagonal scheme (no global barrier).
        // Work items are handed out in CONTIGUOUS chunks, so one mix core
        // (1 AIC + its 2 AIV lanes) only needs the diagonal images of the
        // (batch, mBlock) pairs covered by its own chunk. The producer (this
        // core's AIV lanes) and the consumer (its own AIC) are paired, so the
        // hand-off is a plain intra-core NotifyCube/WaitForVector and the
        // cluster-wide SyncAll is gone.
        // Rectangular tiling: baseN (the dense N chunk) is independent of the
        // symmetric square baseM. nBlocks must mirror the scheduler's
        // nBlockNums (= ceil(n / baseN)), NOT ceil(n / baseM), otherwise the
        // prologue's pair range and the AIC tile enumeration disagree with the
        // scheduler and walk off the (m, n) grid.
        const uint64_t mBlockCount = Blaze::Gemm::CeilDiv(m_, static_cast<uint64_t>(params.schParams.baseM));
        const uint64_t nBlocks = Blaze::Gemm::CeilDiv(n_, static_cast<uint64_t>(params.schParams.baseN));
        const uint64_t totalTiles = mBlockCount * nBlocks * AscendC::Std::max<uint64_t>(batch_, 1UL);
        // Authoritative AIC count from the host tiling: GetBlockNum() is not the
        // same value on AIC and AIV lanes, and the prologue range must match
        // the consumer range exactly.
        const uint64_t coreNums = static_cast<uint64_t>(bs.GetCoreNums());
        const uint64_t tpc = (totalTiles + coreNums - 1UL) / coreNums;
        const uint64_t tileStart = AscendC::Std::min(static_cast<uint64_t>(curBlockIdx) * tpc, totalTiles);
        const uint64_t tileEnd = AscendC::Std::min(tileStart + tpc, totalTiles);
        // Cores with no assigned tile in the contiguous chunk neither build the
        // diagonal prologue nor post/consume Flag 8.
        if (tileStart >= tileEnd) {
            return;
        }
        const uint64_t pairStart = tileStart / nBlocks;
        const uint64_t pairEnd = (tileEnd - 1UL) / nBlocks + 1UL;
        // Max images per core is computed on host and forwarded through the
        // mmad params; the kernel no longer recomputes it.
        const uint64_t pairsPerCore = static_cast<uint64_t>(params.mmadParams.pairsPerCore);
        const uint64_t coreSlotBase = static_cast<uint64_t>(curBlockIdx) * pairsPerCore;

        if ASCEND_IS_AIV {
            BuildDiag(params, pairStart, pairEnd, coreSlotBase);
            // All workspace writes are MTE3 UB->GM copies; NotifyCube is issued
            // on the same MTE3 pipe, so it is ordered after them.
            Sync::NotifyCube<MIX_SYNC_MODE, PIPE_MTE3>(SYNC_FLAG_ID_8);
        }
        // The one-shot Flag 8 wait is deferred to BlockMmad's first diagonal
        // workspace read; diagPending is shared with BlockMmad via operator().
        bool diagPending = true;

        // FP32 inputs run in HF32 (TF32-mantissa) cube mode; no-op for the
        // 16-bit element types (mirrors the basic matmul kernel).
        Blaze::Gemm::SetHF32(params.schParams.isHf32);

        BlockEpilogue epilogueOp;
        BlockMmad blockMmad;
        epilogueOp.Init(params.epilogueParams);
        if ASCEND_IS_AIC {
            auto mmadParams = params.mmadParams;
            // Slot 0 of this core sits at coreSlotBase; the AIC addresses the
            // same images the core's own AIV lanes just built.
            mmadParams.diagWsElemOffset = (coreSlotBase - pairStart) * static_cast<uint64_t>(params.schParams.baseM) *
                                          static_cast<uint64_t>(params.schParams.baseM);
            blockMmad.Init(mmadParams);
        }
        MatmulProcess(params, epilogueOp, blockMmad, bs, tileStart, tileEnd, diagPending);
        Blaze::Gemm::UnsetHF32(params.schParams.isHf32);
    }

private:
    __aicore__ inline void MatmulProcess(const Params& params, BlockEpilogue& epilogueOp, BlockMmad& blockMmad,
                                         BlockScheduler& bs, uint64_t tileStart, uint64_t tileEnd, bool& diagPending)
    {
        auto aLayout = MakeLayoutA{}(m_, m_); // A is the square symmetric (m, m) matrix
        auto layoutB = MakeLayoutB{}(k_, n_);
        for (int64_t blockIdx = static_cast<int64_t>(tileStart); blockIdx < static_cast<int64_t>(tileEnd); ++blockIdx) {
            auto blockShape = bs.template GetBlockShape<false, BType>(blockIdx);
            auto blockCoord = bs.GetBlockCoord(blockIdx);
            const int64_t coordM = asc::te::get<MNK_M>(blockCoord);
            const int64_t coordN = asc::te::get<MNK_N>(blockCoord);
            const int64_t batchIdx = asc::te::get<MNK_B>(blockCoord);
            const int64_t shapeM = asc::te::get<MNK_M>(blockShape);
            int64_t shapeN = asc::te::get<MNK_N>(blockShape);
            shapeN = AscendC::Std::min(shapeN, static_cast<int64_t>(n_) - coordN);
            TupleShape tileShape{shapeM, shapeN, 1, 1};

            // A is the symmetric (m, m) matrix; B is the dense (m, n)
            // matrix; the reduction axis is A's shared M axis (k == m).
            const uint64_t batchOffsetA = static_cast<uint64_t>(batchIdx) * m_ * m_;
            const uint64_t batchOffsetB = static_cast<uint64_t>(batchIdx) * k_ * n_;
            auto gmATensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(aGmAddr_ + batchOffsetA),
                                                  aLayout);
            auto gmB = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(bGmAddr_ + batchOffsetB),
                                            layoutB);
            TupleShape tileCoord{coordM, coordN, 0, batchIdx};

            const int64_t offsetC = (batchIdx * static_cast<int64_t>(m_) + coordM) * static_cast<int64_t>(n_) + coordN;
            auto layoutUbC = MakeLayoutC{}(shapeM, shapeN);
            auto ubTensorC = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(0), layoutUbC);
            if ASCEND_IS_AIC {
                Sync::WaitForVector<MIX_SYNC_MODE, PIPE_FIX>(AIV_SYNC_AIC_FLAG, true);
                blockMmad(gmATensor, gmB, ubTensorC, tileShape, tileCoord, static_cast<uint16_t>(SYNC_FLAG_ID_8),
                          diagPending);
                Sync::NotifyVector<MIX_SYNC_MODE, PIPE_FIX>(AIC_SYNC_AIV_FLAG, true);
            }
            if ASCEND_IS_AIV {
                // Arch3510 (1:2) splits the C[i, nc] rows across the two AIV
                // lanes; Arch9201/9202 (1:1) has a single lane that consumes
                // the full tile, so the epilogue runs unsplit there.
                constexpr bool splitM = (Blaze::Gemm::MIX_CV_RATIO > 1U);
                // baseN (the dense N chunk) is independent of baseM; the
                // epilogue tiles the curN-wide accumulator into baseN chunks,
                // so it must receive the real baseN, not baseM.
                const int64_t epiBaseN = static_cast<int64_t>(params.schParams.baseN);
                epilogueOp(ubTensorC, tileShape, offsetC, splitM, static_cast<int64_t>(params.schParams.baseM),
                           epiBaseN);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Diagonal prologue terminology (one diagonal pair, one AIV lane):
    //   blockEdge             square diagonal block edge in elements (host baseM == mL1 == kL1)
    //   blockOffset           diagonal block row/col origin inside A: (pairIdx % mBlockCount) * blockEdge
    //   pairIdx               diagonal pair index = batch * mBlockCount + mBlock
    //   validEdge             effective tail edge: min(blockEdge, m - blockOffset)
    //   paddedEdge            validEdge rounded up to BLOCK_CUBE (UB image / transpose edge)
    //   vectorWidth           paddedEdge as uint32 (row stride = vector/transpose width)
    //   rowBandBegin/End/Count rows owned by this AIV lane inside the padded image
    //   slotElems             elements per workspace slot / UB image capacity (blockEdge^2)
    //   imageBytes            bytes per UB image slot (slotElems * sizeof(AType))
    //   guardBytes            GetVecLen() bytes appended after each image; a full
    //                         vector source load may read past the image end
    //   transposedImageOffset UB byte offset of the transposed image T^T
    //   transposeTmpOffset    UB byte offset of the transpose scratch area
    //   workspaceElemOffset   element offset of this pair's workspace slot in GM
    //   transposeTiling       ConfusionTransposeTiling for the paddedEdge square
    //
    // UB layout (byte offsets):
    //   0                       T image        (paddedEdge x paddedEdge, row stride vectorWidth)
    //   imageBytes              guard (guardBytes)
    //   transposedImageOffset   T^T / low target image (same shape)
    //   + imageBytes            guard (guardBytes)
    //   transposeTmpOffset      transpose scratch (32 B)
    //
    // All scalar plan fields are computed before any DMA/vector instruction so
    // BuildDiag only dispatches instructions.
    // -------------------------------------------------------------------------
    struct DiagPairPlan {
        uint64_t blockOffset{0};
        uint64_t validEdge{0};
        uint64_t paddedEdge{0};
        uint64_t workspaceElemOffset{0};
        uint64_t rowBandBegin{0};
        uint64_t rowBandEnd{0};
        uint64_t rowBandCount{0};
        uint64_t imageBytes{0};
        uint64_t transposedImageOffset{0};
        uint64_t transposeTmpOffset{0};
        uint32_t vectorWidth{0};
        ConfusionTransposeTiling transposeTiling{};
    };

    __aicore__ inline DiagPairPlan ComputeDiagPairPlan(uint64_t pairIdx, uint64_t pairStart, uint64_t mBlockCount,
                                                       uint64_t blockEdge, uint64_t slotElems, uint64_t coreSlotBase,
                                                       uint64_t aivLaneIdx) const
    {
        constexpr uint32_t elemsPerBlock = static_cast<uint32_t>(BLOCK_BYTE_SIZE / sizeof(AType));
        DiagPairPlan plan;
        plan.blockOffset = (pairIdx % mBlockCount) * blockEdge;
        plan.validEdge = (m_ - plan.blockOffset < blockEdge) ? (m_ - plan.blockOffset) : blockEdge;
        // Pad the effective edge up to a multiple of BLOCK_CUBE inside UB; the
        // GM transfers and workspace keep the validEdge / blockEdge geometry.
        plan.paddedEdge = Blaze::Gemm::CeilAlign(plan.validEdge, static_cast<uint64_t>(BLOCK_CUBE));
        plan.workspaceElemOffset = (coreSlotBase + (pairIdx - pairStart)) * slotElems;
        // Split the effective validEdge rows across the AIV lanes (ceil keeps AIV0
        // at most one row heavier on odd validEdge); both lanes stage the full validEdge x validEdge.
        const uint64_t rowsPerAiv = (plan.validEdge + Blaze::Gemm::MIX_CV_RATIO - 1UL) / Blaze::Gemm::MIX_CV_RATIO;
        plan.rowBandBegin = AscendC::Std::min(aivLaneIdx * rowsPerAiv, plan.validEdge);
        plan.rowBandEnd = AscendC::Std::min(plan.rowBandBegin + rowsPerAiv, plan.validEdge);
        plan.rowBandCount = plan.rowBandEnd - plan.rowBandBegin;
        plan.vectorWidth = static_cast<uint32_t>(plan.paddedEdge);
        plan.imageBytes = slotElems * sizeof(AType);
        // Each image is followed by one vector-register length guard because the
        // micro-instruction source load may read a full vector past the row/image end.
        const uint64_t guardBytes = static_cast<uint64_t>(AscendC::GetVecLen());
        plan.transposedImageOffset = plan.imageBytes + guardBytes;
        plan.transposeTmpOffset = plan.transposedImageOffset + plan.imageBytes + guardBytes;
        // vtranspose (TransDataTo5HD) instruction parameters: T^T image (V pipe).
        // The transpose operates on the full paddedEdge x paddedEdge image.
        plan.transposeTiling.param0 = elemsPerBlock;
        plan.transposeTiling.param1 = plan.vectorWidth;
        plan.transposeTiling.param2 = plan.vectorWidth;
        plan.transposeTiling.param3 = plan.vectorWidth / static_cast<uint32_t>(BLOCK_CUBE);
        plan.transposeTiling.param4 = plan.vectorWidth;
        plan.transposeTiling.param5 = plan.vectorWidth / elemsPerBlock;
        return plan;
    }

    // Core-local AIV prologue: build symmetric diagonal images D for the diagonal
    // pairs [pairStart, pairEnd) that this core's AIC will consume, into the
    // core's own workspace slot range starting at coreSlotBase. The producer (this
    // core's AIV lanes) and consumer (its AIC) are paired, so the hand-off is an
    // intra-core NotifyCube/WaitForVector rather than a cluster-wide SyncAll.
    // cublas uplo semantics: for fillMode up, D = T (valid upper) with its lower
    // prefix [0, row) replaced by T^T (mirror); for fillMode low, D = T^T with its
    // lower prefix [0, row) replaced by T. Raw element bits are copied unchanged.
    __aicore__ inline void BuildDiag(const Params& params, uint64_t pairStart, uint64_t pairEnd, uint64_t coreSlotBase)
    {
        const uint64_t blockEdge = static_cast<uint64_t>(params.schParams.baseM);
        const uint64_t mBlockCount = Blaze::Gemm::CeilDiv(m_, blockEdge);
        __gm__ AType* workspacePtr = reinterpret_cast<__gm__ AType*>(params.mmadParams.workspaceGmAddr);
        const uint64_t slotElems = blockEdge * blockEdge;
        // cublas uplo from the dispatch-policy template parameter:
        // up mirrors the lower triangle from the upper; low mirrors the upper from the lower.
        constexpr bool fillLower = (BlockMmad::DispatchPolicy::FILL_MODE == SYRK_FILL_MODE_LOW);
        // Each AIV lane owns a disjoint row band of the image, so both lanes can
        // write the same core slot without touching each other's rows.
        const uint64_t aivLaneIdx = (Blaze::Gemm::MIX_CV_RATIO > 1U) ?
                                        static_cast<uint64_t>(AscendC::GetSubBlockIdx()) :
                                        0UL;
        for (uint64_t pairIdx = pairStart; pairIdx < pairEnd; ++pairIdx) {
            DiagPairPlan plan = ComputeDiagPairPlan(pairIdx, pairStart, mBlockCount, blockEdge, slotElems, coreSlotBase,
                                                    aivLaneIdx);
            if (plan.rowBandBegin >= plan.rowBandEnd) {
                continue; // this lane has no row in this pair; keep the outer notify
            }
            // Every non-empty diagonal block (aligned or tail) uses the vector
            // path: the validEdge x validEdge rectangle is staged at the top-left
            // of a paddedEdge x paddedEdge UB image (padding zeroed), transposed as a
            // full paddedEdge x paddedEdge square, the prefix-merged target image is
            // selected per fillMode, and only the validEdge columns are written back.
            const uint64_t validEdge = plan.validEdge;
            const uint64_t paddedEdge = plan.paddedEdge;
            auto ubImageLayout = MakeLayoutA{}(paddedEdge, paddedEdge);
            auto aLayout = MakeLayoutA{}(m_, m_);
            auto workspaceLayout = MakeLayoutA{}(blockEdge, blockEdge);
            auto gmATensor = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>(aGmAddr_ + (pairIdx / mBlockCount) * m_ * m_), aLayout);
            auto gmWorkspaceSlot = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>(workspacePtr + plan.workspaceElemOffset), workspaceLayout);
            AscendC::LocalTensor<AType> ubStoredImage(AscendC::TPosition::VECCALC, 0, static_cast<uint32_t>(slotElems));
            AscendC::LocalTensor<AType> ubTransposedImage(AscendC::TPosition::VECCALC,
                                                          static_cast<uint32_t>(plan.transposedImageOffset),
                                                          static_cast<uint32_t>(slotElems));
            AscendC::LocalTensor<uint8_t> ubTransposeTmp(AscendC::TPosition::VECCALC,
                                                         static_cast<uint32_t>(plan.transposeTmpOffset), 32);
            auto ubImageTensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, AType>(0UL),
                                                      ubImageLayout);
            auto copyGmToUb = asc::te::make_copy(asc::te::copy_gm_to_ub{});
            auto copyUbToGm = asc::te::make_copy(asc::te::copy_ub_to_gm{});
            // Stage only the validEdge x validEdge rectangle; the paddedEdge padding
            // is zeroed first (V -> MTE2 event orders the zero before the DMA).
            auto gmSourceSlice = gmATensor.slice(asc::te::make_coord(plan.blockOffset, plan.blockOffset),
                                                 asc::te::make_shape(validEdge, validEdge));
            auto ubValidSlice = ubImageTensor.slice(asc::te::make_coord(0UL, 0UL),
                                                    asc::te::make_shape(validEdge, validEdge));
            if (paddedEdge != validEdge) {
                AscendC::Duplicate(ubStoredImage, static_cast<AType>(0), static_cast<int32_t>(paddedEdge * paddedEdge));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            }
            asc::te::copy(copyGmToUb, ubValidSlice, gmSourceSlice);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Transpose(ubTransposedImage, ubStoredImage, ubTransposeTmp,
                               AscendC::TransposeType::TRANSPOSE_ND2ND_ONLY, plan.transposeTiling);
            AscendC::PipeBarrier<PIPE_V>();
            // Register micro-instruction prefix merge (same-width unsigned bits,
            // no numeric conversion): fill the mirrored prefix from the transpose
            // and write back from the selected target image.
            using MergeWord = typename AscendC::Std::conditional<sizeof(AType) == 2, uint16_t, uint32_t>::type;
            const uint32_t wordsPerVec = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(MergeWord));
            __ubuf__ MergeWord* storedWords = reinterpret_cast<__ubuf__ MergeWord*>(ubStoredImage.GetPhyAddr());
            __ubuf__ MergeWord* transposedWords = reinterpret_cast<__ubuf__ MergeWord*>(ubTransposedImage.GetPhyAddr());
            __ubuf__ MergeWord* mergeDstWords = fillLower ? transposedWords : storedWords;
            __ubuf__ MergeWord* mergeSrcWords = fillLower ? storedWords : transposedWords;
            asc_vf_call<SymmDetail::MergeDiagPrefixVf<MergeWord>>(
                mergeDstWords, mergeSrcWords, static_cast<uint32_t>(plan.rowBandBegin),
                static_cast<uint32_t>(plan.rowBandEnd), plan.vectorWidth, wordsPerVec);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            // Write back only this lane's valid row band and validEdge columns;
            // UB uses the paddedEdge row stride, workspace uses the blockEdge row stride.
            const uint64_t outputImageOffset = fillLower ? plan.transposedImageOffset : 0UL;
            auto ubOutputStorage = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub, AType>(outputImageOffset),
                MakeLayoutA{}(paddedEdge, paddedEdge));
            const auto outputStart = asc::te::make_coord(plan.rowBandBegin, 0UL);
            const auto outputShape = asc::te::make_shape(plan.rowBandCount, validEdge);
            auto ubOutputSlice = ubOutputStorage.slice(outputStart, outputShape);
            auto gmOutputSlice = gmWorkspaceSlot.slice(outputStart, outputShape);
            asc::te::copy(copyUbToGm, gmOutputSlice, ubOutputSlice);
            // The next pair's V-pipe zero/transpose may touch the writeback
            // source image (T for fill up), so order MTE3 -> V as well as MTE3 -> MTE2.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void Init(const Params& params)
    {
        m_ = static_cast<uint64_t>(asc::te::get<MNK_M>(params.problemShape));
        n_ = static_cast<uint64_t>(asc::te::get<MNK_N>(params.problemShape));
        k_ = static_cast<uint64_t>(asc::te::get<MNK_K>(params.problemShape));
        batch_ = static_cast<uint64_t>(asc::te::get<MNK_B>(params.problemShape));
        aGmAddr_ = reinterpret_cast<__gm__ AType*>(params.mmadParams.aGmAddr);
        bGmAddr_ = reinterpret_cast<__gm__ BType*>(params.mmadParams.bGmAddr);
    }

private:
    static constexpr uint16_t AIV_SYNC_AIC_FLAG = 4;
    static constexpr uint16_t SYNC_FLAG_ID_8 = 8;
    static constexpr uint16_t AIC_SYNC_AIV_FLAG = 6;

    __gm__ AType* aGmAddr_{nullptr};
    __gm__ BType* bGmAddr_{nullptr};
    uint64_t batch_{1};
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
};

} // namespace Kernel
} // namespace Gemm
} // namespace Blaze
