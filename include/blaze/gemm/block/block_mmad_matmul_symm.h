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
 * \file block_mmad_matmul_symm.h
 * \brief BlockMmad specialization for the symmetric-matrix multiply (cublas
 * symm, side = 'L'): C = alpha * (A_sym @ B) + beta * C.
 *
 * One call covers the output tile (row-panel i, N-chunk nc) completely: the
 * reduction over A's M axis runs inside this baseM as the q loop (the K
 * loop). For every reduction position q the baseM fetches the ONE physical
 * triangle baseM that holds the logical A(i, q) tile:
 *
 *   - direct orientation (the stored triangle contains A(i, q) itself): the
 *     (curM, curK) GM tile is fetched nd2nz into L1 and an NZ view feeds
 *     L0A (copy_l1_to_l0a nz2nz);
 *   - transposed orientation (A(i, q) lives in the mirrored triangle): the
 *     physically stored (curK, curM) tile is fetched once and the SAME L1
 *     bytes feed L0A through a ZN view -- the fractal duality
 *     NZ(X)(r, c) == ZN(X^T)(c, r) makes the transposed operand a pure
 *     reinterpretation (copy_l1_to_l0a zn2nz), with no second GM->L1 fetch
 *     and no software transpose.
 *
 * fill_mode selects the stored triangle ("up" = upper incl. diagonal,
 * "low" = lower incl. diagonal); the mirrored triangle is never read, so a
 * garbage mirror (e.g. the raw output of a fill_mode "up" syrk) is a legal
 * input. B streams (curK, curN) tiles through the standard nd2nz -> ZN L0B
 * path of the generic matmul.
 *
 * The single fp32 L0C accumulator is fixpiped out once per call with the
 * DUAL_DST_SPLIT_M distribution: both AIV sub-blocks receive their row half
 * and cooperatively run the scale-add epilogue. In-core sync follows the
 * syrk pattern: one MTE2 domain for GM->L1, one MTE1 domain for
 * L1->L0A+L0B, one M domain for Mmad, with L0A/L0B ping-pong across q.
 *
 * Kernel-side usage contract (enforced by the host tiling):
 *   - one symmetric square A baseM: baseM == mL1 == kL1, while baseN
 *     is the independent dense output N chunk (B L1 image is baseM * baseN),
 *     so one stage's A + B L1 images ((baseM^2 + baseM * baseN) * dtype) fit
 *     an L1 half;
 *   - baseM * baseM * sizeof(float) <= L0C_SIZE / 2 (single accumulator
 *     slot);
 *   - no per-core tail splitting (a single tail baseM per axis).
 */

#pragma once

#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/tile/tile_trait.h"
#include "blaze/gemm/block/block_mmad_decl.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Block {

template <uint8_t FillMode_, uint8_t Side_, class AType_, class LayoutA_, class BType_, class LayoutB_, class CType_,
          class LayoutC_, class BiasType_, class LayoutBias_>
class BlockMmad<MatmulSymm<FillMode_, Side_>, AType_, LayoutA_, BType_, LayoutB_, CType_, LayoutC_, BiasType_,
                LayoutBias_> {
public:
    static_assert(AscendC::Std::is_same_v<AType_, BType_> && AscendC::Std::is_same_v<AType_, BiasType_>,
                  "BlockMmad<MatmulSymm>: A, B and output (BiasType) dtypes must be identical");
    static_assert(AscendC::Std::is_same_v<AType_, half> || AscendC::Std::is_same_v<AType_, bfloat16_t> ||
                      AscendC::Std::is_same_v<AType_, float>,
                  "BlockMmad<MatmulSymm>: A/B/output dtype must be half, bfloat16_t or float");
    static_assert(AscendC::Std::is_same_v<CType_, float>,
                  "BlockMmad<MatmulSymm>: accumulator dtype (CType) must be float");
    static_assert(!AscendC::Std::is_one_of_v<LayoutA_, asc::te::nz_layout_ptn, asc::te::zn_layout_ptn> &&
                      !AscendC::Std::is_one_of_v<LayoutB_, asc::te::nz_layout_ptn, asc::te::zn_layout_ptn> &&
                      !AscendC::Std::is_one_of_v<LayoutC_, asc::te::nz_layout_ptn, asc::te::zn_layout_ptn>,
                  "BlockMmad<MatmulSymm>: LayoutA/LayoutB/LayoutC must be ND-ext layouts, not nz/zn_layout_ptn");
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using LayoutA = LayoutA_;
    using LayoutB = LayoutB_;
    using LayoutC = LayoutC_;
    using DispatchPolicy = MatmulSymm<FillMode_, Side_>;
    using TupleShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using TileShape = asc::te::shape<int64_t, int64_t, int64_t>;

    struct Params {
        GM_ADDR aGmAddr{nullptr}; // symmetric A, (..., m, m), one triangle valid
        GM_ADDR bGmAddr{nullptr}; // dense B, (..., m, n)
        GM_ADDR workspaceGmAddr{nullptr};
        // Reduction length (K); equals A's symmetric square edge M.
        uint64_t oriK{0};
        // One symmetric square A edge: baseM == mL1 == kL1 and baseK the
        // (<= baseM) L0 K step; L1 holds one full q baseM.
        uint64_t baseM{0};
        uint64_t baseK{0}; // L0 K step (<= baseM); L1 holds one full q baseM
        uint32_t l1Stages{1};
        // Core-local diagonal workspace: element offset of this core's first
        // diagonal image. The producer (the core's own AIV lanes) and the
        // consumer (this AIC) are paired inside one mix core, so no global
        // barrier is needed; a plain intra-core NotifyCube suffices.
        uint64_t diagWsElemOffset{0};
        // Max diagonal images per mix core, computed on host and passed in so the
        // kernel does not recompute the workspace core-slot stride.
        uint32_t pairsPerCore{1};
    };

public:
    __aicore__ inline BlockMmad()
    {
        if ASCEND_IS_NOT_AIV {
            // Column-major cube output: the DUAL_DST_SPLIT_M fixpipe requires
            // the N-direction-first Mmad layout (same contract as the syrk /
            // fixpipe-opti blocks).
            AscendC::SetMMLayoutTransform(true);
        }
    }

    __aicore__ inline ~BlockMmad()
    {
        if ASCEND_IS_NOT_AIV {
            AscendC::SetMMLayoutTransform(false);
        }
    }

    // Called by GemmUniversal<KernelMmadSymm>::operator() in
    // blaze/gemm/kernel/kernel_matmul_symm.h.
    __aicore__ inline void Init(const Params& params)
    {
        oriK_ = params.oriK;
        mL1_ = params.baseM;
        kL1_ = params.baseM;
        baseK_ = params.baseK;
        l1Stages_ = params.l1Stages;
        diagWsElemOffset_ = params.diagWsElemOffset;
        workspaceGmAddr_ = reinterpret_cast<__gm__ AType*>(params.workspaceGmAddr);
        l0PingPong_ = 0;
        abL1LoopCnt_ = 0;

        const uint64_t aL1OneSize = mL1_ * kL1_ * sizeof(AType);
        constexpr uint64_t slotSize = AscendC::TOTAL_L1_SIZE / QUADRUPLE_BUFFER_COUNT;
        const uint64_t stride = QUADRUPLE_BUFFER_COUNT / l1Stages_;
        // |A,B------|A,B------| (B image follows A in the same stage region).
        for (uint32_t i = 0; i < l1Stages_; ++i) {
            const uint64_t base = slotSize * stride * i;
            aL1Buffer_[i] = base;
            bL1Buffer_[i] = base + aL1OneSize;
        }
    }

    // diagReadyFlag != 0 arms the one-shot Flag 8 wait consumed before the
    // first diagonal workspace read; diagPending is owned by the Symm kernel.
    template <typename TensorA, typename TensorB, typename TensorC>
    __aicore__ inline void operator()(TensorA& gmA, TensorB& gmB, TensorC& ubC, TupleShape& blockShape,
                                      TupleShape& blockCoord, uint16_t diagReadyFlag, bool& diagPending)
    {
        const uint64_t curM = asc::te::get<MNK_M>(blockShape);
        const uint64_t curN = asc::te::get<MNK_N>(blockShape);
        const uint64_t coordM = asc::te::get<MNK_M>(blockCoord);
        const int64_t batchIdx = asc::te::get<MNK_B>(blockCoord);
        const uint64_t kBlocks = CeilDiv(oriK_, kL1_);

        // Single L0C accumulator slot (fp32), fixpiped out split-M at the end.
        auto layoutL0C = asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::_16>{}(curM, curN);
        auto tensorL0C = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(0), layoutL0C);

        for (uint64_t kBlockIdx = 0; kBlockIdx < kBlocks; ++kBlockIdx) {
            const uint64_t curK = (kBlockIdx + 1 == kBlocks) ? (oriK_ - kL1_ * kBlockIdx) : kL1_;
            const uint64_t posQ = kL1_ * kBlockIdx;
            // Triangle routing: which physical baseM stores the logical
            // A(i, q) tile, and in which orientation.
            const bool direct = IsDirectOrientation(coordM, posQ);
            const uint64_t physRow = direct ? coordM : posQ;
            const uint64_t physCol = direct ? posQ : coordM;

            const uint64_t l1BufId = abL1LoopCnt_ & (l1Stages_ - 1);
            // A-scheme diagonal handling: the kernel prologue wrote the
            // sanitized symmetric diagonal image D = upper(T) U lower(T^T)
            // into the per-(batch, baseM) workspace slot. Read that slot for
            // the diagonal q so the full-baseM MMA sees a clean symmetric D
            // instead of the raw triangle (whose mirrored half is garbage).
            const bool diagonal = (coordM == posQ);
            // Consume the deferred Flag 8 once, before the first diagonal read.
            if (diagonal && diagReadyFlag != 0U && diagPending) {
                Sync::WaitForVector<MIX_SYNC_MODE, PIPE_MTE2>(diagReadyFlag, true);
                diagPending = false;
            }
            using MakeLayoutDiag = asc::te::frame_layout_format<LayoutA, AscendC::Std::Int<asc::te::c0_element<AType>>>;
            auto layoutDiag = MakeLayoutDiag{}(mL1_, kL1_);
            const uint64_t diagElemOff = diagWsElemOffset_ +
                                         (static_cast<uint64_t>(batchIdx) * kBlocks + kBlockIdx) * mL1_ * kL1_;
            auto gmDiag = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>(workspaceGmAddr_ + diagElemOff), layoutDiag);
            auto l1TensorTuple = diagonal ? CopyL1FromGM(gmDiag, gmB, curM, curN, curK, posQ, 0UL, 0UL, true,
                                                         asc::te::get<MNK_N>(blockCoord), l1BufId) :
                                            CopyL1FromGM(gmA, gmB, curM, curN, curK, posQ, physRow, physCol, direct,
                                                         asc::te::get<MNK_N>(blockCoord), l1BufId);
            auto tensorAL1 = asc::te::get<0>(l1TensorTuple);
            auto tensorBL1 = asc::te::get<1>(l1TensorTuple);

            // Inner L0 K-split (mirrors block_mmad_matmul_basic's kL0Iter): the
            // L1 image holds the whole q baseM, and the fp32 L0C accumulator is
            // fed baseK-sized K steps so MTE1<->MMA interleave at a finer grain
            // and L0A/L0B stay small enough for ping-pong.
            const uint64_t kL0Iter = CeilDiv(curK, baseK_);
            for (uint64_t kq = 0; kq < kL0Iter; ++kq) {
                const uint64_t curK0 = (kq + 1 == kL0Iter) ? (curK - baseK_ * kq) : baseK_;
                const uint64_t kOff = baseK_ * kq;
                const uint16_t l0BufferId = static_cast<uint16_t>(l0PingPong_ & 0x1);
                auto l0TensorTuple = CopyL0FromL1(tensorAL1, tensorBL1, curM, curN, curK0, curK, kOff, direct,
                                                  l0BufferId, l1BufId);
                auto tensorAL0 = asc::te::get<0>(l0TensorTuple);
                auto tensorBL0 = asc::te::get<1>(l0TensorTuple);

                const bool initCmatrix = (kBlockIdx == 0 && kq == 0);
                const bool isFinal = (kBlockIdx + 1 == kBlocks) && (kq + 1 == kL0Iter);
                {
                    Gemm::LockM(l0BufferId + L0_BUFFER_ID_BASE);
                    Compute(tensorAL0, tensorBL0, tensorL0C, curM, curN, curK0, initCmatrix, isFinal);
                    Gemm::UnLockM(l0BufferId + L0_BUFFER_ID_BASE);
                }
                l0PingPong_++;
            }
            abL1LoopCnt_++;
        }

        // Safety drain: if this call visited no diagonal block (e.g. future
        // skip paths), consume the one-shot Flag 8 inside BlockMmad.
        if (diagReadyFlag != 0U && diagPending) {
            Sync::WaitForVector<MIX_SYNC_MODE, PIPE_MTE2>(diagReadyFlag, true);
            diagPending = false;
        }
        CopyOutFromL0C2UB(ubC, tensorL0C, curN, curM);
    }

private:
    // The logical A(i, q) tile is stored directly when (i, q) lies in the
    // valid triangle; otherwise the mirrored baseM holds it transposed.
    __aicore__ inline bool IsDirectOrientation(uint64_t coordM, uint64_t posQ) const
    {
        if (coordM == posQ) {
            return true; // diagonal blocks are valid in both triangles
        }
        if constexpr (DispatchPolicy::FILL_MODE == SYRK_FILL_MODE_UP) {
            return posQ > coordM; // upper: A(i, q) stored for q >= i
        } else {
            return posQ < coordM; // lower: A(i, q) stored for q <= i
        }
    }

    // GM -> L1 for the A triangle tile and the B tile under one MTE2 lock
    // domain. The A image is always the NZ arrangement of the PHYSICAL tile
    // (fetchR, fetchC); its orientation is resolved later at the L1 -> L0A
    // copy through the NZ / ZN dual views.
    template <typename TensorA, typename TensorB>
    __aicore__ inline auto CopyL1FromGM(const TensorA& tensorA, const TensorB& tensorB, uint64_t curM, uint64_t curN,
                                        uint64_t curK, uint64_t posQ, uint64_t physRow, uint64_t physCol, bool direct,
                                        uint64_t coordN, uint16_t l1BufferId)
    {
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        Gemm::LockMte2(l1BufferId + L1_BUFFER_ID_BASE);

        const uint64_t fetchR = direct ? curM : curK;
        const uint64_t fetchC = direct ? curK : curM;
        auto layoutAL1 = asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::layout_trait_default<AType>>{}(
            fetchR, fetchC);
        auto tensorAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, AType>(aL1Buffer_[l1BufferId]), layoutAL1);
        auto gmTileA = tensorA.slice(asc::te::make_coord(physRow, physCol), asc::te::make_shape(fetchR, fetchC));
        asc::te::copy(copyGM2L1, tensorAL1, gmTileA);

        // B streams the (curK, curN) reduction tile of the current N chunk
        // (the generic matmul B path: NZ image in L1, ZN view for L0B).
        auto layoutBL1 = asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::layout_trait_default<BType>>{}(
            curK, curN);
        auto tensorBL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, BType>(bL1Buffer_[l1BufferId]), layoutBL1);
        auto gmTileB = tensorB.slice(asc::te::make_coord(posQ, coordN), asc::te::make_shape(curK, curN));
        asc::te::copy(copyGM2L1, tensorBL1, gmTileB);

        Gemm::UnLockMte2(l1BufferId + L1_BUFFER_ID_BASE);
        return AscendC::Std::make_tuple(tensorAL1, tensorBL1);
    }

    // L1 -> L0A + L0B under one MTE1 lock domain (L1 stage + L0 slot pair).
    // A direct: L0A(NZ) <- NZ view slice of the A image.
    // A transposed: L0A(NZ) <- ZN view of the same bytes -- NZ(X)(r, c) ==
    // ZN(X^T)(c, r), so the ZN view with logical shape (curM, curK) carries
    // the transposed operand without any byte movement.
    template <typename TensorAL1, typename TensorBL1>
    __aicore__ inline auto CopyL0FromL1(const TensorAL1& tensorAL1, const TensorBL1& tensorBL1, uint64_t curM,
                                        uint64_t curN, uint64_t curK, uint64_t curKFull, uint64_t kOff, bool direct,
                                        uint16_t l0BufferId, uint16_t l1BufferId)
    {
        static constexpr uint64_t HALF_L0_SIZE = AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT;
        const uint64_t l0BaseOffset = HALF_L0_SIZE * l0BufferId;
        Gemm::LockMte1(l1BufferId + L1_BUFFER_ID_BASE);
        Gemm::LockMte1(l0BufferId + L0_BUFFER_ID_BASE);

        auto copyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
        auto layoutAL0 = asc::te::make_frame_layout<asc::te::nz_layout_ptn, asc::te::layout_trait_default<AType>>(curM,
                                                                                                                  curK);
        auto tensorAL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0BaseOffset),
                                              layoutAL0);
        if (direct) {
            auto tensorBlockAL1 = tensorAL1.slice(asc::te::make_coord(0, kOff), asc::te::make_shape(curM, curK));
            asc::te::copy(copyL12L0A, tensorAL0, tensorBlockAL1);
        } else {
            // Transposed read: reinterpret the A image bytes as the ZN
            // arrangement of the logical (curM, curKFull) image, then slice the
            // K sub-range [kOff, kOff+curK). The ZN view must carry the FULL q
            // K extent (curKFull), not the L0 sub-size, otherwise the slice
            // offset addresses the wrong fractals.
            auto layoutAL1Zn = asc::te::frame_layout_format<asc::te::zn_layout_ptn,
                                                            asc::te::layout_trait_default<AType>>{}(curM, curKFull);
            auto tensorAL1Zn = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, AType>(aL1Buffer_[l1BufferId]), layoutAL1Zn);
            auto tensorBlockAL1 = tensorAL1Zn.slice(asc::te::make_coord(0, kOff), asc::te::make_shape(curM, curK));
            asc::te::copy(copyL12L0A, tensorAL0, tensorBlockAL1);
        }

        // B: L0B(ZN) <- NZ image slice (nz2zn copy of the generic path).
        auto copyL12L0B = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        auto layoutBL0 = asc::te::make_frame_layout<asc::te::zn_layout_ptn, asc::te::layout_trait_default<BType>>(curK,
                                                                                                                  curN);
        auto tensorBL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0b, BType>(l0BaseOffset),
                                              layoutBL0);
        auto tensorBlockBL1 = tensorBL1.slice(asc::te::make_coord(kOff, 0), asc::te::make_shape(curK, curN));
        asc::te::copy(copyL12L0B, tensorBL0, tensorBlockBL1);

        Gemm::UnLockMte1(l1BufferId + L1_BUFFER_ID_BASE);
        Gemm::UnLockMte1(l0BufferId + L0_BUFFER_ID_BASE);
        return AscendC::Std::make_tuple(tensorAL0, tensorBL0);
    }

    template <typename TensorA, typename TensorB, typename TensorC>
    __aicore__ inline void Compute(const TensorA& tensorAL0, const TensorB& tensorBL0, TensorC& tensorL0C,
                                   uint64_t curM, uint64_t curN, uint64_t curK, bool initCmatrix, bool isFinal)
    {
        constexpr auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, asc::te::mmad_trait_default{});
        asc::te::mmad_params mmadParams{
            static_cast<uint16_t>(curM), static_cast<uint16_t>(curN), static_cast<uint16_t>(curK),
            isFinal ? asc::te::unit_flag_mode::enable_update : asc::te::unit_flag_mode::enable_keep, initCmatrix};
        asc::te::mmad(mmadAtom.with(mmadParams), tensorL0C, tensorAL0, tensorBL0);
    }

    template <typename TensorUB, typename TensorL0C>
    __aicore__ inline void CopyOutFromL0C2UB(TensorUB& tensorC, TensorL0C& tensorL0C, uint64_t tileN, uint64_t curM)
    {
        // DUAL_DST_SPLIT_M: one fixpipe instruction distributes the accumulator
        // rows across the two AIV UBs (sub 0: rows [0, ceil(M/2)), sub 1: the
        // rest). A single instruction also consumes the MMAD unit flag on
        // sub 0, which the M pipe requires before the next baseM's Mmad; two
        // manual per-sub copies left the flag uncleared and deadlocked the
        // second tile. Odd M is padded by one row on both layouts so the
        // halves stay integral (the AIC 169 guard from the syrk).
        const uint64_t tileNAlign = Blaze::Gemm::CeilAlign(tileN, static_cast<uint64_t>(asc::te::c0_element<CType>));
        const uint64_t fixpipeM = (curM & 1UL) != 0UL ? curM + 1UL : curM;
        auto layoutUB = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(fixpipeM, tileNAlign);
        auto ubTensor = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub>(tensorC.data().get()),
                                             layoutUB);
        auto layoutL0CPadded = asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::_16>{}(fixpipeM, tileN);
        auto tensorL0CPadded = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(0),
                                                    layoutL0CPadded);
        Gemm::LockFix(L0C_BUFFER_ID_BASE);
        if constexpr (Blaze::Gemm::MIX_CV_RATIO == 1U) {
            // 1:1 CV pairing (Arch9201/9202): one AIV lane owns the full tile,
            // so a single-destination fixpipe writes all curM rows.
            auto copyFull = asc::te::make_copy(asc::te::copy_l0c_to_ub{});
            asc::te::copy(copyFull.with(asc::te::l0c_to_ub_params{asc::te::unit_flag_mode::enable_update, 0}), ubTensor,
                          tensorL0CPadded);
        } else {
            auto copySplitM = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, Blaze::Gemm::Tile::CopyL0C2UBTraitSplitM{});
            asc::te::copy(copySplitM.with(asc::te::l0c_to_ub_params{asc::te::unit_flag_mode::enable_update}), ubTensor,
                          tensorL0CPadded);
        }
        Gemm::UnLockFix(L0C_BUFFER_ID_BASE);
    }

private:
    uint64_t oriK_{1};
    uint64_t mL1_{16};
    uint64_t kL1_{16};
    uint64_t baseK_{16};
    uint32_t l1Stages_{1};
    uint64_t diagWsElemOffset_{0};
    __gm__ AType* workspaceGmAddr_{nullptr};
    uint64_t abL1LoopCnt_{0};
    uint64_t l0PingPong_{0};

    uint64_t aL1Buffer_[4] = {0};
    uint64_t bL1Buffer_[4] = {0};
};
} // namespace Block
} // namespace Gemm
} // namespace Blaze
