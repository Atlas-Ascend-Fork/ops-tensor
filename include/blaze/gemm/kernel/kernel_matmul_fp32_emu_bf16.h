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
 * \file kernel_matmul_fp32_emu_bf16.h
 * \brief Kernel orchestration for the FP32-emulated BF16x9 matmul with an AIV
 *        split prologue. Assembles the AIV split prologue
 *        (BlockPrologueMatmulFp32EmuBf16), the AIC gemm block
 *        (BlockMmad<MatmulFp32EmuBf16Policy>) and the caller-supplied AIV merge
 *        epilogue (BlockEpilogue_ = BlockEpilogueFp32EmuBf16<MatmulFp32EmuBf16Policy>)
 *        around a GM workspace data path with SyncAll full-core phase barriers (hardware
 *        sync, no fine-grained cross-core flags):
 *
 *          AIV (64 lanes): [split -> barrier #1] -> barrier #2 -> merge
 *          AIC (32 cores): [barrier #1 -> gemm] -> barrier #2 -> exit
 *
 *        barrier #1 pairs the AIV split completion with the AIC gemm start;
 *        barrier #2 pairs the AIC full completion with the AIV merge start
 *        (serial three-phase schedule).
 *
 *        The kernel Params groups the component inputs as schedulerParams /
 *        prologueParams / blockMmadParams / epilogueParams, every fixed
 *        quantity host-precomputed; BlockSchedulerMatmulFp32EmuBf16 only decodes the
 *        work units (GetBlockShape / GetBlockCoord per round), each rank walking
 *        the units of a phase with a stride of the active rank count (AIC: block
 *        count, AIV: 2*block count of the MIX_AIC_1_2 launch). M/N/K may be any
 *        positive sizes (the prologue zero-pads the tile tails); the tile must
 *        satisfy the on-chip budgets (see block_mmad_matmul_fp32_emu_bf16x9.h).
 *
 *        Prologue: one operator() call handles one tile unit and reads one
 *        FP32 A(baseM x kL1) or B(kL1 x baseN) tile from GM, splits it
 *        into three BF16 components and stores them into the GM workspace
 *        (layout contract in block_scheduler_matmul_fp32_emu_bf16.h). Lossless
 *        normalized split:
 *            a0 = bf16(x); r0 = x - fp32(a0);
 *            s1 = r0 * 2^8; a1 = bf16(s1); r1 = s1 - fp32(a1); a2 = bf16(r1)
 *        so a1/a2 carry the residuals in the 2^8 domain (full BF16 mantissa
 *        even when the residual is near the BF16 subnormal boundary); the
 *        nine products then fold into 3 scale-consistent buckets and the
 *        merge undoes the single power-of-two scale exactly.
 *        Both GM operands must be FP32 (the split chain reads FP32 only): the
 *        class asserts the block A/B element types, mixed FP32/BF16 inputs
 *        are not supported.
 *        The kernel layer distributes the units over the AIV lanes and the
 *        phase boundary is a SyncAll barrier, so this component carries no
 *        cross-core synchronization - only the intra-AIV hard events ordering
 *        the V/MTE2/MTE3 pipes. The tile is zero-padded in UB first (tail
 *        rows/cols), the valid rows are copied GM->UB in one 2D copy, the
 *        cast chain runs flat over the whole tile (zeros survive the split
 *        chain), and the full padded tile lands in the workspace.
 */
#pragma once

#include "kernel_basic_intf.h"

#include "blaze/epilogue/block/block_epilogue_fp32_emu_bf16.h"
#include "blaze/gemm/block/block_mmad_matmul_fp32_emu_bf16x9.h"
#include "blaze/gemm/block/block_scheduler_matmul_fp32_emu_bf16.h"
#include "blaze/gemm/kernel/kernel_universal_decl.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "tensor_api/tensor.h"
#include "c_api/utils/sys_var.h"

namespace Blaze {
namespace Gemm {
namespace Kernel {

// Work-unit tuples the scheduler decodes for the three phases (the consuming
// module declares the same tuple for its operator()):
//   SPLIT (AIV): one A or B tile moved from the user's GM matrix into the
//   workspace, read in the source storage order.
//     shape: (isA, rows valid storage rows, cols valid elements per row,
//             fullRows padded tile rows, dstW padded tile row width, elems = fullRows*dstW)
//     coord: (srcOff fp32 element offset of the tile origin, gmStride source row width,
//             wsBase bf16 offset of component 0, compStride bf16 elements between components)
//   GEMM (AIC): one (output tile, K group) unit, round = kL1 segment index in
//   the group.
//     shape: (kSegCount kL1 segments of the group, chunkSegs kL1 segments per L0C chunk)
//     coord: (aWkOff A component-0 source offset bf16, bWkOff B component-0 source offset bf16,
//             accWkOff fp32 destination of the round's chunk relative to the bucket base,
//             biasGmOff bias GM offset of the tile's column block,
//             biasLen bias columns to load, 0 = this round does not seed the bias)
//   MERGE (AIV): one (output tile, row strip) unit.
//     shape: (rows valid rows of the strip, cols valid columns of the tile)
//     coord: (cGmOff fp32 element offset of the strip origin, cStride output row width,
//             accWkOff fp32 accumulator offset of the strip relative to the bucket base)
using EmuSplitShape = AscendC::Std::tuple<bool, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t>;
using EmuSplitCoord = AscendC::Std::tuple<uint64_t, uint32_t, uint64_t, uint64_t>;
using EmuGemmShape = AscendC::Std::tuple<uint32_t, uint32_t>;
using EmuGemmCoord = AscendC::Std::tuple<uint64_t, uint64_t, uint64_t, uint32_t, uint32_t>;
using EmuMergeShape = AscendC::Std::tuple<uint32_t, uint32_t>;
using EmuMergeCoord = AscendC::Std::tuple<uint64_t, uint32_t, uint64_t>;

template <class BlockMmad_, class BlockScheduler_>
class BlockPrologueMatmulFp32EmuBf16 {
public:
    using BlockMmad = BlockMmad_;
    using BlockScheduler = BlockScheduler_;
    using AType = float;
    using BType = float;
    using SplitType = bfloat16_t;

    static_assert(AscendC::Std::is_same_v<typename BlockMmad::AType, float> &&
                      AscendC::Std::is_same_v<typename BlockMmad::BType, float>,
                  "BlockPrologueMatmulFp32EmuBf16 requires FP32 A and B inputs");
    static_assert(AscendC::Std::is_same_v<typename BlockMmad::DispatchPolicy, Blaze::Gemm::MatmulFp32EmuBf16Policy>,
                  "BlockPrologueMatmulFp32EmuBf16 requires MatmulFp32EmuBf16Policy");

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR wksGmAddr{nullptr};
    };

    // The MTE3_V/EVENT_ID3 flag is armed once here and consumed once by the
    // destructor. Every unit consumes one flag before its zero pad or first
    // cast (the previous unit's last store must have read its bf16 output)
    // and leaves one for the next unit, so exactly one flag is left when the
    // split phase ends, whatever the unit count.
    __aicore__ inline BlockPrologueMatmulFp32EmuBf16()
    {
        if ASCEND_IS_AIV {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }
    }

    // Balances the flag armed by the constructor; no other code waits on it.
    __aicore__ inline ~BlockPrologueMatmulFp32EmuBf16()
    {
        if ASCEND_IS_AIV {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }
    }

    __aicore__ inline void Init(const Params& params)
    {
        aGmAddr_ = reinterpret_cast<__gm__ float*>(params.aGmAddr);
        bGmAddr_ = reinterpret_cast<__gm__ float*>(params.bGmAddr);
        wksGmAddr_ = reinterpret_cast<__gm__ SplitType*>(params.wksGmAddr);
    }

    // Splits one tile into three BF16 workspace components. UB layout:
    //   [ inF elems*4B fp32 | outB elems*2B bf16 ].
    __aicore__ inline void operator()(const EmuSplitShape& shape, const EmuSplitCoord& coord)
    {
        if ASCEND_IS_NOT_AIV {
            return;
        }
        // Padded tile rows
        const uint32_t fullRows = AscendC::Std::get<3>(shape);
        // Padded tile row width
        const uint32_t dstW = AscendC::Std::get<4>(shape);
        // Elements of the padded tile (rows * width)
        const uint64_t elems = AscendC::Std::get<5>(shape);
        __gm__ float* srcBase = AscendC::Std::get<0>(shape) ? aGmAddr_ : bGmAddr_;
        auto ubF = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(0),
                                        Blaze::Gemm::MakeNDExtLayout<float>(fullRows, dstW, dstW));
        // outB starts right after the fp32 tile (elems fp32 = elems*4 bytes).
        auto ubOut = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub, SplitType>(elems * sizeof(float)),
            Blaze::Gemm::MakeNDExtLayout<SplitType>(fullRows, dstW, dstW));

        // Pad zeros first (V), then the MTE2 row loads fill the valid area.
        // A tile larger than the previous one zero-fills over the previous
        // tile's bf16 output: the previous unit's last store must have read it
        // before the zero pad starts.
        bool storeWaited = false;
        if (elems > lastElems_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
            storeWaited = true;
        }
#ifdef __NPU_ARCH__
        asc_vf_call<ZeroVf>(reinterpret_cast<__ubuf__ float*>(ubF.data().get()),
                            static_cast<uint32_t>(elems / FP32_LANES));
#endif
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        CopyGmToUb(srcBase, shape, coord, ubF);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        if (!storeWaited) {
            // outB is overwritten by the first cast below: the previous unit's
            // last store must have read it (the zero pad and the MTE2 load
            // above overlap that store).
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        }

        // Split chain: outB = rint(inF); store comp0; inF -= fp32(outB);
        // inF *= 2^8 (residual normalization); rint -> comp1; inF -= fp32(outB);
        // rint -> comp2. comp1/comp2 live in the 2^8 domain; the mmad buckets
        // and the merge undo that single power-of-two scale exactly.
        __ubuf__ float* inF = reinterpret_cast<__ubuf__ float*>(ubF.data().get());
        __ubuf__ SplitType* outB = reinterpret_cast<__ubuf__ SplitType*>(ubOut.data().get());
        for (uint32_t comp = 0U; comp < MATMUL_FP32_EMU_BF16_COMPONENT_COUNT; ++comp) {
#ifdef __NPU_ARCH__
            // One repeat of the cast/residual steps = the 2*FP32_LANES elements of a DINTLV_B32 pair load.
            const uint32_t castRepeats = static_cast<uint32_t>(elems / (2U * FP32_LANES));
            asc_vf_call<CastToBf16Vf>(outB, inF, castRepeats);
#endif
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            CopyUbToWks(shape, coord, ubOut, comp);
            if (comp + 1U < MATMUL_FP32_EMU_BF16_COMPONENT_COUNT) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
#ifdef __NPU_ARCH__
                asc_vf_call<SubtractVf>(inF, outB, castRepeats);
                // Only the first residual is normalized: a1 and a2 then both
                // live in the 2^8 domain.
                if (comp == 0U) {
                    asc_vf_call<ScaleVf>(inF, static_cast<uint32_t>(elems / FP32_LANES),
                                         Blaze::Gemm::MATMUL_FP32_EMU_BF16_SPLIT_SCALE);
                }
#endif
            }
        }
        // The last store's flag is consumed by the next unit's zero pad or
        // first cast, or by the destructor after the last unit.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        lastElems_ = elems;
    }

private:
#ifdef __NPU_ARCH__
    // Pack half-register casts: EVEN fills the low (even-lane) half from the
    // first FP32 register, ODD fills the high (odd-lane) half from the second
    // one; the halves merge with Or. The traits live in a private nested
    // struct: binding static members of the class template itself as template
    // arguments crashes the GCC host pass (UT simulator build).
    struct EmuCastTraits {
        static constexpr AscendC::Reg::CastTrait FP32_TO_BF16_EVEN = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::Reg::CastTrait FP32_TO_BF16_ODD = {
            AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::Reg::CastTrait BF16_TO_FP32_EVEN = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN};
        static constexpr AscendC::Reg::CastTrait BF16_TO_FP32_ODD = {
            AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN};
    };

    // fp32 lanes of one vector register (asc_get_vf_len bytes per register).
    static constexpr uint32_t FP32_LANES = static_cast<uint32_t>(asc_get_vf_len()) / sizeof(float);
#endif

    // Whole-tile strided GM -> UB load of the valid area (both sides NDExt);
    // one 2D copy per tile. set_copy_pad_val(0) makes the hardware pad the
    // 32B alignment gap with zeros, so M/N/K no longer need to be multiples
    // of 8 - the partial block carries zero into the pre-zeroed UB tile.
    template <typename UbF>
    __aicore__ inline void CopyGmToUb(__gm__ float* srcBase, const EmuSplitShape& shape, const EmuSplitCoord& coord,
                                      UbF& ubF)
    {
        const int64_t rows = static_cast<int64_t>(AscendC::Std::get<1>(shape));
        const int64_t cols = static_cast<int64_t>(AscendC::Std::get<2>(shape));
        const uint32_t gmStride = AscendC::Std::get<1>(coord);
        auto gmView = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(srcBase + AscendC::Std::get<0>(coord)),
            Blaze::Gemm::MakeNDExtLayout<float>(rows, gmStride, gmStride));
        // Pad value 0; no extra left/right padding elements, constant pad on.
        asc::te::set_copy_pad_val<float>(0.0F);
        constexpr asc::te::gm_to_ub_params padParams{0, 0, true};
        auto copyGM2UB = asc::te::make_copy(asc::te::copy_gm_to_ub{}).with(padParams);
        auto gmSlice = gmView.slice(asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(0)),
                                    asc::te::make_shape(rows, cols));
        auto ubSlice = ubF.slice(asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(0)),
                                 asc::te::make_shape(rows, cols));
        asc::te::copy(copyGM2UB, ubSlice, gmSlice);
    }

    // Whole-tile UB -> workspace store (both contiguous TE_AB elements, pad
    // rows included so the workspace tile is always fully defined).
    template <typename UbOut>
    __aicore__ inline void CopyUbToWks(const EmuSplitShape& shape, const EmuSplitCoord& coord, UbOut& ubOut,
                                       uint32_t comp)
    {
        const uint32_t fullRows = AscendC::Std::get<3>(shape);
        const uint64_t dstOff = AscendC::Std::get<2>(coord) + static_cast<uint64_t>(comp) * AscendC::Std::get<3>(coord);
        auto gmDst = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(wksGmAddr_ + dstOff),
                                          Blaze::Gemm::MakeNDExtLayout<SplitType>(fullRows, AscendC::Std::get<4>(shape),
                                                                                  AscendC::Std::get<4>(shape)));
        asc::te::copy(gmDst, ubOut);
    }

#ifdef __NPU_ARCH__
    // Flat fp32 -> bf16 cast over 2*FP32_LANES sequential elements: the
    // DINTLV_B32 de-interleave load splits them into even/odd fp32 registers,
    // the half-register casts fill the even/odd 16-bit slots and the Or merge
    // rebuilds the sequential bf16 order (the AscendC::Reg LogXImpl convention).
    static __simd_vf__ inline void CastToBf16Vf(__ubuf__ SplitType* dst, __ubuf__ float* src, uint32_t repeats)
    {
        auto storeMask = AscendC::Reg::CreateMask<SplitType, AscendC::Reg::MaskPattern::ALL>();
        for (uint32_t i = 0; i < repeats; ++i) {
            AscendC::Reg::RegTensor<float> x0, x1;
            AscendC::Reg::RegTensor<SplitType> even, odd, merged;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_DINTLV_B32>(x0, x1, src);
            AscendC::Reg::Cast<SplitType, float, EmuCastTraits::FP32_TO_BF16_EVEN>(even, x0, storeMask);
            AscendC::Reg::Cast<SplitType, float, EmuCastTraits::FP32_TO_BF16_ODD>(odd, x1, storeMask);
            AscendC::Reg::Or<uint16_t, AscendC::Reg::MaskMergeMode::ZEROING>(
                (AscendC::Reg::RegTensor<uint16_t>&)merged, (AscendC::Reg::RegTensor<uint16_t>&)even,
                (AscendC::Reg::RegTensor<uint16_t>&)odd, storeMask);
            AscendC::Reg::DataCopy<SplitType, AscendC::Reg::StoreDist::DIST_NORM_B16>(dst, merged, storeMask);
            // The DINTLV_B32 load consumes 2*FP32_LANES fp32; the merged register
            // holds exactly 2*FP32_LANES bf16 elements (vf_len bytes of both).
            src += 2U * FP32_LANES;
            dst += 2U * FP32_LANES;
        }
    }

    // Flat residual step: src -= fp32(srcB) over 2*FP32_LANES sequential
    // elements. The bf16 register widens into even/odd fp32 halves; the source
    // de-interleave load matches that split and the INTLV_B32 store re-interleaves.
    static __simd_vf__ inline void SubtractVf(__ubuf__ float* src, __ubuf__ SplitType* srcB, uint32_t repeats)
    {
        // The widening casts select b16 source elements: the mask must be typed
        // by the source (2-bit groups per b16 element), not by fp32.
        auto widenMask = AscendC::Reg::CreateMask<SplitType, AscendC::Reg::MaskPattern::ALL>();
        auto mask = AscendC::Reg::CreateMask<float>();
        for (uint32_t i = 0; i < repeats; ++i) {
            AscendC::Reg::RegTensor<float> f0, f1, x0, x1;
            AscendC::Reg::RegTensor<SplitType> b;
            AscendC::Reg::DataCopy<SplitType>(b, srcB);
            AscendC::Reg::Cast<float, SplitType, EmuCastTraits::BF16_TO_FP32_EVEN>(f0, b, widenMask);
            AscendC::Reg::Cast<float, SplitType, EmuCastTraits::BF16_TO_FP32_ODD>(f1, b, widenMask);
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_DINTLV_B32>(x0, x1, src);
            AscendC::Reg::Sub(x0, x0, f0, mask);
            AscendC::Reg::Sub(x1, x1, f1, mask);
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_INTLV_B32>(src, x0, x1, mask);
            // 2*FP32_LANES fp32 and their 2*FP32_LANES bf16 sources per repeat.
            src += 2U * FP32_LANES;
            srcB += 2U * FP32_LANES;
        }
    }

    // Flat fp32 *= scale over one VL-wide chunk per repeat (the residual
    // normalization is an exact power of two, so no rounding is introduced).
    static __simd_vf__ inline void ScaleVf(__ubuf__ float* dst, uint32_t repeats, float scale)
    {
        auto fullMask = AscendC::Reg::CreateMask<float>();
        for (uint32_t i = 0; i < repeats; ++i) {
            AscendC::Reg::RegTensor<float> v;
            AscendC::Reg::DataCopy<float>(v, dst + i * FP32_LANES);
            AscendC::Reg::Muls(v, v, scale, fullMask);
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(dst + i * FP32_LANES, v, fullMask);
        }
    }

    static __simd_vf__ inline void ZeroVf(__ubuf__ float* dst, uint32_t repeats)
    {
        auto fullMask = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::RegTensor<float> zero;
        AscendC::Reg::Duplicate(zero, 0.0F, fullMask);
        for (uint32_t i = 0; i < repeats; ++i) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(dst + i * FP32_LANES, zero, fullMask);
        }
    }
#endif

    __gm__ float* aGmAddr_{nullptr};
    __gm__ float* bGmAddr_{nullptr};
    __gm__ SplitType* wksGmAddr_{nullptr};
    // fp32 elements of the previous unit's tile: its bf16 output follows it
    // in UB, where a larger tile's zero pad reaches.
    uint64_t lastElems_{0};
};

template <class ProblemShape_, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class GemmUniversal<ProblemShape_, BlockMmad_, BlockEpilogue_, BlockScheduler_,
                    AscendC::Std::enable_if_t<AscendC::Std::is_same_v<
                        KernelMatmulFp32EmuBf16, typename BlockMmad_::DispatchPolicy::ScheduleType>>> {
public:
    using ProblemShape = ProblemShape_;
    using BlockMmad = BlockMmad_;
    using BlockEpilogue = BlockEpilogue_;
    using BlockScheduler = BlockScheduler_;

    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockPrologue = BlockPrologueMatmulFp32EmuBf16<BlockMmad, BlockScheduler>;

    static_assert(AscendC::Std::is_same_v<BlockEpilogue_,
                                          Blaze::Epilogue::Block::BlockEpilogueFp32EmuBf16<MatmulFp32EmuBf16Policy>>,
                  "GemmUniversal<KernelMatmulFp32EmuBf16> requires BlockEpilogueFp32EmuBf16<MatmulFp32EmuBf16Policy>");
    static_assert(AscendC::Std::is_same_v<BlockScheduler_, Block::BlockSchedulerMatmulFp32EmuBf16<BlockShape>>,
                  "GemmUniversal<KernelMatmulFp32EmuBf16> requires BlockSchedulerMatmulFp32EmuBf16");

    struct Params {
        ProblemShape problemShape;
        GM_ADDR biasGmAddr{nullptr}; // optional fp32 [n] bias feeding the gemm phase
        // Host-precomputed params: the scheduler decodes the work units from them and
        // Init hands every module the fixed quantities it needs.
        typename BlockScheduler::Params schedulerParams{};
        typename BlockPrologue::Params prologueParams{};
        typename BlockMmad::Params blockMmadParams{};
        typename BlockEpilogue::Params epilogueParams{};
    };

    __aicore__ inline GemmUniversal() {}
    __aicore__ inline ~GemmUniversal() {}

    __aicore__ inline void operator()(const Params& params)
    {
        const auto& schedParams = params.schedulerParams;
        BlockScheduler scheduler(params.problemShape, schedParams);
        Init(params);

        // Every phase covers the whole problem; each active rank walks the units
        // of the phase with a stride of the active rank count (round-robin, the
        // units of a phase are independent).
        if ASCEND_IS_AIC {
            // The launch covers every AIC core: rank = block index, stride = block count.
            const uint32_t rank = static_cast<uint32_t>(AscendC::GetBlockIdx());
            const uint32_t ranks = static_cast<uint32_t>(AscendC::GetBlockNum());
            // Barrier #1: the split data is in the workspace.
            AscendC::SyncAll<false>();
            const uint64_t unitNum = static_cast<uint64_t>(schedParams.mCnt) * schedParams.nCnt * schedParams.gCnt;
            for (uint64_t u = rank; u < unitNum; u += ranks) {
                const EmuGemmShape shape = scheduler.template GetBlockShape<MatmulFp32EmuBf16Phase::GEMM>(u);
                blockMmadOp_(shape, scheduler, u);
            }
            AscendC::SetAtomicNone();
            // Barrier #2: all gemm done -> the AIV merge may start.
            AscendC::SyncAll<false>();
        }

        if ASCEND_IS_AIV {
            // MIX_AIC_1_2: two AIV lanes per AIC core, lane = block index, stride = 2*block count.
            const uint32_t lane = static_cast<uint32_t>(AscendC::GetBlockIdx());
            const uint32_t lanes = 2U * static_cast<uint32_t>(AscendC::GetBlockNum());
            const uint64_t splitUnitNum = static_cast<uint64_t>(schedParams.mCnt) * schedParams.kCnt +
                                          static_cast<uint64_t>(schedParams.kCnt) * schedParams.nCnt;
            for (uint64_t u = lane; u < splitUnitNum; u += lanes) {
                const EmuSplitShape shape = scheduler.template GetBlockShape<MatmulFp32EmuBf16Phase::SPLIT>(u);
                const EmuSplitCoord coord = scheduler.template GetBlockCoord<MatmulFp32EmuBf16Phase::SPLIT>(u);
                prologueOp_(shape, coord);
            }
            // Barrier #1: the split data is in the workspace.
            AscendC::SyncAll<false>();

            // Barrier #2: all gemm done, the accumulators are final.
            AscendC::SyncAll<false>();

            const uint64_t mergeUnitNum = static_cast<uint64_t>(schedParams.mCnt) * schedParams.nCnt *
                                          MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE;
            for (uint64_t u = lane; u < mergeUnitNum; u += lanes) {
                const EmuMergeShape shape = scheduler.template GetBlockShape<MatmulFp32EmuBf16Phase::MERGE>(u);
                const EmuMergeCoord coord = scheduler.template GetBlockCoord<MatmulFp32EmuBf16Phase::MERGE>(u);
                epilogueOp_(shape, coord);
            }
        }
    }

private:
    BlockMmad blockMmadOp_;
    BlockPrologue prologueOp_;
    BlockEpilogue epilogueOp_;
    // Hands each module its params (the gemm phase additionally gets the bias).
    __aicore__ inline void Init(const Params& params)
    {
        if ASCEND_IS_AIC {
            typename BlockMmad::Params mmadParams = params.blockMmadParams;
            mmadParams.biasGmAddr = params.biasGmAddr;
            blockMmadOp_.Init(mmadParams);
        }
        if ASCEND_IS_AIV {
            prologueOp_.Init(params.prologueParams);
            epilogueOp_.Init(params.epilogueParams);
        }
    }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Blaze
