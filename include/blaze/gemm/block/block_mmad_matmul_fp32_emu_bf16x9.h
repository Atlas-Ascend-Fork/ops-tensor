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
 * \file block_mmad_matmul_fp32_emu_bf16x9.h
 * \brief AIC gemm phase of the FP32-emulated BF16x9 matmul. The tile geometry
 *        and the fixed workspace strides/bases arrive as host-precomputed
 *        params; the scheduler turns (unit, round) into the segment's A/B
 *        workspace source offsets and the chunk's accumulator destination.
 *        One operator() call processes one (tile t, K group g) unit:
 *        the 3+3 BF16 component tiles stream from the GM workspace into an L1
 *        double buffer (GM->L1 nd2nz), each K segment loads 3+3 resident
 *        L0A/L0B slots in baseK-sized beats (stepK beats per kL1), and the nine mmads accumulate into
 *        three scale-consistent L0C buckets (components 1/2 are stored in the
 *        2^8 domain by the lossless split):
 *            acc0 (1)     = A0.B0
 *            acc1 (2^8)   = A0.B1 + A1.B0 + A0.B2 + A2.B0
 *            acc2 (2^16)  = A1.B1 + A1.B2 + A2.B1 + A2.B2
 *        On-chip budgets the tile geometry must satisfy (baseM/baseN/kL1 are
 *        16-multiples, baseK a 16-multiple dividing kL1; L0A/L0B only bound the
 *        beat, the L1 double buffer and the prologue UB bound the segment):
 *            L0C (256KB): 3 fp32 buckets       -> baseM*baseN <= 21845
 *            L0A (64KB) : 3 A beat slots bf16   -> baseM*baseK <= 10922
 *            L0B (64KB) : 3 B beat slots bf16   -> baseK*baseN <= 10922
 *            L1  (512KB): 2 stage slots        -> 3*(baseM*kL1 + kL1*baseN)
 *                                                bf16 elements + bias row <= 256KB
 *            UB  (248KB): prologue fp32+bf16   -> 6*max(teA, teB) bytes <= 248KB
 *        The tile edges are capped at 128 (baseM*baseN <= 16384, half the L0C
 *        budget, keeping baseK at 64 and kL1 headroom); with 128/128 and
 *        baseK = 64 the L1 budget caps kL1 at 128.
 *        At every chunk boundary (singleKT segments per chunk, 0 = whole
 *        group) the buckets fixpipe (nz2nd) into the unit's private
 *        workspace accumulator region: chunk c lands in the GM chain
 *        c % accCnt (accCnt interleaved chains per bucket/group/tile), the
 *        first chunk of every chain writes and the later ones atomic-add,
 *        so each chain carries only 1/accCnt of the fp32 rounding chain.
 *        The kernel layer distributes the units over the AIC cores and the
 *        phase boundary is a SyncAll barrier.
 *        All intra-AIC dependencies use the split_weight lock/unlock scheme:
 *            MTE2: LockMte2(l1Stage)   around GM->L1 copies
 *            MTE1: LockMte1(l1Stage) + LockMte1(L0 group) around L1->L0
 *            M   : LockM(L0) + LockM(L0C) around the nine mmads
 *            FIX : LockFix(L0C) around the fixpipe
 *        The mmads and the fixpipe both run with unit_flag disable (the
 *        iterbatch pairing); the M->FIX ordering is the LockM/LockFix
 *        handshake on the L0C group id.
 */

#pragma once

#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/buffer_manager.h"
#include "blaze/gemm/block/block_mmad_decl.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Block {

// Work-unit tuples of one (output tile, K group) unit, round = kL1 segment
// index in the group (decoded by BlockSchedulerMatmulFp32EmuBf16):
//   shape: (kSegCount kL1 segments of the group, chunkSegs kL1 segments per L0C chunk)
//   coord: (aWkOff A component-0 source offset bf16, bWkOff B component-0 source offset bf16,
//           accWkOff fp32 destination of the round's chunk relative to the bucket base,
//           biasGmOff bias GM offset of the tile's column block,
//           biasLen bias columns to load, 0 = this round does not seed the bias)
using EmuGemmShape = AscendC::Std::tuple<uint32_t, uint32_t>;
using EmuGemmCoord = AscendC::Std::tuple<uint64_t, uint64_t, uint64_t, uint32_t, uint32_t>;

template <class AType_, class LayoutA_, class BType_, class LayoutB_, class L0CType_, class LayoutC_, class BiasType_,
          class LayoutBias_>
class BlockMmad<MatmulFp32EmuBf16Policy, AType_, LayoutA_, BType_, LayoutB_, L0CType_, LayoutC_, BiasType_,
                LayoutBias_> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = L0CType_;
    using L0CType = L0CType_;
    using SplitType = bfloat16_t;
    using LayoutA = LayoutA_;
    using LayoutB = LayoutB_;
    using DispatchPolicy = MatmulFp32EmuBf16Policy;

    static_assert(AscendC::Std::is_same_v<AType, float> && AscendC::Std::is_same_v<BType, float> &&
                      AscendC::Std::is_same_v<CType, float> && AscendC::Std::is_same_v<BiasType_, float>,
                  "MatmulFp32EmuBf16 requires FP32 A, B, C and bias types.");
    // The sources are read from GM as stored: row-major (ND) or transposed (DN) storage, plain or ext.
    static_assert(AscendC::Std::is_one_of_v<LayoutA, asc::te::nd_layout_ptn, asc::te::nd_ext_layout_ptn,
                                            asc::te::dn_layout_ptn, asc::te::dn_ext_layout_ptn> &&
                      AscendC::Std::is_one_of_v<LayoutB, asc::te::nd_layout_ptn, asc::te::nd_ext_layout_ptn,
                                                asc::te::dn_layout_ptn, asc::te::dn_ext_layout_ptn>,
                  "MatmulFp32EmuBf16 requires the ND or DN layout (plain or ext) for A and B.");
    static_assert(AscendC::Std::is_one_of_v<LayoutC_, asc::te::nd_layout_ptn, asc::te::nd_ext_layout_ptn> &&
                      AscendC::Std::is_one_of_v<LayoutBias_, asc::te::nd_layout_ptn, asc::te::nd_ext_layout_ptn>,
                  "MatmulFp32EmuBf16 requires the ND layout (plain or ext) for C and bias.");

    // GM source layout templates (nd/nd_ext = row-major storage, dn/dn_ext =
    // transposed storage): the workspace tiles keep the source storage order
    // (the prologue relays it), and the GM->L1 copies pick the frame per side
    // exactly like block_mmad_matmul_emu_split_weight.h:
    //   A: !trans nd -> L1 NZ, trans dn -> L1 ZN; L0A always NZ (m, k)
    //   B: !trans nd -> L1 NZ, trans dn -> L1 ZN; L0B always ZN (k, n)
    static constexpr bool TRANS_A = Blaze::Gemm::IsTrans<LayoutA_>::value;
    static constexpr bool TRANS_B = Blaze::Gemm::IsTrans<LayoutB_>::value;
    using LayoutAL1Ptn = AscendC::Std::conditional_t<TRANS_A, asc::te::zn_layout_ptn, asc::te::nz_layout_ptn>;
    using LayoutBL1Ptn = AscendC::Std::conditional_t<TRANS_B, asc::te::zn_layout_ptn, asc::te::nz_layout_ptn>;

    struct Params {
        GM_ADDR wksGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr}; // optional fp32 [n] bias; nullptr disables
        // Tile geometry and the workspace strides/bases the gemm phase reads
        // (host-precomputed; the per-round addresses come from the scheduler).
        uint32_t baseM{0};       // output tile M edge
        uint32_t baseN{0};       // output tile N edge
        uint32_t kL1{0};         // K per L1 segment (one GM -> L1 load)
        uint32_t baseK{0};       // K per L0 beat (L1 -> L0A/L0B), 16-mult, divides kL1
        uint32_t stepK{0};       // L0 beats per L1 segment = kL1/baseK
        uint32_t accCnt{1};      // interleaved GM accumulator chains per (bucket, group, tile)
        uint64_t teA{0};         // elements per A component tile = baseM*kL1 (L1 slot size)
        uint64_t teB{0};         // elements per B component tile = kL1*baseN (L1 slot size)
        uint64_t compStrideA{0}; // bf16 elements between A components
        uint64_t compStrideB{0}; // bf16 elements between B components
        uint64_t offAcc0{0};     // scale bucket 0 region base (fp32)
        uint64_t offAcc1{0};     // scale bucket 1 region base (fp32)
        uint64_t offAcc2{0};     // scale bucket 2 region base (fp32)
    };

    __aicore__ inline BlockMmad()
    {
        if ASCEND_IS_NOT_AIV {
            AscendC::SetMMLayoutTransform(true);
        }
    }

    __aicore__ inline ~BlockMmad()
    {
        if ASCEND_IS_NOT_AIV {
            AscendC::SetMMLayoutTransform(false);
        }
    }

    __aicore__ inline void Init(const Params& params)
    {
        wksBf16_ = reinterpret_cast<__gm__ SplitType*>(params.wksGmAddr);
        wksFp32_ = reinterpret_cast<__gm__ float*>(params.wksGmAddr);
        biasGm_ = reinterpret_cast<__gm__ float*>(params.biasGmAddr);
        hasBias_ = params.biasGmAddr != nullptr;
        baseM_ = params.baseM;
        baseN_ = params.baseN;
        kL1_ = params.kL1;
        baseK_ = params.baseK;
        stepK_ = params.stepK;
        accCnt_ = params.accCnt;
        compStrideA_ = params.compStrideA;
        compStrideB_ = params.compStrideB;
        offAcc_[0] = params.offAcc0;
        offAcc_[1] = params.offAcc1;
        offAcc_[2] = params.offAcc2;

        uint64_t aL1OneSize = params.teA * sizeof(SplitType);
        uint64_t bL1OneSize = params.teB * sizeof(SplitType);
        constexpr uint64_t slotSize = AscendC::TOTAL_L1_SIZE / DOUBLE_BUFFER_COUNT;
        // 2 stages: |A0,A1,A2,B0,B1,B2------|A0,A1,A2,B0,B1,B2------|Bias|
        for (uint32_t i = 0; i < DOUBLE_BUFFER_COUNT; ++i) {
            uint64_t base = slotSize * i;
            for (uint32_t c = 0; c < MATMUL_FP32_EMU_BF16_COMPONENT_COUNT; ++c) {
                aL1Buffer_[i][c] = base + c * aL1OneSize;
                bL1Buffer_[i][c] = base + MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * aL1OneSize + c * bL1OneSize;
            }
        }
        // The bias row follows the last slot's B tiles (loaded once per unit with the first segment).
        biasL1Buffer_ = slotSize * (DOUBLE_BUFFER_COUNT - 1) +
                        MATMUL_FP32_EMU_BF16_COMPONENT_COUNT * (aL1OneSize + bL1OneSize);
        uint64_t aL0OneSize = static_cast<uint64_t>(baseM_) * baseK_ * sizeof(SplitType);
        uint64_t bL0OneSize = static_cast<uint64_t>(baseK_) * baseN_ * sizeof(SplitType);
        // L0A/L0B: 3 resident component slots each (one baseK beat), no double buffer.
        for (uint32_t c = 0; c < MATMUL_FP32_EMU_BF16_COMPONENT_COUNT; ++c) {
            aL0Buffer_[c] = c * aL0OneSize;
            bL0Buffer_[c] = c * bL0OneSize;
        }
    }

    // One (output tile, K group) unit: rounds = the group's kL1 segments; the
    // scheduler turns (unit, round) into the segment's A/B workspace source
    // offsets and the chunk's accumulator destination (chain chunk % accCnt).
    template <class Scheduler>
    __aicore__ inline void operator()(const EmuGemmShape& shape, const Scheduler& scheduler, uint64_t unit)
    {
        if ASCEND_IS_AIV {
            return;
        }
        const uint32_t kSegCount = AscendC::Std::get<0>(shape);
        const uint32_t chunkSegs = AscendC::Std::get<1>(shape);
        // Prefetch the group's first segment into its L1 double-buffer slot; the
        // bias (when present) is seeded by the round whose coord carries a bias length.
        auto coord = scheduler.template GetBlockCoord<MatmulFp32EmuBf16Phase::GEMM>(unit, 0U);
        CopyWksToL1(coord, 0U, hasBias_ && AscendC::Std::get<4>(coord) != 0U);

        for (uint32_t round = 0U; round < kSegCount; ++round) {
            coord = scheduler.template GetBlockCoord<MatmulFp32EmuBf16Phase::GEMM>(unit, round);
            // L1 double buffer: a segment is loaded into the slot of its
            // parity, the next segment is prefetched into the other slot.
            const uint32_t buf = round % DOUBLE_BUFFER_COUNT;
            const uint32_t nxt = buf ^ 1U;
            const bool chunkFirst = (round % chunkSegs == 0U);
            const bool lastSeg = (round + 1U == kSegCount);
            const bool seedBias = hasBias_ && (AscendC::Std::get<4>(coord) != 0U);

            // L1 holds the whole (kL1-wide) segment; L0 loads stream in
            // baseK-sized beats (the split_weight two-level scheme) and the nine
            // mmads accumulate across beats (init only on the chunk's first beat).
            for (uint32_t beat = 0U; beat < stepK_; ++beat) {
                const uint32_t kOff = beat * baseK_;
                const uint32_t curK = Min(baseK_, kL1_ - kOff);
                const bool beatFirst = (beat == 0U);
                const bool useBiasNow = seedBias && chunkFirst && beatFirst;
                auto l0Tensors = CopyL0FromL1(buf, kOff, curK, useBiasNow);
                Compute(l0Tensors, curK, chunkFirst && beatFirst, useBiasNow);
            }
            if (!lastSeg) {
                CopyWksToL1(scheduler.template GetBlockCoord<MatmulFp32EmuBf16Phase::GEMM>(unit, round + 1U), nxt,
                            false);
            }

            // Chunk boundary: drain L0C into the chunk's interleaved GM chain;
            // the first chunk of every chain is a plain write, the later ones
            // atomic-add.
            if ((round + 1U) % chunkSegs == 0U || lastSeg) {
                const uint32_t chunk = round / chunkSegs;
                if (chunk < accCnt_) {
                    AscendC::SetAtomicNone();
                } else {
                    AscendC::SetAtomicAdd<float>();
                }
                FixpipeBuckets(AscendC::Std::get<2>(coord));
            }
        }
    }

private:
    // GM workspace -> L1 double buffer: one full baseM x kL1 / kL1 x
    // baseN component tile per (component, segment) into the segment's L1
    // stage slot (bases assigned in Init).
    __aicore__ inline void CopyWksToL1(const EmuGemmCoord& coord, uint32_t buf, bool loadBias)
    {
        const uint32_t baseM = baseM_;
        const uint32_t baseN = baseN_;
        const uint32_t kL1 = kL1_;
        auto layoutAL1 = asc::te::make_frame_layout<LayoutAL1Ptn, asc::te::layout_trait_default<SplitType>>(baseM, kL1);
        auto layoutBL1 = asc::te::make_frame_layout<LayoutBL1Ptn, asc::te::layout_trait_default<SplitType>>(kL1, baseN);
        Gemm::LockMte2(static_cast<uint8_t>(buf) + L1_BUFFER_ID_BASE);
        for (uint32_t c = 0U; c < MATMUL_FP32_EMU_BF16_COMPONENT_COUNT; ++c) {
            const uint64_t l1Addr = aL1Buffer_[buf][c];
            auto tensorAL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, SplitType>(l1Addr),
                                                  layoutAL1);
            const uint64_t srcOff = AscendC::Std::get<0>(coord) + c * compStrideA_;
            auto layoutGmA = asc::te::frame_layout_format<LayoutA_, asc::te::layout_trait_default<SplitType>>{}(baseM,
                                                                                                                kL1);
            auto gmA = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(wksBf16_ + srcOff), layoutGmA);
            asc::te::copy(tensorAL1, gmA);
        }
        for (uint32_t c = 0U; c < MATMUL_FP32_EMU_BF16_COMPONENT_COUNT; ++c) {
            const uint64_t l1Addr = bL1Buffer_[buf][c];
            auto tensorBL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, SplitType>(l1Addr),
                                                  layoutBL1);
            const uint64_t srcOff = AscendC::Std::get<1>(coord) + c * compStrideB_;
            auto layoutGmB = asc::te::frame_layout_format<LayoutB_, asc::te::layout_trait_default<SplitType>>{}(kL1,
                                                                                                                baseN);
            auto gmB = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(wksBf16_ + srcOff), layoutGmB);
            asc::te::copy(tensorBL1, gmB);
        }
        if (loadBias) {
            // Bias GM -> L1 (once per output tile: the (1, biasLen) slice at
            // biasGmOff; pad columns are masked by the epilogue).
            auto layoutBiasL1 = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn, float>(1UL, baseN_);
            auto tensorBiasL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, float>(biasL1Buffer_),
                                                     layoutBiasL1);
            auto layoutGmBias = Blaze::Gemm::MakeNDExtLayout<float>(1, AscendC::Std::get<4>(coord),
                                                                    AscendC::Std::get<4>(coord));
            auto gmBias = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>(biasGm_ + AscendC::Std::get<3>(coord)), layoutGmBias);
            asc::te::copy(tensorBiasL1, gmBias);
        }
        Gemm::UnLockMte2(static_cast<uint8_t>(buf) + L1_BUFFER_ID_BASE);
    }

    // L1 -> L0A/L0B of the 3+3 beat slots for the [kOff, kOff+curK) window of
    // the buffered segment; the bias table loads L1 -> L0 bias position when
    // the beat carries it.
    __aicore__ inline auto CopyL0FromL1(uint32_t buf, uint32_t kOff, uint32_t curK, bool needBias)
    {
        const uint32_t baseM = baseM_;
        const uint32_t baseN = baseN_;
        const uint32_t kL1 = kL1_;
        auto layoutAL1 = asc::te::make_frame_layout<LayoutAL1Ptn, asc::te::layout_trait_default<SplitType>>(baseM, kL1);
        auto layoutBL1 = asc::te::make_frame_layout<LayoutBL1Ptn, asc::te::layout_trait_default<SplitType>>(kL1, baseN);
        auto layoutAL0 = asc::te::make_frame_layout<asc::te::nz_layout_ptn, asc::te::layout_trait_default<SplitType>>(
            baseM, curK);
        auto layoutBL0 = asc::te::make_frame_layout<asc::te::zn_layout_ptn, asc::te::layout_trait_default<SplitType>>(
            curK, baseN);
        Gemm::LockMte1(static_cast<uint8_t>(buf) + L1_BUFFER_ID_BASE);
        Gemm::LockMte1(L0_GROUP_ID);
        auto tensorA0 = LoadASlot(layoutAL1, layoutAL0, aL1Buffer_[buf][0U], kOff, curK, aL0Buffer_[0U]);
        auto tensorA1 = LoadASlot(layoutAL1, layoutAL0, aL1Buffer_[buf][1U], kOff, curK, aL0Buffer_[1U]);
        auto tensorA2 = LoadASlot(layoutAL1, layoutAL0, aL1Buffer_[buf][2U], kOff, curK, aL0Buffer_[2U]);
        auto tensorB0 = LoadBSlot(layoutBL1, layoutBL0, bL1Buffer_[buf][0U], kOff, curK, bL0Buffer_[0U]);
        auto tensorB1 = LoadBSlot(layoutBL1, layoutBL0, bL1Buffer_[buf][1U], kOff, curK, bL0Buffer_[1U]);
        auto tensorB2 = LoadBSlot(layoutBL1, layoutBL0, bL1Buffer_[buf][2U], kOff, curK, bL0Buffer_[2U]);
        auto tensorBiasL0 = LoadBiasTable(needBias);
        Gemm::UnLockMte1(L0_GROUP_ID);
        Gemm::UnLockMte1(static_cast<uint8_t>(buf) + L1_BUFFER_ID_BASE);
        // Tuple order: A0, A1, A2, B0, B1, B2, bias table.
        return AscendC::Std::make_tuple(tensorA0, tensorA1, tensorA2, tensorB0, tensorB1, tensorB2, tensorBiasL0);
    }

    // L1 -> L0 bias position (the mmad reads it as the C init). The slot sits
    // inside the L0 group lock scope, so the next unit's reload is WAR-safe.
    __aicore__ inline auto LoadBiasTable(bool needBias)
    {
        const uint64_t nl1Align = Blaze::Gemm::CeilAlign(static_cast<uint64_t>(baseN_),
                                                         static_cast<uint64_t>(BLOCK_CUBE));
        auto layoutBiasL0 = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn, float>(1UL, nl1Align);
        auto tensorBiasL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::bias, float>(0),
                                                 layoutBiasL0);
        if (needBias) {
            auto layoutBiasL1 = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn, float>(1UL, baseN_);
            auto tensorBiasL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, float>(biasL1Buffer_),
                                                     layoutBiasL1);
            asc::te::copy(tensorBiasL0, tensorBiasL1);
        }
        return tensorBiasL0;
    }

    template <typename L1Layout, typename L0Layout>
    __aicore__ inline auto LoadASlot(const L1Layout& layoutL1, const L0Layout& layoutL0, uint64_t l1Addr, uint32_t kOff,
                                     uint32_t curK, uint64_t l0Addr)
    {
        auto tensorAL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, SplitType>(l1Addr),
                                              layoutL1);
        auto tensorAL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, SplitType>(l0Addr),
                                              layoutL0);
        auto tensorBlockAL1 = tensorAL1.slice(
            asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(kOff)),
            asc::te::make_shape(static_cast<int64_t>(baseM_), static_cast<int64_t>(curK)));
        asc::te::copy(tensorAL0, tensorBlockAL1);
        return tensorAL0;
    }

    template <typename L1Layout, typename L0Layout>
    __aicore__ inline auto LoadBSlot(const L1Layout& layoutL1, const L0Layout& layoutL0, uint64_t l1Addr, uint32_t kOff,
                                     uint32_t curK, uint64_t l0Addr)
    {
        auto tensorBL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, SplitType>(l1Addr),
                                              layoutL1);
        auto tensorBL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0b, SplitType>(l0Addr),
                                              layoutL0);
        auto tensorBlockBL1 = tensorBL1.slice(
            asc::te::make_coord(static_cast<int64_t>(kOff), static_cast<int64_t>(0)),
            asc::te::make_shape(static_cast<int64_t>(curK), static_cast<int64_t>(baseN_)));
        asc::te::copy(tensorBL0, tensorBlockBL1);
        return tensorBL0;
    }

    // The nine mmads, grouped into three scale-consistent L0C buckets (A1/A2
    // and B1/B2 are stored in the 2^8 domain, so both residual components of
    // a side share one scale):
    //     acc0 (scale 1)    = A0.B0
    //     acc1 (scale 2^8)  = A0.B1 + A1.B0 + A0.B2 + A2.B0
    //     acc2 (scale 2^16) = A1.B1 + A1.B2 + A2.B1 + A2.B2
    // cMatrixInitVal fires only on the chunk's first beat; later beats and
    // segments accumulate.
    template <typename L0Tensors>
    __aicore__ inline void Compute(const L0Tensors& l0Tensors, uint32_t curK, bool initVal, bool useBias)
    {
        constexpr auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, asc::te::mmad_trait_default{});
        asc::te::mmad_params mmadParams{static_cast<uint16_t>(baseM_), static_cast<uint16_t>(baseN_),
                                        static_cast<uint16_t>(curK), asc::te::unit_flag_mode::disable, false};

        // L0 operands (tuple order, see CopyL0FromL1).
        const auto& a0 = asc::te::get<0>(l0Tensors);
        const auto& a1 = asc::te::get<1>(l0Tensors);
        const auto& a2 = asc::te::get<2>(l0Tensors);
        const auto& b0 = asc::te::get<3>(l0Tensors);
        const auto& b1 = asc::te::get<4>(l0Tensors);
        const auto& b2 = asc::te::get<5>(l0Tensors);

        auto layoutL0C = MakeL0CLayout();
        const uint64_t accRegion = AccRegionBytes();
        // The three bucket regions of L0C, accRegion bytes apart.
        auto tensorAcc0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, L0CType_>(0), layoutL0C);
        auto tensorAcc1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, L0CType_>(accRegion),
                                               layoutL0C);
        auto tensorAcc2 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, L0CType_>(2U * accRegion),
                                               layoutL0C);

        Gemm::LockM(L0_GROUP_ID);
        Gemm::LockM(L0C_GROUP_ID);
        if (useBias) {
            // Bias is the C init of this mmad (init_with_zero false, the
            // block_mmad_matmul_basic.h convention); it belongs to the scale-1
            // bucket, which is the first plain-written chunk of chain 0.
            mmadParams.init_with_zero = false;
            // The bias table is the last element of the operand tuple.
            asc::te::mmad(mmadAtom.with(mmadParams), tensorAcc0, a0, b0, asc::te::get<6>(l0Tensors));
        } else {
            Mmad(mmadAtom, mmadParams, tensorAcc0, a0, b0, initVal);
        }
        Mmad(mmadAtom, mmadParams, tensorAcc1, a0, b1, initVal);
        Mmad(mmadAtom, mmadParams, tensorAcc1, a1, b0, false);
        Mmad(mmadAtom, mmadParams, tensorAcc1, a0, b2, false);
        Mmad(mmadAtom, mmadParams, tensorAcc1, a2, b0, false);
        Mmad(mmadAtom, mmadParams, tensorAcc2, a1, b1, initVal);
        Mmad(mmadAtom, mmadParams, tensorAcc2, a1, b2, false);
        Mmad(mmadAtom, mmadParams, tensorAcc2, a2, b1, false);
        Mmad(mmadAtom, mmadParams, tensorAcc2, a2, b2, false);
        Gemm::UnLockM(L0C_GROUP_ID);
        Gemm::UnLockM(L0_GROUP_ID);
    }

    template <typename MmadAtom, typename MmadParams, typename L0CTensor, typename L0ATensor, typename L0BTensor>
    __aicore__ inline void Mmad(const MmadAtom& mmadAtom, MmadParams& mmadParams, L0CTensor& dst, L0ATensor& a,
                                L0BTensor& b, bool initVal)
    {
        mmadParams.init_with_zero = initVal;
        asc::te::mmad(mmadAtom.with(mmadParams), dst, a, b);
    }

    // Fixpipes the three L0C scale buckets into the unit's workspace
    // accumulator chain (nz2nd, row-major baseM x
    // baseN fp32 tiles; atomic mode preset by the caller for the chain's
    // later chunks). unit_flag disable pairs with the disable-mode mmads
    // (iterbatch convention); LockFix orders it after the M pipe.
    __aicore__ inline void FixpipeBuckets(uint64_t accWkOff)
    {
        auto layoutL0C = MakeL0CLayout();
        const uint64_t accRegion = AccRegionBytes();
        asc::te::l0c_to_gm_params fixpParams{asc::te::unit_flag_mode::disable};
        auto copyL0C2GM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
        Gemm::LockFix(L0C_GROUP_ID);
        for (uint32_t j = 0U; j < MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT; ++j) {
            auto tensorAcc = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0c, L0CType_>(j * accRegion), layoutL0C);
            auto gmAcc = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>(wksFp32_ + offAcc_[j] + accWkOff),
                Blaze::Gemm::MakeNDExtLayout<float>(baseM_, baseN_, baseN_));
            asc::te::copy(copyL0C2GM.with(fixpParams), gmAcc, tensorAcc);
        }
        Gemm::UnLockFix(L0C_GROUP_ID);
    }

    __aicore__ inline auto MakeL0CLayout()
    {
        return asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_L0C>>{}(baseM_, baseN_);
    }

    // Byte stride between two L0C bucket regions: L0C is split into
    // MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT equal regions, each rounded down to the allocation
    // granularity of 512B (the 3-bucket split does not divide 256KB evenly).
    __aicore__ inline static uint64_t AccRegionBytes()
    {
        constexpr uint64_t L0C_ALIGN = 512ULL; // L0C allocation granularity in bytes
        return (AscendC::TOTAL_L0C_SIZE / MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT) / L0C_ALIGN * L0C_ALIGN;
    }

    // Mutex ids of the split_weight lock scheme, per the buffer_manager.h
    // layout: one L0 group for the 3+3 resident slots (no double buffer) and
    // one L0C group for the buckets.
    static constexpr uint8_t L0_GROUP_ID = static_cast<uint8_t>(L0_BUFFER_ID_BASE);
    static constexpr uint8_t L0C_GROUP_ID = static_cast<uint8_t>(L0C_BUFFER_ID_BASE);

    __gm__ SplitType* wksBf16_{nullptr}; // BF16 component region of the workspace
    __gm__ float* wksFp32_{nullptr};     // FP32 accumulator region of the workspace
    __gm__ float* biasGm_{nullptr};      // optional fp32 [n] bias
    bool hasBias_{false};
    // Tile geometry and the host-precomputed workspace strides (per-round
    // addresses come from the scheduler).
    uint32_t baseM_{0};       // output tile M edge
    uint32_t baseN_{0};       // output tile N edge
    uint32_t kL1_{0};         // K per L1 segment (one GM -> L1 load)
    uint32_t baseK_{0};       // K per L0 beat (L1 -> L0A/L0B)
    uint32_t stepK_{0};       // L0 beats per L1 segment
    uint32_t accCnt_{0};      // interleaved GM accumulator chains per (bucket, group, tile)
    uint64_t compStrideA_{0}; // bf16 elements between A components
    uint64_t compStrideB_{0}; // bf16 elements between B components
    uint64_t offAcc_[MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT] = {0}; // scale bucket region bases (fp32 elements)
    // On-chip buffer bases in bytes (assigned in Init).
    uint64_t aL1Buffer_[DOUBLE_BUFFER_COUNT][MATMUL_FP32_EMU_BF16_COMPONENT_COUNT] = {{0}}; // [stage][component]
    uint64_t bL1Buffer_[DOUBLE_BUFFER_COUNT][MATMUL_FP32_EMU_BF16_COMPONENT_COUNT] = {{0}};
    uint64_t biasL1Buffer_{0};
    uint64_t aL0Buffer_[MATMUL_FP32_EMU_BF16_COMPONENT_COUNT] = {0};
    uint64_t bL0Buffer_[MATMUL_FP32_EMU_BF16_COMPONENT_COUNT] = {0};
};

} // namespace Block
} // namespace Gemm
} // namespace Blaze
