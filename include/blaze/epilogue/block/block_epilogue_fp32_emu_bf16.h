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
 * \file block_epilogue_fp32_emu_bf16.h
 * \brief AIV merge phase of the FP32-emulated BF16x9 matmul. One operator()
 *        call merges one baseM/2-row strip of one output tile: for every
 *        bucket the accCnt*gCnt GM accumulator chains (addresses from the
 *        scheduler, strides/bases host-precomputed) stream from the GM workspace
 *        into UB and sum with an exact compensated add (TwoSum, fixed a-major
 *        chain order, deterministic); the three scale buckets (acc0 = 1,
 *        acc1 = 2^8, acc2 = 2^16 domain) then merge with the exact 2^-8
 *        rescale, compensated as well:
 *            (acc1) += acc2 * 2^-8;  (acc0) += acc1 * 2^-8;  C = acc0
 *        The fixed strides and bases arrive as host-precomputed params; the
 *        scheduler hands the strip's output offset and accumulator offset. The
 *        result flushes row-block-wise to the ND GM
 *        output. The kernel layer distributes the units over the AIV lanes and
 *        the phase boundary is a SyncAll barrier; this component carries only
 *        intra-AIV hard events.
 *        UB layout per row block (blkElems fp32 per slot, blkElems <= 4096):
 *            [ S0 S1 S2 | C0 C1 C2 | P0 P1 P2 ]
 *        S: running bucket sums, C: their TwoSum compensation terms, P: the
 *        chain partials of the buckets (P0 doubles as the scaled merge
 *        operand); 9 x 16KB = 144KB.
 */

#pragma once

#include "kernel_basic_intf.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "tensor_api/tensor.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "c_api/utils/sys_var.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

// Work-unit tuples of one (output tile, row strip) unit (decoded by
// BlockSchedulerMatmulFp32EmuBf16):
//   shape: (rows valid rows of the strip, cols valid columns of the tile)
//   coord: (cGmOff fp32 element offset of the strip origin, cStride output row width,
//           accWkOff fp32 accumulator offset of the strip relative to the bucket base)
using EmuMergeShape = AscendC::Std::tuple<uint32_t, uint32_t>;
using EmuMergeCoord = AscendC::Std::tuple<uint64_t, uint32_t, uint64_t>;

template <class DispatchPolicy_>
class BlockEpilogueFp32EmuBf16 {
public:
    using DispatchPolicy = DispatchPolicy_;
    static_assert(AscendC::Std::is_same_v<DispatchPolicy_, Blaze::Gemm::MatmulFp32EmuBf16Policy>,
                  "BlockEpilogueFp32EmuBf16 requires MatmulFp32EmuBf16Policy.");
    __aicore__ inline BlockEpilogueFp32EmuBf16() = default;
    __aicore__ inline ~BlockEpilogueFp32EmuBf16() = default;

    struct Params {
        GM_ADDR wksGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        // Fixed quantities (host-precomputed); the per-unit addresses come from
        // the scheduler.
        uint32_t baseN{0};          // output tile N edge
        uint32_t stripRows{0};      // rows of one merge strip (UB row-block sizing)
        uint32_t gCnt{0};           // K groups
        uint32_t accCnt{0};         // interleaved GM accumulator chains per (bucket, group, tile)
        uint32_t chunkCount{0};     // L0C chunks the gemm emitted per full group
        uint32_t lastChunkCount{0}; // L0C chunks of the last K group
        uint64_t gSpan{0};          // fp32 elements per (chain, group)
        uint64_t chainSpan{0};      // fp32 elements per chain = gCnt*gSpan
        uint64_t offAcc0{0};        // scale bucket 0 region base (fp32)
        uint64_t offAcc1{0};        // scale bucket 1 region base (fp32)
        uint64_t offAcc2{0};        // scale bucket 2 region base (fp32)
    };

    __aicore__ inline void Init(const Params& params)
    {
        wksFp32_ = reinterpret_cast<__gm__ float*>(params.wksGmAddr);
        cGmAddr_ = reinterpret_cast<__gm__ float*>(params.cGmAddr);
        baseN_ = params.baseN;
        gCnt_ = params.gCnt;
        accCnt_ = params.accCnt;
        chunkCount_ = params.chunkCount;
        lastChunkCount_ = params.lastChunkCount;
        gSpan_ = params.gSpan;
        chainSpan_ = params.chainSpan;
        offAcc_[0] = params.offAcc0;
        offAcc_[1] = params.offAcc1;
        offAcc_[2] = params.offAcc2;
        // Row block: as many rows as fit BLK_ELEMS, aligned down to ROW_ALIGN
        // rows, capped at the strip height (and at least ROW_ALIGN rows).
        uint32_t blkRows = BLK_ELEMS / baseN_ / ROW_ALIGN * ROW_ALIGN;
        blkRows = Blaze::Gemm::Max(Blaze::Gemm::Min(blkRows, params.stripRows), ROW_ALIGN);
        blkRows_ = blkRows;
        blkElems_ = blkRows * baseN_;
    }

    // One (tile, strip) unit: exact sum of the chains of every bucket,
    // compensated bucket merge, row-block-wise flush of the valid area.
    __aicore__ inline void operator()(const EmuMergeShape& shape, const EmuMergeCoord& coord)
    {
        if ASCEND_IS_AIC {
            return;
        }
        const uint32_t mLen = AscendC::Std::get<0>(shape);
        const uint32_t nLen = AscendC::Std::get<1>(shape);
        if (mLen == 0U) {
            return;
        }
        // Output view of the strip: mLen x nLen at the scheduler's offset, row width cStride.
        auto gmC = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(cGmAddr_ + AscendC::Std::get<0>(coord)),
            Blaze::Gemm::MakeNDExtLayout<float>(mLen, nLen, AscendC::Std::get<1>(coord)));

#ifdef __NPU_ARCH__
        const uint32_t repeats = blkElems_ / FP32_LANES; // vector repeats of one row block
#endif
        constexpr float invScale = Blaze::Gemm::MATMUL_FP32_EMU_BF16_SPLIT_INV_SCALE;
        for (uint32_t r0 = 0U; r0 < mLen; r0 += blkRows_) {
            const uint32_t rows = Blaze::Gemm::Min(blkRows_, mLen - r0);
            const uint64_t blkOff = AscendC::Std::get<2>(coord) + static_cast<uint64_t>(r0) * baseN_;

            // 1) Chain (a=0, g=0) of every bucket -> running sums S; compensation C = 0.
            //    Every chain load covers the block's valid rows only (rows may
            //    be shorter than the slot at the end of a strip): the rows past
            //    them belong to the next tile or lie beyond the workspace.
            for (uint32_t j = 0U; j < Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT; ++j) {
                LoadChain(SLOT_SUM + j, j, 0U, 0U, blkOff, rows);
#ifdef __NPU_ARCH__
                asc_vf_call<ZeroVf>(UbBlkPtr(SLOT_COMP + j), repeats);
#endif
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // 2) The remaining chains in the fixed (a, g) a-major order,
            //    skipping the chains the block never wrote (a >= chunks of
            //    group g): compensated add of the bucket partials.
            for (uint32_t a = 0U; a < accCnt_; ++a) {
                for (uint32_t g = 0U; g < gCnt_; ++g) {
                    if ((a == 0U && g == 0U) || a >= ((g == gCnt_ - 1U) ? lastChunkCount_ : chunkCount_)) {
                        continue;
                    }
                    for (uint32_t j = 0U; j < Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT; ++j) {
                        LoadChain(SLOT_PART + j, j, a, g, blkOff, rows);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
#ifdef __NPU_ARCH__
                    for (uint32_t j = 0U; j < Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT; ++j) {
                        asc_vf_call<TwoSumVf>(UbBlkPtr(SLOT_SUM + j), UbBlkPtr(SLOT_COMP + j), UbBlkPtr(SLOT_PART + j),
                                              repeats);
                    }
#endif
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                }
            }

            // 3) Bucket merge with the exact 2^-8 rescale, compensated:
            //        (S1,C1) += (S2,C2) * 2^-8 ;  (S0,C0) += (S1,C1) * 2^-8
            //    and output S0 + C0. P0 (free once the chain loop is done)
            //    holds the scaled operand; the scale is a power of two, so
            //    the multiply only shifts the exponent and stays exact. Per
            //    step: scale the source sum into P0 and TwoSum it into the
            //    target sum, then fold the scaled source compensation into the
            //    target compensation.
#ifdef __NPU_ARCH__
            asc_vf_call<ScaleVf>(UbBlkPtr(SLOT_PART), UbBlkPtr(SLOT_SUM + ACC2), repeats, invScale);
            asc_vf_call<TwoSumVf>(UbBlkPtr(SLOT_SUM + ACC1), UbBlkPtr(SLOT_COMP + ACC1), UbBlkPtr(SLOT_PART), repeats);
            asc_vf_call<ScaleVf>(UbBlkPtr(SLOT_PART), UbBlkPtr(SLOT_COMP + ACC2), repeats, invScale);
            asc_vf_call<AccumulateVf>(UbBlkPtr(SLOT_COMP + ACC1), UbBlkPtr(SLOT_PART), repeats);
            asc_vf_call<ScaleVf>(UbBlkPtr(SLOT_PART), UbBlkPtr(SLOT_SUM + ACC1), repeats, invScale);
            asc_vf_call<TwoSumVf>(UbBlkPtr(SLOT_SUM + ACC0), UbBlkPtr(SLOT_COMP + ACC0), UbBlkPtr(SLOT_PART), repeats);
            asc_vf_call<ScaleVf>(UbBlkPtr(SLOT_PART), UbBlkPtr(SLOT_COMP + ACC1), repeats, invScale);
            asc_vf_call<AccumulateVf>(UbBlkPtr(SLOT_COMP + ACC0), UbBlkPtr(SLOT_PART), repeats);
            asc_vf_call<AccumulateVf>(UbBlkPtr(SLOT_SUM + ACC0), UbBlkPtr(SLOT_COMP + ACC0), repeats);
#endif
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

            // 4) Flush the valid block area (S0) to the ND GM output.
            auto ubOut = MakeBlkTensor(SLOT_SUM);
            auto ubSlice = ubOut.slice(asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(0)),
                                       asc::te::make_shape(static_cast<int64_t>(rows), static_cast<int64_t>(nLen)));
            auto gmSlice = gmC.slice(asc::te::make_coord(static_cast<int64_t>(r0), static_cast<int64_t>(0)),
                                     asc::te::make_shape(static_cast<int64_t>(rows), static_cast<int64_t>(nLen)));
            asc::te::copy(gmSlice, ubSlice);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
    }

private:
    // One UB slot holds BLK_ELEMS fp32: the 3*bucket slots then take 9*16KB =
    // 144KB, under the 248KB UB.
    static constexpr uint32_t BLK_ELEMS = 4096U;
    // Slot groups of a row block, one slot per scale bucket:
    //   [ S0 S1 S2 | C0 C1 C2 | P0 P1 P2 ]
    // S: running bucket sums (S0 is also the output), C: their TwoSum
    // compensation terms, P: the chain partials (P0 doubles as the scaled
    // merge operand).
    static constexpr uint32_t SLOT_SUM = 0U;
    static constexpr uint32_t SLOT_COMP = Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT;
    static constexpr uint32_t SLOT_PART = 2U * Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT;
    // Scale bucket indices: acc0 scale 1 (A0.B0), acc1 scale 2^8, acc2 scale 2^16.
    static constexpr uint32_t ACC0 = 0U;
    static constexpr uint32_t ACC1 = 1U;
    static constexpr uint32_t ACC2 = 2U;
    // Row-block height alignment: with baseN a 16-multiple, a multiple of 8 rows
    // keeps blkElems a multiple of the 64-lane fp32 vector register; also the
    // minimum block height.
    static constexpr uint32_t ROW_ALIGN = 8U;
#ifdef __NPU_ARCH__
    // fp32 lanes of one vector register (asc_get_vf_len bytes per register).
    static constexpr uint32_t FP32_LANES = static_cast<uint32_t>(asc_get_vf_len()) / sizeof(float);
#endif

    // UB slot (blkRows_ x baseN, row width baseN) at blkElems_ fp32 granularity.
    __aicore__ inline auto MakeBlkTensor(uint32_t slot)
    {
        const uint64_t base = static_cast<uint64_t>(slot) * blkElems_ * sizeof(float);
        return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(base),
                                    Blaze::Gemm::MakeNDExtLayout<float>(blkRows_, baseN_, baseN_));
    }

    __aicore__ inline __ubuf__ float* UbBlkPtr(uint32_t slot)
    {
        auto tensor = MakeBlkTensor(slot);
        return reinterpret_cast<__ubuf__ float*>(tensor.data().get());
    }

    // GM chain (a, g) of bucket j at the block origin, rows x baseN:
    // acc[j][a][g][t] = offAcc[j] + a*gCnt*gSpan + g*gSpan + t*teC.
    __aicore__ inline auto MakeChainTensor(uint32_t j, uint32_t a, uint32_t g, uint64_t blkOff, uint32_t rows)
    {
        return asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(wksFp32_ + offAcc_[j] + a * chainSpan_ + g * gSpan_ + blkOff),
            Blaze::Gemm::MakeNDExtLayout<float>(rows, baseN_, baseN_));
    }

    // Chain (a, g) of bucket j -> the first rows rows of the UB slot (the slot
    // keeps its full blkRows_ x baseN view; the rows past the load are never
    // flushed).
    __aicore__ inline void LoadChain(uint32_t slot, uint32_t j, uint32_t a, uint32_t g, uint64_t blkOff, uint32_t rows)
    {
        auto ubBlk = MakeBlkTensor(slot);
        asc::te::copy(ubBlk.slice(asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(0)),
                                  asc::te::make_shape(static_cast<int64_t>(rows), static_cast<int64_t>(baseN_))),
                      MakeChainTensor(j, a, g, blkOff, rows));
    }

    // Zero out count fp32 elements.

#ifdef __NPU_ARCH__
    static __simd_vf__ inline void ZeroVf(__ubuf__ float* dst, uint32_t repeats)
    {
        auto fullMask = AscendC::Reg::CreateMask<float>();
        AscendC::Reg::RegTensor<float> zero;
        AscendC::Reg::Duplicate(zero, 0.0F, fullMask);
        for (uint32_t i = 0U; i < repeats; ++i) {
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(dst + i * FP32_LANES, zero, fullMask);
        }
    }

    // Flat out += src over count elements.
    static __simd_vf__ inline void AccumulateVf(__ubuf__ float* out, __ubuf__ float* src, uint32_t repeats)
    {
        auto fullMask = AscendC::Reg::CreateMask<float>();
        for (uint32_t i = 0U; i < repeats; ++i) {
            AscendC::Reg::RegTensor<float> v0, v1;
            AscendC::Reg::DataCopy<float>(v0, out + i * FP32_LANES);
            AscendC::Reg::DataCopy<float>(v1, src + i * FP32_LANES);
            AscendC::Reg::Add(v0, v0, v1, fullMask);
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(out + i * FP32_LANES, v0, fullMask);
        }
    }

    // TwoSum (Knuth 2Sum, exact for any magnitudes, no compare/select) in one
    // register pass (peak 7 live registers):
    //   t = s + p; v = t - s; a' = t - v; e = (s - a') + (p - v); c += e; s = t
    static __simd_vf__ inline void TwoSumVf(__ubuf__ float* s, __ubuf__ float* c, __ubuf__ float* p, uint32_t repeats)
    {
        auto fullMask = AscendC::Reg::CreateMask<float>();
        for (uint32_t i = 0U; i < repeats; ++i) {
            AscendC::Reg::RegTensor<float> rs, rp, rt, rv, rbb, rar, re, rc;
            AscendC::Reg::DataCopy<float>(rs, s + i * FP32_LANES);
            AscendC::Reg::DataCopy<float>(rp, p + i * FP32_LANES);
            AscendC::Reg::Add(rt, rs, rp, fullMask);
            AscendC::Reg::Sub(rv, rt, rs, fullMask);
            AscendC::Reg::Sub(rbb, rt, rv, fullMask);
            AscendC::Reg::Sub(rar, rs, rbb, fullMask);
            AscendC::Reg::Sub(re, rp, rv, fullMask);
            AscendC::Reg::Add(re, rar, re, fullMask);
            AscendC::Reg::DataCopy<float>(rc, c + i * FP32_LANES);
            AscendC::Reg::Add(rc, rc, re, fullMask);
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(c + i * FP32_LANES, rc, fullMask);
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(s + i * FP32_LANES, rt, fullMask);
        }
    }

    // Flat dst = src * scale over count elements (scale is a power of two,
    // so the multiply only shifts the exponent and is exact).
    static __simd_vf__ inline void ScaleVf(__ubuf__ float* dst, __ubuf__ float* src, uint32_t repeats, float scale)
    {
        auto fullMask = AscendC::Reg::CreateMask<float>();
        for (uint32_t i = 0U; i < repeats; ++i) {
            AscendC::Reg::RegTensor<float> v;
            AscendC::Reg::DataCopy<float>(v, src + i * FP32_LANES);
            AscendC::Reg::Muls(v, v, scale, fullMask);
            AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(dst + i * FP32_LANES, v, fullMask);
        }
    }
#endif

    __gm__ float* wksFp32_{nullptr}; // FP32 accumulator region of the workspace
    __gm__ float* cGmAddr_{nullptr}; // ND FP32 output
    uint32_t blkRows_{0};            // rows of one processed row block
    uint32_t blkElems_{0};           // fp32 elements per UB slot = blkRows*baseN
    // Fixed quantities (host-precomputed); the per-unit addresses come from the scheduler.
    uint32_t baseN_{0};          // output tile N edge
    uint32_t accCnt_{0};         // interleaved GM accumulator chains per (bucket, group, tile)
    uint32_t gCnt_{0};           // K groups
    uint32_t chunkCount_{0};     // L0C chunks per full K group
    uint32_t lastChunkCount_{0}; // L0C chunks of the last K group
    uint64_t gSpan_{0};          // fp32 elements per (chain, group)
    uint64_t chainSpan_{0};      // fp32 elements per chain
    uint64_t offAcc_[Blaze::Gemm::MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT] = {
        0}; // scale bucket region bases (fp32 elements)
};

} // namespace Block
} // namespace Epilogue
} // namespace Blaze
