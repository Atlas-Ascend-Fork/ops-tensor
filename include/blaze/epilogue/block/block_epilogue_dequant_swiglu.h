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
 * \file block_epilogue_dequant_swiglu.h
 * \brief Accumulate two INT32 branches with per-group FP32 scales, then produce FP32 SwiGLU.
 */

#pragma once

#include "kernel_basic_intf.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "c_api/utils/sys_var.h"
#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

/*!
 * \brief Accumulate two INT32 branches with per-group FP32 scales, then produce FP32 SwiGLU.
 *
 * Each call consumes one K group for a tile. The last group applies the token scale to both
 * branch sums and writes the SwiGLU result to the FP32 workspace.
 */
class BlockEpilogueDequantSwiglu {
public:
    using L0CType = int32_t;
    using OutType = float;
    using AccumulatorTensorParams = Blaze::Epilogue::Block::AccumulatorTensorParams;

    struct Params {
        GM_ADDR xScaleGmAddr{nullptr};
        GM_ADDR sGmAddr{nullptr};
        int64_t sRowStride{0}; //!< GM float elements, independent of the UB pitch.
        uint32_t baseM{0};     //!< Full Cube tile height before splitting rows between the two AIVs.
        uint32_t baseN{0};     //!< Branch tile width, equal to L0 tile N and a positive multiple of 32.
    };

    __aicore__ inline ~BlockEpilogueDequantSwiglu();
    __aicore__ inline void Init(const Params& params);
    __aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
    template <typename GmScaleTensor>
    __aicore__ inline void operator()(const GmScaleTensor& actScale, const GmScaleTensor& gateScale, uint64_t rowOffset,
                                      uint64_t hOffset, uint32_t curM, uint32_t curN, bool firstKGroup, bool lastKGroup,
                                      uint32_t slot);

private:
    enum class KGroupPhase { SINGLE, FIRST, MIDDLE, LAST };

    static constexpr uint32_t ACT_BRANCH = 0;
    static constexpr uint32_t GATE_BRANCH = 1;
    static constexpr uint32_t BRANCH_COUNT = 2;
    static constexpr uint32_t RAW_SLOT_COUNT = 2;
    static constexpr uint32_t ACT_PLANE = RAW_SLOT_COUNT * BRANCH_COUNT;
    static constexpr uint32_t GATE_PLANE = ACT_PLANE + GATE_BRANCH;
    static constexpr uint32_t PLANE_COUNT = GATE_PLANE + 1;
    static constexpr uint32_t PACKED_SCALE_BYTES_PER_COLUMN = BRANCH_COUNT * sizeof(uint64_t);
    static constexpr uint32_t SCALE_BYTES_PER_COLUMN = PACKED_SCALE_BYTES_PER_COLUMN + BRANCH_COUNT * sizeof(float);
    static constexpr uint32_t TOKEN_SCALE_EVENT = BRANCH_COUNT;
    static constexpr uint32_t SCALE_READ_EVENT = 1;
    static constexpr uint32_t S_WRITE_EVENT = 0;
    static constexpr uint32_t INT32_BLOCK_ELEMENTS = Gemm::BLOCK_SIZE / sizeof(int32_t);
    static constexpr uint32_t GATHER_REPEAT_BYTES = 256;
    static constexpr uint32_t GATHER_REPEAT_BLOCKS = GATHER_REPEAT_BYTES / Gemm::BLOCK_SIZE;
    static constexpr uint32_t PACKED_SCALES_PER_REPEAT = GATHER_REPEAT_BYTES / sizeof(uint64_t);
    static constexpr uint8_t GATHER_LOW_WORD_PATTERN = 1;
#ifdef __NPU_ARCH__
    static constexpr AscendC::Reg::CastTrait INT32_TO_FP32 = {
        AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
    static constexpr AscendC::Reg::DivSpecificMode SIGMOID_DIV_MODE = {AscendC::Reg::MaskMergeMode::ZEROING, true};
#endif // __NPU_ARCH__

    __aicore__ inline void Drain();
    __aicore__ inline void DispatchDequantSwiglu(uint32_t rows, uint32_t curN, uint32_t slot, bool firstKGroup,
                                                 bool lastKGroup);
    __aicore__ inline void StoreFp32Workspace(uint64_t aivRowOffset, uint64_t hOffset, uint32_t rows, uint32_t curN);
    __aicore__ inline void DecodeChannelScale(uint32_t branch, uint32_t n);
    template <KGroupPhase Phase>
    __aicore__ inline void ComputeDequantSwiglu(uint32_t rows, uint32_t n, uint32_t slot);
    template <KGroupPhase Phase>
    static __simd_vf__ inline void DequantSwigluVf(__ubuf__ int32_t* rawAct, __ubuf__ int32_t* rawGate,
                                                   __ubuf__ float* actState, __ubuf__ float* gateState,
                                                   __ubuf__ float* actScale, __ubuf__ float* gateScale,
                                                   __ubuf__ float* tokenScale, uint32_t rows, uint32_t n,
                                                   uint32_t rawPitch, uint32_t statePitch, uint32_t elementsPerVf,
                                                   uint16_t nLoops);

    Params params_{};
    uint32_t planeBytes_{0};
    bool hasPendingSWrite_{false};
};

__aicore__ inline BlockEpilogueDequantSwiglu::~BlockEpilogueDequantSwiglu()
{
    if ASCEND_IS_AIV {
        Drain();
    }
}

__aicore__ inline void BlockEpilogueDequantSwiglu::Init(const Params& params)
{
    params_ = params;
    planeBytes_ = (params.baseM / Gemm::MIX_CV_RATIO) * params.baseN * sizeof(float);
}

__aicore__ inline auto BlockEpilogueDequantSwiglu::GetAccumulatorTensor(const AccumulatorTensorParams& params) const
{
    // Fixpipe splits the rows across both AIVs. params.slot indexes the raw plane (2 * slot + branch).
    const auto layout = asc::te::make_frame_layout<asc::te::nd_layout_ptn>(
        Gemm::CeilAlign(params.rows, Gemm::ALIGN_NUM_2), Gemm::CeilAlign(params.cols, int64_t{INT32_BLOCK_ELEMENTS}));
    return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, int32_t>(params.slot * planeBytes_),
                                layout);
}

template <typename GmScaleTensor>
__aicore__ inline void BlockEpilogueDequantSwiglu::operator()(const GmScaleTensor& actScale,
                                                              const GmScaleTensor& gateScale, uint64_t rowOffset,
                                                              uint64_t hOffset, uint32_t curM, uint32_t curN,
                                                              bool firstKGroup, bool lastKGroup, uint32_t slot)
{
    const uint32_t halfRows = Gemm::CeilDiv(curM, uint32_t{Gemm::ALIGN_NUM_2});
    const uint32_t sub = asc_get_sub_block_id();
    const uint32_t rows = sub == 0 ? halfRows : curM - halfRows;
    const uint64_t aivRowOffset = rowOffset + sub * halfRows;
    if (rows == 0) {
        // The AIC waits for both AIVs before reusing the slot, even when the second half has no rows.
        Gemm::Sync::NotifyCube(Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot);
        return;
    }

    for (uint32_t branch = ACT_BRANCH; branch < BRANCH_COUNT; ++branch) {
        const uint32_t packedOffset = PLANE_COUNT * planeBytes_ + branch * params_.baseN * sizeof(uint64_t);
        const auto& scaleGm = branch == ACT_BRANCH ? actScale : gateScale;
        const auto packedScale = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub, uint64_t>(packedOffset), scaleGm.layout());
        asc::te::copy(packedScale, scaleGm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(branch);
    }
    if (lastKGroup) {
        const uint32_t tokenOffset = PLANE_COUNT * planeBytes_ + params_.baseN * SCALE_BYTES_PER_COLUMN;
        const auto tokenLayout = asc::te::make_layout(asc::te::make_shape(rows), asc::te::make_stride(int64_t{1}));
        const auto tokenUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(tokenOffset),
                                                  tokenLayout);
        const auto tokenGm = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ float*>(params_.xScaleGmAddr) +
                                                         aivRowOffset),
            tokenLayout);
        asc::te::copy(tokenUb, tokenGm);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(TOKEN_SCALE_EVENT);
    }

    // On the last K group, weight-scale decoding can overlap the token-scale copy.
    for (uint32_t branch = ACT_BRANCH; branch < BRANCH_COUNT; ++branch) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(branch);
        DecodeChannelScale(branch, curN);
    }
    if (lastKGroup) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(TOKEN_SCALE_EVENT);
    }

    // MTE3 reads the previous tile's S from the gate plane until its GM write completes.
    Drain();
    DispatchDequantSwiglu(rows, curN, slot, firstKGroup, lastKGroup);
    AscendC::PipeBarrier<PIPE_V>();
    // Gate the next call's MTE2 scale load without stalling MTE3 or Cube ACK.
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(SCALE_READ_EVENT);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(SCALE_READ_EVENT);

    // The VF has consumed both raw branches. The AIC can reuse this slot while MTE3 writes S from the gate plane.
    Gemm::Sync::NotifyCube(Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot);
    if (lastKGroup) {
        StoreFp32Workspace(aivRowOffset, hOffset, rows, curN);
    }
}

__aicore__ inline void BlockEpilogueDequantSwiglu::Drain()
{
    if (hasPendingSWrite_) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(S_WRITE_EVENT);
        hasPendingSWrite_ = false;
    }
}

__aicore__ inline void BlockEpilogueDequantSwiglu::DispatchDequantSwiglu(uint32_t rows, uint32_t curN, uint32_t slot,
                                                                         bool firstKGroup, bool lastKGroup)
{
    if (firstKGroup && lastKGroup) {
        ComputeDequantSwiglu<KGroupPhase::SINGLE>(rows, curN, slot);
    } else if (firstKGroup) {
        ComputeDequantSwiglu<KGroupPhase::FIRST>(rows, curN, slot);
    } else if (lastKGroup) {
        ComputeDequantSwiglu<KGroupPhase::LAST>(rows, curN, slot);
    } else {
        ComputeDequantSwiglu<KGroupPhase::MIDDLE>(rows, curN, slot);
    }
}

__aicore__ inline void BlockEpilogueDequantSwiglu::StoreFp32Workspace(uint64_t aivRowOffset, uint64_t hOffset,
                                                                      uint32_t rows, uint32_t curN)
{
    const auto layout = Gemm::MakeNDExtLayout<float>(rows, curN, params_.baseN);
    const auto resultUb = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, float>(GATE_PLANE * planeBytes_), layout);
    const auto resultGm = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ float*>(params_.sGmAddr) +
                                                     aivRowOffset * params_.sRowStride + hOffset),
        Gemm::MakeNDExtLayout<float>(rows, curN, params_.sRowStride));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(S_WRITE_EVENT);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(S_WRITE_EVENT);
    asc::te::copy(resultGm, resultUb);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(S_WRITE_EVENT);
    hasPendingSWrite_ = true;
}

__aicore__ inline void BlockEpilogueDequantSwiglu::DecodeChannelScale(uint32_t branch, uint32_t n)
{
    const uint32_t packedOffset = PLANE_COUNT * planeBytes_ + branch * params_.baseN * sizeof(uint64_t);
    const uint32_t decodedOffset = PLANE_COUNT * planeBytes_ + params_.baseN * PACKED_SCALE_BYTES_PER_COLUMN +
                                   branch * params_.baseN * sizeof(float);
    auto packedScale = AscendC::LocalTensor<uint64_t>(AscendC::TPosition::VECIN, packedOffset, params_.baseN);
    auto scale = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, decodedOffset, params_.baseN);
    AscendC::GatherMaskParams gather{};
    gather.src0BlockStride = 1;
    gather.repeatTimes = n / PACKED_SCALES_PER_REPEAT;
    gather.src0RepeatStride = GATHER_REPEAT_BLOCKS;
    gather.src1RepeatStride = 0;
    uint64_t selected = 0;
    // Each packed UINT64 carries the signed FP32 scale's bit pattern in its low word.
    AscendC::GatherMask(scale.ReinterpretCast<uint32_t>(), packedScale.ReinterpretCast<uint32_t>(),
                        GATHER_LOW_WORD_PATTERN, false, 0, gather, selected);
    AscendC::PipeBarrier<PIPE_V>();
}

template <BlockEpilogueDequantSwiglu::KGroupPhase Phase>
__aicore__ inline void BlockEpilogueDequantSwiglu::ComputeDequantSwiglu(uint32_t rows, uint32_t n, uint32_t slot)
{
    auto rawAct = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(0) + BRANCH_COUNT * slot * planeBytes_);
    auto rawGate = reinterpret_cast<__ubuf__ int32_t*>(asc_get_phy_buf_addr(0) +
                                                       (BRANCH_COUNT * slot + GATE_BRANCH) * planeBytes_);
    auto actState = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0) + ACT_PLANE * planeBytes_);
    auto gateState = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0) + GATE_PLANE * planeBytes_);

    // Fixpipe packs a tail tile to its aligned width. Partial sums retain the full single-branch tile pitch.
    const uint32_t statePitch = params_.baseN;
    const uint32_t rawPitch = Gemm::CeilAlign(n, INT32_BLOCK_ELEMENTS);
    auto actScale = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0) + PLANE_COUNT * planeBytes_ +
                                                      statePitch * PACKED_SCALE_BYTES_PER_COLUMN);
    auto gateScale = actScale + statePitch;
    auto tokenScale = gateScale + statePitch;
    const uint32_t elementsPerVf = asc::te::get_vf_len() / sizeof(float);
    const uint16_t nLoops = static_cast<uint16_t>(Gemm::CeilDiv(n, elementsPerVf));

    asc_vf_call<DequantSwigluVf<Phase>>(rawAct, rawGate, actState, gateState, actScale, gateScale, tokenScale, rows, n,
                                        rawPitch, statePitch, elementsPerVf, nLoops);
}

template <BlockEpilogueDequantSwiglu::KGroupPhase Phase>
__simd_vf__ inline void BlockEpilogueDequantSwiglu::DequantSwigluVf(__ubuf__ int32_t* rawAct, __ubuf__ int32_t* rawGate,
                                                                    __ubuf__ float* actState, __ubuf__ float* gateState,
                                                                    __ubuf__ float* actScale, __ubuf__ float* gateScale,
                                                                    __ubuf__ float* tokenScale, uint32_t rows,
                                                                    uint32_t n, uint32_t rawPitch, uint32_t statePitch,
                                                                    uint32_t elementsPerVf, uint16_t nLoops)
{
    constexpr bool LOAD_PARTIAL_SUM = Phase == KGroupPhase::MIDDLE || Phase == KGroupPhase::LAST;
    constexpr bool COMPUTE_SWIGLU = Phase == KGroupPhase::SINGLE || Phase == KGroupPhase::LAST;

    AscendC::Reg::RegTensor<float> oneReg;
    if constexpr (COMPUTE_SWIGLU) {
        AscendC::Reg::Duplicate(oneReg, 1.0F);
    }

    for (uint16_t mIdx = 0; mIdx < static_cast<uint16_t>(rows); ++mIdx) {
        AscendC::Reg::RegTensor<float> tokenScaleReg;
        if constexpr (COMPUTE_SWIGLU) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(tokenScaleReg, tokenScale + mIdx);
        }

        uint32_t remaining = n;
        for (uint16_t nIdx = 0; nIdx < nLoops; ++nIdx) {
            const uint32_t blockOffset = nIdx * elementsPerVf;
            const uint32_t rawOffset = mIdx * rawPitch + blockOffset;
            const uint32_t stateOffset = mIdx * statePitch + blockOffset;
            AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remaining);

            AscendC::Reg::RegTensor<int32_t> actIntReg, gateIntReg;
            AscendC::Reg::RegTensor<float> actReg, gateReg, actWeightScaleReg, gateWeightScaleReg;
            AscendC::Reg::LoadAlign(actIntReg, rawAct + rawOffset);
            AscendC::Reg::LoadAlign(gateIntReg, rawGate + rawOffset);
            AscendC::Reg::LoadAlign(actWeightScaleReg, actScale + blockOffset);
            AscendC::Reg::LoadAlign(gateWeightScaleReg, gateScale + blockOffset);
            AscendC::Reg::Cast<float, int32_t, INT32_TO_FP32>(actReg, actIntReg, mask);
            AscendC::Reg::Cast<float, int32_t, INT32_TO_FP32>(gateReg, gateIntReg, mask);
            AscendC::Reg::Mul(actReg, actReg, actWeightScaleReg, mask);
            AscendC::Reg::Mul(gateReg, gateReg, gateWeightScaleReg, mask);

            if constexpr (LOAD_PARTIAL_SUM) {
                AscendC::Reg::RegTensor<float> prevActReg, prevGateReg;
                AscendC::Reg::LoadAlign(prevActReg, actState + stateOffset);
                AscendC::Reg::LoadAlign(prevGateReg, gateState + stateOffset);
                AscendC::Reg::Add(actReg, prevActReg, actReg, mask);
                AscendC::Reg::Add(gateReg, prevGateReg, gateReg, mask);
            }

            if constexpr (COMPUTE_SWIGLU) {
                AscendC::Reg::Mul(actReg, actReg, tokenScaleReg, mask);
                AscendC::Reg::Mul(gateReg, gateReg, tokenScaleReg, mask);
                AscendC::Reg::RegTensor<float> sigmoidReg;
                AscendC::Reg::Muls(sigmoidReg, actReg, -1.0F, mask);
                AscendC::Reg::Exp(sigmoidReg, sigmoidReg, mask);
                AscendC::Reg::Adds(sigmoidReg, sigmoidReg, 1.0F, mask);
                AscendC::Reg::Div<float, &SIGMOID_DIV_MODE>(sigmoidReg, oneReg, sigmoidReg, mask);
                AscendC::Reg::Mul(actReg, actReg, sigmoidReg, mask);
                AscendC::Reg::Mul(gateReg, actReg, gateReg, mask);
            } else {
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(actState + stateOffset, actReg,
                                                                                        mask);
            }
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(gateState + stateOffset, gateReg,
                                                                                    mask);
        }
    }
}

} // namespace Block
} // namespace Epilogue
} // namespace Blaze
