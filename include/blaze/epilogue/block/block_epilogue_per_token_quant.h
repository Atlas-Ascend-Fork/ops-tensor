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
 * \file block_epilogue_per_token_quant.h
 * \brief Complete-row FP32 absmax quantization to INT8 with one FP32 scale per row.
 */

#pragma once

#include "kernel_basic_intf.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "c_api/utils/sys_var.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

class BlockEpiloguePerTokenQuant {
public:
    using InType = float;
    using OutType = int8_t;

    struct Params {
        GM_ADDR sGmAddr{nullptr};
        GM_ADDR yGmAddr{nullptr};
        GM_ADDR yScaleGmAddr{nullptr};
        uint32_t n{0};           //!< Complete row width, a multiple of 32.
        int64_t sRowStride{0};   //!< GM stride in FP32 elements. The UB input pitch is rounded up to 64 elements.
        int64_t yRowStride{0};   //!< INT8 elements in GM.
        uint32_t rowsPerPass{0}; //!< Positive Host upper bound. Init reduces it to fit both UB slots.
    };

    __aicore__ inline void Init(const Params& params);
    __aicore__ inline void operator()(uint64_t rowBegin, uint64_t rowEnd);

private:
    static constexpr uint32_t SLOT_COUNT = 2;
    static constexpr float QUANT_MAX = 127.0F;
    // FP32 bits of 2^-118. At or above this amax, 127 * FLT_MIN / amax < 0.5, so subnormals round to zero.
    static constexpr uint32_t SMALL_ROW_LIMIT_BITS = 0x04800000U;
    static constexpr float NORMALIZATION_LIFT = 0x1p24F;
#ifdef __NPU_ARCH__
    static constexpr AscendC::Reg::DivSpecificMode YSCALE_DIV_MODE{AscendC::Reg::MaskMergeMode::ZEROING, true,
                                                                   AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
    static constexpr AscendC::Reg::CastTrait QUANT_RINT_CAST{
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT};
#endif // __NPU_ARCH__

    __aicore__ inline void UpdateUbLayout(uint32_t vectorBytes);
    __aicore__ inline void LoadInput(uint32_t slot, uint64_t row, uint32_t rows) const;
    __aicore__ inline void StoreOutputs(uint32_t slot, uint64_t row, uint32_t rows) const;
    __aicore__ inline void ComputePerTokenQuant(uint32_t slot, uint32_t rows);
    static __simd_vf__ inline void PerTokenQuantVf(__ubuf__ float* input, uint32_t rows, uint32_t n,
                                                   uint32_t inputPitch, uint32_t elementsPerVf, uint16_t nLoops,
                                                   __ubuf__ int8_t* output, __ubuf__ float* scale);

    Params params_{};
    uint32_t pitch_{0};
    uint32_t rowsPerPass_{0};
    uint32_t slotBytes_{0};
    uint32_t outOffset_{0};
    uint32_t scaleOffset_{0};
};

__aicore__ inline void BlockEpiloguePerTokenQuant::Init(const Params& params)
{
    constexpr uint32_t vectorBytes = static_cast<uint32_t>(asc::te::get_vf_len());
    constexpr uint32_t vectorFloats = vectorBytes / sizeof(float);

    params_ = params;
    pitch_ = Gemm::CeilAlign(params.n, vectorFloats);
    rowsPerPass_ = params.rowsPerPass;
    UpdateUbLayout(vectorBytes);

    while (rowsPerPass_ > 1 && SLOT_COUNT * slotBytes_ + vectorBytes > AscendC::TOTAL_UB_SIZE) {
        --rowsPerPass_;
        UpdateUbLayout(vectorBytes);
    }
}

__aicore__ inline void BlockEpiloguePerTokenQuant::operator()(uint64_t rowBegin, uint64_t rowEnd)
{
    const uint64_t rowCount = rowEnd - rowBegin;
    const uint64_t totalPasses = rowCount / rowsPerPass_ + (rowCount % rowsPerPass_ != 0);

    for (uint64_t p = 0; p < totalPasses && p < SLOT_COUNT; ++p) {
        const uint32_t slot = static_cast<uint32_t>(p % SLOT_COUNT);
        const uint64_t row = rowBegin + p * rowsPerPass_;
        const uint32_t rows = static_cast<uint32_t>(Gemm::Min(rowEnd - row, uint64_t{rowsPerPass_}));
        LoadInput(slot, row, rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
    }

    for (uint64_t p = 0; p < totalPasses; ++p) {
        const uint32_t slot = static_cast<uint32_t>(p % SLOT_COUNT);
        const uint64_t row = rowBegin + p * rowsPerPass_;
        const uint32_t rows = static_cast<uint32_t>(Gemm::Min(rowEnd - row, uint64_t{rowsPerPass_}));

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
        if (p >= SLOT_COUNT) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot);
        }
        ComputePerTokenQuant(slot, rows);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
        StoreOutputs(slot, row, rows);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(slot);

        if (p + SLOT_COUNT < totalPasses) {
            // MTE2 can refill the input region while MTE3 drains the output region of the same slot.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
            const uint64_t nextRow = rowBegin + (p + SLOT_COUNT) * rowsPerPass_;
            const uint32_t nextRows = static_cast<uint32_t>(Gemm::Min(rowEnd - nextRow, uint64_t{rowsPerPass_}));
            LoadInput(slot, nextRow, nextRows);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
        }
    }

    const uint64_t drainStart = totalPasses > SLOT_COUNT ? totalPasses - SLOT_COUNT : 0;
    for (uint64_t s = drainStart; s < totalPasses; ++s) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(s % SLOT_COUNT);
    }
}

__aicore__ inline void BlockEpiloguePerTokenQuant::UpdateUbLayout(uint32_t vectorBytes)
{
    outOffset_ = Gemm::CeilAlign(rowsPerPass_ * pitch_ * uint32_t{sizeof(float)}, vectorBytes);
    scaleOffset_ = outOffset_ + Gemm::CeilAlign(rowsPerPass_ * params_.n, vectorBytes);
    slotBytes_ = scaleOffset_ + Gemm::CeilAlign(rowsPerPass_ * uint32_t{sizeof(float)}, vectorBytes);
}

__aicore__ inline void BlockEpiloguePerTokenQuant::LoadInput(uint32_t slot, uint64_t row, uint32_t rows) const
{
    const auto inputGm = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ float*>(params_.sGmAddr) +
                                                     row * params_.sRowStride),
        Gemm::MakeNDExtLayout<float>(rows, params_.n, params_.sRowStride));
    const auto inputUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, float>(slot * slotBytes_),
                                              Gemm::MakeNDExtLayout<float>(rows, params_.n, pitch_));
    asc::te::copy(inputUb, inputGm);
}

__aicore__ inline void BlockEpiloguePerTokenQuant::StoreOutputs(uint32_t slot, uint64_t row, uint32_t rows) const
{
    const auto outputUb = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, int8_t>(slot * slotBytes_ + outOffset_),
        Gemm::MakeNDExtLayout<int8_t>(rows, params_.n, params_.n));
    const auto outputGm = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ int8_t*>(params_.yGmAddr) +
                                                     row * params_.yRowStride),
        Gemm::MakeNDExtLayout<int8_t>(rows, params_.n, params_.yRowStride));
    asc::te::copy(outputGm, outputUb);

    const auto scaleLayout = asc::te::make_layout(asc::te::make_shape(rows), asc::te::make_stride(int64_t{1}));
    const auto scaleUb = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, float>(slot * slotBytes_ + scaleOffset_), scaleLayout);
    const auto scaleGm = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ float*>(params_.yScaleGmAddr) + row),
        scaleLayout);
    asc::te::copy(scaleGm, scaleUb);
}

__aicore__ inline void BlockEpiloguePerTokenQuant::ComputePerTokenQuant(uint32_t slot, uint32_t rows)
{
    __ubuf__ float* input = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0) + slot * slotBytes_);
    __ubuf__ int8_t* output = reinterpret_cast<__ubuf__ int8_t*>(asc_get_phy_buf_addr(0) + slot * slotBytes_ +
                                                                 outOffset_);
    __ubuf__ float* scale = reinterpret_cast<__ubuf__ float*>(asc_get_phy_buf_addr(0) + slot * slotBytes_ +
                                                              scaleOffset_);

    const uint32_t inputPitch = pitch_;
    const uint32_t n = params_.n;
    const uint32_t elementsPerVf = asc::te::get_vf_len() / sizeof(float);
    const uint16_t nLoops = static_cast<uint16_t>(Gemm::CeilDiv(n, elementsPerVf));

    asc_vf_call<PerTokenQuantVf>(input, rows, n, inputPitch, elementsPerVf, nLoops, output, scale);
}

__simd_vf__ inline void BlockEpiloguePerTokenQuant::PerTokenQuantVf(__ubuf__ float* input, uint32_t rows, uint32_t n,
                                                                    uint32_t inputPitch, uint32_t elementsPerVf,
                                                                    uint16_t nLoops, __ubuf__ int8_t* output,
                                                                    __ubuf__ float* scale)
{
    AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<float> rangeReg;
    AscendC::Reg::Duplicate(rangeReg, QUANT_MAX, fullMask);
    AscendC::Reg::MaskReg oneMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    __ubuf__ float* rowScale = scale;
    AscendC::Reg::UnalignRegForStore scaleStoreReg;

    for (uint16_t mIdx = 0; mIdx < static_cast<uint16_t>(rows); ++mIdx) {
        AscendC::Reg::RegTensor<float> partialMaxReg;
        AscendC::Reg::Duplicate(partialMaxReg, 0.0F, fullMask);
        uint32_t reduceRemaining = n;
        for (uint16_t nIdx = 0; nIdx < nLoops; ++nIdx) {
            const uint32_t blockOffset = nIdx * elementsPerVf;
            AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(reduceRemaining);
            AscendC::Reg::RegTensor<float> inputReg;
            AscendC::Reg::LoadAlign(inputReg, input + mIdx * inputPitch + blockOffset);
            AscendC::Reg::RegTensor<float> absoluteReg;
            AscendC::Reg::Abs(absoluteReg, inputReg, mask);
            AscendC::Reg::Max(partialMaxReg, partialMaxReg, absoluteReg, fullMask);
        }

        AscendC::Reg::RegTensor<float> reducedReg;
        AscendC::Reg::ReduceMax(reducedReg, partialMaxReg, fullMask);
        AscendC::Reg::RegTensor<float> rowAbsMaxReg;
        AscendC::Reg::Duplicate(rowAbsMaxReg, reducedReg, fullMask);

        AscendC::Reg::MaskReg zeroMask;
        // For nonnegative amax, unsigned bit comparisons distinguish true zero and order subnormals.
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::EQ>(
            zeroMask, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(rowAbsMaxReg), uint32_t{0}, fullMask);
        AscendC::Reg::RegTensor<float> denominatorReg;
        AscendC::Reg::Duplicate(denominatorReg, 1.0F, fullMask);
        AscendC::Reg::Select(denominatorReg, denominatorReg, rowAbsMaxReg, zeroMask);

        AscendC::Reg::RegTensor<float> quantScaleReg;
        // The exported scale can round to zero for a nonzero row. Normalize Y using the original amax.
        AscendC::Reg::Div<float, &YSCALE_DIV_MODE>(quantScaleReg, rowAbsMaxReg, rangeReg, oneMask);
        AscendC::Reg::StoreUnAlign<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(rowScale, quantScaleReg,
                                                                                       scaleStoreReg, 1);

        AscendC::Reg::MaskReg smallRowMask;
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::LT>(
            smallRowMask, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(rowAbsMaxReg), SMALL_ROW_LIMIT_BITS,
            fullMask);
        AscendC::Reg::RegTensor<float> liftReg, oneReg;
        AscendC::Reg::Duplicate(liftReg, NORMALIZATION_LIFT, fullMask);
        AscendC::Reg::Duplicate(oneReg, 1.0F, fullMask);
        // For small rows, multiplying both operands by 2^24 normalizes subnormals and preserves input / amax.
        AscendC::Reg::Select(liftReg, liftReg, oneReg, smallRowMask);
        AscendC::Reg::Mul(denominatorReg, denominatorReg, liftReg, fullMask);

        uint32_t quantRemaining = n;
        for (uint16_t nIdx = 0; nIdx < nLoops; ++nIdx) {
            const uint32_t blockOffset = nIdx * elementsPerVf;
            AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(quantRemaining);
            AscendC::Reg::RegTensor<float> inputReg;
            AscendC::Reg::LoadAlign(inputReg, input + mIdx * inputPitch + blockOffset);
            AscendC::Reg::RegTensor<float> normalizedReg;
            AscendC::Reg::Mul(inputReg, inputReg, liftReg, mask);
            AscendC::Reg::Div(normalizedReg, inputReg, denominatorReg, mask);
            AscendC::Reg::Mul(normalizedReg, normalizedReg, rangeReg, mask);

            AscendC::Reg::RegTensor<half> roundedHalfReg;
            AscendC::Reg::Cast<half, float, QUANT_RINT_CAST>(roundedHalfReg, normalizedReg, mask);
            AscendC::Reg::RegTensor<int8_t> quantizedReg;
            AscendC::Reg::Cast<int8_t, half, QUANT_RINT_CAST>(quantizedReg, roundedHalfReg, mask);
            AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(output + mIdx * n + blockOffset,
                                                                                      quantizedReg, mask);
        }
    }
    AscendC::Reg::StoreUnAlignPost(rowScale, scaleStoreReg, 0);
}

} // namespace Block
} // namespace Epilogue
} // namespace Blaze
