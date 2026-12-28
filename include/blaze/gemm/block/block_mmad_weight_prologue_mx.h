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
 * \file block_mmad_weight_prologue_mx.h
 * \brief AIC-side block MMAD for weight-only MX matmul.
 */
#pragma once

#include "blaze/gemm/block/block_mmad_decl.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/gemm/tile/tile_trait.h"
#include "blaze/gemm/utils/buffer_manager.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {

namespace Block {
namespace Detail {

// Shared physical L1 partition for the producer and both consumers.
struct MxWeightQuantGmmL1Layout {
    static constexpr uint64_t KIB = 1024UL;
    static constexpr uint64_t SCALE_AL1_OFFSET = 64UL * KIB;
    static constexpr uint64_t SCALE_BL1_OFFSET = 96UL * KIB;
    static constexpr uint64_t A_L1_OFFSET = 128UL * KIB;
    static constexpr uint64_t L1_BUF_OFFSET = 384UL * KIB;
    static constexpr uint64_t A_L1_BUF_OFFSET = 128UL * KIB;
    static constexpr uint64_t A_L1_SINGLE_BUF_SIZE = 128UL * KIB;
    static constexpr uint64_t B_L1_SINGLE_BUF_SIZE = 64UL * KIB;
    static constexpr uint64_t BIAS_L1_SINGLE_BUF_SIZE = 4UL * KIB;
    static constexpr uint64_t WEIGHT_OFFSETS[DOUBLE_BUFFER_COUNT] = {0, L1_BUF_OFFSET};
    static constexpr uint64_t BIAS_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {64 * KIB, 380 * KIB};
    static constexpr uint64_t SCALE_B_OFFSETS[DOUBLE_BUFFER_COUNT] = {SCALE_BL1_OFFSET,
                                                                      SCALE_BL1_OFFSET + L1_BUF_OFFSET};
    static constexpr uint64_t SCALE_K_WINDOW = 4096UL;
};

template <class DispatchPolicy, class AType, class BiasType>
struct MxWeightPipelineConfig {
    static constexpr uint32_t MODE = DispatchPolicy::MODE;
    static constexpr uint64_t DEFAULT_SCALE_WINDOW_K = MX_WEIGHT_DEFAULT_SCALE_WINDOW_K;
    static constexpr uint64_t QUAD_SCALE_WINDOW_K = MX_WEIGHT_QUAD_SCALE_WINDOW_K;
    static constexpr uint64_t WEIGHT_STAGES = DispatchPolicy::WEIGHT_STAGES;
    static constexpr uint64_t SCALE_STAGES = DispatchPolicy::SCALE_STAGES;
    static constexpr uint64_t SCALE_WINDOW_K = DispatchPolicy::SCALE_WINDOW_K;
    static constexpr uint16_t READY_FLAG = 0;
    static constexpr uint16_t FREE_FLAG = 1;
    __aicore__ static constexpr uint64_t WeightStages(bool hasBias)
    {
        return hasBias ? DOUBLE_BUFFER_COUNT : WEIGHT_STAGES;
    }
    __aicore__ static constexpr uint64_t ScaleWindow(bool hasBias)
    {
        return hasBias ? DEFAULT_SCALE_WINDOW_K : SCALE_WINDOW_K;
    }
    __aicore__ static constexpr uint64_t CreditLimit(uint64_t k, uint64_t kb, bool hasBias)
    {
        if (k == 0 || kb == 0)
            return 0;
        const uint64_t window = ScaleWindow(hasBias);
        const uint64_t tail = k % window;
        const uint64_t shortest = tail == 0 ? window : tail;
        const uint64_t scaleCredits = (hasBias ? DOUBLE_BUFFER_COUNT : SCALE_STAGES) * ((shortest + kb - 1) / kb);
        const uint64_t weightCredits = WeightStages(hasBias);
        return scaleCredits < weightCredits ? scaleCredits : weightCredits;
    }
    static constexpr uint64_t QUAD_B_STRIDE = 65536UL;
    static constexpr uint64_t QUAD_A_BASE = 311296UL;
    static constexpr uint64_t QUAD_A_STRIDE = 106496UL;
    static constexpr uint64_t QUAD_SCALE_A_BASE = 262144UL;
    static constexpr uint64_t QUAD_SCALE_B_BASE = 278528UL;
    static constexpr uint64_t QUAD_SCALE_STRIDE = 8192UL;
    static constexpr uint64_t KB = 1024UL;
    static constexpr uint64_t BIAS_L1_BYTES = 4UL * KB;
    static constexpr uint64_t DOUBLE_A_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {128UL * KB, 256UL * KB};
    static constexpr uint64_t DOUBLE_B_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {0UL, 384UL * KB};
    static constexpr uint64_t DOUBLE_SCALE_A_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {64UL * KB, 448UL * KB};
    static constexpr uint64_t DOUBLE_SCALE_B_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {96UL * KB, 480UL * KB};
    static constexpr uint64_t DOUBLE_BIAS_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {64UL * KB, 380UL * KB};
    static constexpr uint64_t TRIPLE_A_L1_OFFSETS[TRIPLE_BUFFER_COUNT] = {0UL, 256UL * KB, 192UL * KB};
    static constexpr uint64_t TRIPLE_B_L1_OFFSETS[TRIPLE_BUFFER_COUNT] = {64UL * KB, 320UL * KB, 448UL * KB};
    static constexpr uint64_t TRIPLE_SCALE_A_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {128UL * KB, 384UL * KB};
    static constexpr uint64_t TRIPLE_SCALE_B_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {160UL * KB, 416UL * KB};

    struct Consumer {
        static constexpr uint64_t L1_M = 256UL;
        static constexpr uint64_t L1_N = 256UL;
    };
};

// No runtime state: each BlockMmad owns its storage and pipeline synchronization.
template <class ATypeTuple_, class BTypeTuple_, class BiasType_>
class WeightPrologueMxBlockCommon {
protected:
    using AType = typename AscendC::Std::tuple_element<0, ATypeTuple_>::type;
    using ScaleAType = typename AscendC::Std::tuple_element<1, ATypeTuple_>::type;
    using ScaleBType = typename AscendC::Std::tuple_element<1, BTypeTuple_>::type;
    using ConvertedBType = AType;
    using BiasType = BiasType_;
    static constexpr uint64_t MX_GROUP_SIZE = MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE;
    static constexpr uint64_t MX_L0_SCALE_ADDRESS_SHIFT = 4UL;

    class L1Storage {
    public:
        __aicore__ inline L1Storage() = default;

        __aicore__ inline L1Storage(uint64_t baseM, uint64_t baseN, uint64_t kL1Size, uint64_t scaleKL1Size,
                                    uint64_t bufferNum, bool hasBias, uint64_t aBytes = 0, uint64_t bBytes = 0)
        {
            Init(baseM, baseN, kL1Size, scaleKL1Size, bufferNum, hasBias, aBytes, bBytes);
        }

        __aicore__ inline void Init(uint64_t baseM, uint64_t baseN, uint64_t kL1Size, uint64_t scaleKL1Size,
                                    uint64_t bufferNum, bool hasBias, uint64_t aBytes = 0, uint64_t bBytes = 0)
        {
            bufferNum_ = bufferNum;
            buffersPerHalf_ = bufferNum / DOUBLE_BUFFER_COUNT;
            kL1SizeAligned_ = Align64(kL1Size);
            weightBufferSize_ = bBytes != 0 ? bBytes : baseN * kL1SizeAligned_ * sizeof(ConvertedBType);
            biasBufferSize_ = hasBias ? Align16(baseN) * sizeof(BiasType) : 0UL;

            constexpr uint64_t HALF_L1_SIZE = AscendC::TOTAL_L1_SIZE / DOUBLE_BUFFER_COUNT;
            for (uint16_t bufferId = 0; bufferId < bufferNum_; ++bufferId) {
                uint64_t halfOffset = (bufferId & 1U) * HALF_L1_SIZE;
                uint64_t slotInHalf = bufferId >> 1U;
                weightOffsets_[bufferId] = halfOffset + slotInHalf * weightBufferSize_;
                biasOffsets_[bufferId] = halfOffset + buffersPerHalf_ * weightBufferSize_ +
                                         slotInHalf * biasBufferSize_;
            }
            uint64_t buffersPerHalf = buffersPerHalf_;
            uint64_t aBufferSize = aBytes != 0 ? aBytes : baseM * Align64(kL1Size) * sizeof(AType);
            uint64_t scaleBBufferSize = baseN * Align64(scaleKL1Size) / MX_GROUP_SIZE * sizeof(ScaleBType);

            for (uint16_t bufferId = 0; bufferId < bufferNum; ++bufferId) {
                uint64_t halfOffset = (bufferId & 1U) * HALF_L1_SIZE;
                uint64_t slotInHalf = bufferId >> 1U;
                aOffsets_[bufferId] = halfOffset + buffersPerHalf * (weightBufferSize_ + biasBufferSize_) +
                                      slotInHalf * aBufferSize;
            }
            for (uint16_t bufferId = 0; bufferId < DOUBLE_BUFFER_COUNT; ++bufferId) {
                uint64_t halfOffset = (bufferId & 1U) * HALF_L1_SIZE;
                scaleBOffsets_[bufferId] = halfOffset +
                                           buffersPerHalf * (weightBufferSize_ + biasBufferSize_ + aBufferSize);
                scaleAOffsets_[bufferId] = scaleBOffsets_[bufferId] + scaleBBufferSize;
            }
        }

        __aicore__ inline auto MakeWeightTensor(uint64_t bufferId, uint64_t nOffset, uint64_t kOffset, uint64_t nStride,
                                                int64_t nSize, int64_t kSize) const
        {
            auto fullLayout = asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                                                         AscendC::Std::Int<asc::te::c0_element<ConvertedBType>>>(
                static_cast<int64_t>(kL1SizeAligned_), static_cast<int64_t>(nStride));
            auto fullTensor = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, ConvertedBType>(weightOffsets_[bufferId]), fullLayout);
            return fullTensor.slice(asc::te::make_coord(static_cast<int64_t>(kOffset), static_cast<int64_t>(nOffset)),
                                    asc::te::make_shape(kSize, nSize));
        }

        __aicore__ inline auto MakeATensor(uint64_t bufferId, int64_t mSize, int64_t kSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::nz_layout_ptn,
                                                     AscendC::Std::Int<asc::te::c0_element<AType>>>(mSize, kSize);
            return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(aOffsets_[bufferId]),
                                        layout);
        }

        __aicore__ inline auto MakeScaleATensor(uint64_t bufferId, int64_t mSize, int64_t scaleSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::zz_layout_ptn, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(
                mSize, scaleSize);
            return asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(scaleAOffsets_[bufferId]), layout);
        }

        __aicore__ inline auto MakeScaleBTensor(uint64_t bufferId, int64_t scaleSize, int64_t nSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::nn_layout_ptn, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(
                scaleSize, nSize);
            return asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, ScaleBType>(scaleBOffsets_[bufferId]), layout);
        }

        __aicore__ inline auto MakeBiasTensor(uint64_t bufferId, int64_t nSize) const
        {
            auto layout = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(
                static_cast<int64_t>(1), static_cast<int64_t>(Align16(static_cast<uint64_t>(nSize))));
            return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, BiasType>(biasOffsets_[bufferId]),
                                        layout);
        }

        template <class Params>
        __aicore__ inline void SetOffsets(const Params& params)
        {
            for (uint64_t i = 0; i < params.l1BufferNum; ++i) {
                weightOffsets_[i] = params.weightOffsets[i];
                biasOffsets_[i] = params.biasOffsets[i];
                aOffsets_[i] = params.aOffsets[i];
            }
            for (uint64_t i = 0; i < DOUBLE_BUFFER_COUNT; ++i) {
                scaleAOffsets_[i] = params.scaleAOffsets[i];
                scaleBOffsets_[i] = params.scaleBOffsets[i];
            }
        }

        __aicore__ inline void SetKSize(uint64_t k) { kL1SizeAligned_ = Align64(k); }

        __aicore__ inline uint64_t AOffset(uint64_t bufferId) const { return aOffsets_[bufferId]; }

        __aicore__ inline uint64_t ScaleAOffset(uint64_t bufferId) const { return scaleAOffsets_[bufferId]; }

        __aicore__ inline uint64_t ScaleBOffset(uint64_t bufferId) const { return scaleBOffsets_[bufferId]; }

    private:
        uint64_t weightOffsets_[QUADRUPLE_BUFFER_COUNT] = {0UL};
        uint64_t biasOffsets_[QUADRUPLE_BUFFER_COUNT] = {0UL};
        uint64_t kL1SizeAligned_{0};
        uint64_t weightBufferSize_{0};
        uint64_t biasBufferSize_{0};
        uint64_t bufferNum_{0};
        uint64_t buffersPerHalf_{0};
        uint64_t aOffsets_[QUADRUPLE_BUFFER_COUNT] = {0UL};
        uint64_t scaleAOffsets_[DOUBLE_BUFFER_COUNT] = {0UL};
        uint64_t scaleBOffsets_[DOUBLE_BUFFER_COUNT] = {0UL};
    };

    template <typename Scale, bool OperandB, typename Tensor>
    __aicore__ static inline void CopyMxScaleToL0(const Tensor& source, uint64_t l0Offset, uint64_t rows,
                                                  uint64_t columns, uint64_t rowOffset, uint64_t columnOffset)
    {
        using Layout = AscendC::Std::conditional_t<OperandB, asc::te::nn_layout_ptn, asc::te::zz_layout_ptn>;
        using Location = AscendC::Std::conditional_t<OperandB, asc::te::location::l0scaleb,
                                                     asc::te::location::l0scalea>;
        auto layout = asc::te::make_frame_layout<Layout, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(rows, columns);
        auto destination = asc::te::make_tensor(
            asc::te::make_mem_ptr<Location, Scale>(l0Offset >> MX_L0_SCALE_ADDRESS_SHIFT), layout);
        asc::te::copy(
            asc::te::make_copy(
                AscendC::Std::conditional_t<OperandB, asc::te::copy_l1_to_l0scaleb, asc::te::copy_l1_to_l0scalea>{}),
            destination,
            source.slice(asc::te::make_coord(static_cast<int64_t>(rowOffset), static_cast<int64_t>(columnOffset)),
                         asc::te::make_shape(static_cast<int64_t>(rows), static_cast<int64_t>(columns))));
    }
};
} // namespace Detail
} // namespace Block
} // namespace Gemm
} // namespace Blaze

namespace Blaze {
namespace Gemm {

namespace Block {

#if defined(__NPU_ARCH__) || defined(ASCENDC_CPU_DEBUG)
using AscendC::HardEvent;
using AscendC::SetFlag;
using AscendC::TEventID;
using AscendC::WaitFlag;

static constexpr uint64_t WQGMM_MX_GROUP_SIZE = MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE;
static constexpr uint64_t WQGMM_MX_SYNC_MODE = Sync::SYNC_MODE_INTRA;
static constexpr uint64_t WQGMM_MX_FLAG_ID_MAX = Sync::MIX_FLAG_ID_MAX;

template <class ScheduleType_, WeightPrologueMxKSchedule KSchedule_, WeightPrologueMxScaleBSource ScaleBSource_,
          WeightPrologueMxOutput Output_, bool SingleAiv_, class ATypeTuple_, class LayoutATuple_, class BTypeTuple_,
          class LayoutBTuple_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_>
class BlockMmad<WeightQuantMxPolicy<ScheduleType_, KSchedule_, ScaleBSource_, Output_, SingleAiv_>, ATypeTuple_,
                LayoutATuple_, BTypeTuple_, LayoutBTuple_, CType_, LayoutC_, BiasType_, LayoutBias_>
    : private Detail::WeightPrologueMxBlockCommon<ATypeTuple_, BTypeTuple_, BiasType_> {
    using Common = Detail::WeightPrologueMxBlockCommon<ATypeTuple_, BTypeTuple_, BiasType_>;

public:
    using L1Storage = typename Common::L1Storage;
    static_assert(AscendC::Std::tuple_size_v<ATypeTuple_> == 2, "A type tuple must contain A and ScaleA");
    static_assert(AscendC::Std::tuple_size_v<LayoutATuple_> == 2, "A layout tuple must contain A and ScaleA");
    static_assert(AscendC::Std::tuple_size_v<BTypeTuple_> == 2, "B type tuple must contain B and ScaleB");
    static_assert(AscendC::Std::tuple_size_v<LayoutBTuple_> == 2, "B layout tuple must contain B and ScaleB");
    using AType = typename AscendC::Std::tuple_element<0, ATypeTuple_>::type;
    using ScaleAType = typename AscendC::Std::tuple_element<1, ATypeTuple_>::type;
    using BType = typename AscendC::Std::tuple_element<0, BTypeTuple_>::type;
    using ScaleBType = typename AscendC::Std::tuple_element<1, BTypeTuple_>::type;
    using CType = CType_;
    using ConvertedBType = AType;
    using BiasType = BiasType_;

    using LayoutA = typename AscendC::Std::tuple_element<0, LayoutATuple_>::type;
    using LayoutScaleA = typename AscendC::Std::tuple_element<1, LayoutATuple_>::type;
    using LayoutB = typename AscendC::Std::tuple_element<0, LayoutBTuple_>::type;
    using LayoutScaleB = typename AscendC::Std::tuple_element<1, LayoutBTuple_>::type;
    using LayoutC = LayoutC_;
    using LayoutBias = LayoutBias_;
    using DispatchPolicy = WeightQuantMxPolicy<ScheduleType_, KSchedule_, ScaleBSource_, Output_, SingleAiv_>;
    static constexpr bool DEFERRED_UB = Output_ == WeightPrologueMxOutput::DEFERRED_UB;
    static constexpr bool IS_MATMUL = AscendC::Std::is_same_v<DispatchPolicy, MatmulWithWeightQuantMx>;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using L1TileShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using L0TileShape = asc::te::shape<int64_t, int64_t, int64_t>;
    static constexpr uint32_t SCALE_K_INDEX = 3U;

    static_assert(IsFp4<BType>(), "Weight Quant MX expects packed FP4 B");
    static_assert(sizeof(AType) == 1, "Weight Quant MX expects 8-bit A");
    static_assert(IsTrans<LayoutB>::value, "Weight Quant MX expects a transposed B layout");
    static_assert(AscendC::Std::is_same_v<ScaleAType, AscendC::fp8_e8m0_t> &&
                      AscendC::Std::is_same_v<ScaleBType, AscendC::fp8_e8m0_t>,
                  "Weight Quant MX expects E8M0 scales");

    // Accept only the paired kernel/prologue scheduling and output policies.
    static_assert(AscendC::Std::is_same_v<DispatchPolicy, MatmulWithWeightQuantMx> ||
                      AscendC::Std::is_same_v<DispatchPolicy, GroupedMatmulWithWeightQuantMx> ||
                      AscendC::Std::is_same_v<DispatchPolicy, GroupedMatmulWithWeightQuantMxSingleAiv> ||
                      AscendC::Std::is_same_v<DispatchPolicy, GroupedMatmulSwigluWithWeightQuantMx> ||
                      AscendC::Std::is_same_v<DispatchPolicy, GroupedMatmulFinalizeRoutingWithWeightQuantMx>,
                  "MX weight prologue requires a paired QBMM, GMM or deferred-UB scheduling policy");

    struct MatmulParams {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR scaleAGmAddr{nullptr};
        GM_ADDR scaleBGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        L1TileShape l1TileShape{};
        L0TileShape l0TileShape{};
        uint64_t l1BufferNum{0};
        bool hasBias{false};
        uint64_t ubBufferNum{0};
    };

    struct GroupedMatmulParams {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR scaleAGmAddr{nullptr};
        GM_ADDR scaleBGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        L1TileShape l1TileShape{};
        L0TileShape l0TileShape{};
        uint64_t l1BufferNum{0};
        bool hasBias{false};
        uint64_t aBufferBytes{0};
        uint64_t bBufferBytes{0};
        GM_ADDR biasGmAddr{nullptr};
        bool explicitL1Offsets{false};
        uint64_t weightOffsets[QUADRUPLE_BUFFER_COUNT]{};
        uint64_t biasOffsets[QUADRUPLE_BUFFER_COUNT]{};
        uint64_t aOffsets[QUADRUPLE_BUFFER_COUNT]{};
        uint64_t scaleAOffsets[DOUBLE_BUFFER_COUNT]{};
        uint64_t scaleBOffsets[DOUBLE_BUFFER_COUNT]{};
        uint16_t readyFlag{6};
        uint16_t freeFlag{8};
        bool seedWeightCredits{true};
    };

    using Params = AscendC::Std::conditional_t<AscendC::Std::is_same_v<DispatchPolicy, MatmulWithWeightQuantMx>,
                                               MatmulParams, GroupedMatmulParams>;

    __aicore__ inline BlockMmad(const GroupedMatmulParams& params) { Init(params); }

    __aicore__ inline BlockMmad(const MatmulParams& params)
        : params_(params),
          l1Storage_(static_cast<uint64_t>(asc::te::get<MNK_M>(params.l1TileShape)),
                     static_cast<uint64_t>(asc::te::get<MNK_N>(params.l1TileShape)),
                     static_cast<uint64_t>(asc::te::get<MNK_K>(params.l1TileShape)),
                     static_cast<uint64_t>(asc::te::get<SCALE_K_INDEX>(params.l1TileShape)), params.l1BufferNum,
                     params.hasBias)
    {
        InitBufferSlots();
        for (uint16_t index = 0; index < params.l1BufferNum; ++index) {
            ReleaseWeightBufferToVector(index);
        }
        AscendC::SetMMLayoutTransform(true);
    }

    __aicore__ inline ~BlockMmad()
    {
        if constexpr (DEFERRED_UB) {
            for (uint64_t i = 0; i < DOUBLE_BUFFER_COUNT; i++) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + i);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + i);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
            }

        } else {
            AscendC::SetMMLayoutTransform(false);
        }
    }

    template <typename TensorA_, typename TensorScaleA_, typename TensorScaleB_, typename TensorC_>
    __aicore__ inline void operator()(const TensorA_& tensorA, const TensorScaleA_& tensorScaleA,
                                      const TensorScaleB_& tensorScaleB, const TensorC_& tensorC)
    {
        static_assert(DispatchPolicy::K_SCHEDULE == WeightPrologueMxKSchedule::FIXED,
                      "Dynamic K blocking must be supplied by the GMM kernel");
        InitBlockShape(tensorA, tensorC);
        ProcessBlock(tensorA, tensorScaleA, tensorScaleB, tensorC);
    }

    // Internal GMM interface: K blocking is supplied by the paired kernel's CalcDynamicKBlock.
    // Requires nonzero ka/kb/k0, ka divisible by kb, kb divisible by k0, and k0 aligned to 64.
    // kb must divide the Scale K window; ka need not divide it. Aligned operand sizes must fit
    // the configured A/B L1 slots and each L0 ping/pong slot. See the API for capacity formulas.
    template <typename TensorA_, typename TensorScaleA_, typename TensorScaleB_, typename TensorC_>
    __aicore__ inline void operator()(const TensorA_& tensorA, const TensorScaleA_& tensorScaleA,
                                      const TensorScaleB_& tensorScaleB, const TensorC_& tensorC, uint64_t kaL1Size,
                                      uint64_t kbL1Size, uint64_t l0KSize)
    {
        static_assert(DispatchPolicy::K_SCHEDULE == WeightPrologueMxKSchedule::DYNAMIC,
                      "Fixed K blocking comes from the QBMM tiling parameters");
        kAL1Size_ = kaL1Size;
        kL1Size_ = kbL1Size;
        kL0Size_ = l0KSize;
        l1Storage_.SetKSize(kL1Size_);
        InitBlockShape(tensorA, tensorC);
        ProcessBlock(tensorA, tensorScaleA, tensorScaleB, tensorC);
    }

    static constexpr uint64_t MX_GROUP_SIZE = MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE;

    __aicore__ inline static uint64_t NextBufferId(uint64_t bufferId, uint64_t bufferNum)
    {
        return bufferId + 1U == bufferNum ? 0U : bufferId + 1U;
    }

    struct SyncProtocol {
        static constexpr uint16_t MODE = Sync::SYNC_MODE_INTRA;
        static constexpr uint16_t AIV_READY_FLAG = 6U;
        static constexpr uint16_t AIC_FREE_FLAG = 8U;
        static constexpr uint16_t FLAG_ID_MAX = Sync::MIX_FLAG_ID_MAX;
    };

private:
    /*!
     * \brief Select MX weight-prologue K blocking without changing the caller's capacity model.
     */
    template <typename ElementType, uint64_t FullWidth = 0>
    __aicore__ static inline void CalcWeightQuantMxKBlock(uint64_t rows, uint64_t columns, uint64_t modelBytes,
                                                          uint64_t actualBytes, uint64_t reuseFactor, uint64_t& ka,
                                                          uint64_t& kb, uint64_t& k0)
    {
        constexpr uint64_t LARGE_K = 512UL;
        constexpr uint64_t MEDIUM_K = 256UL;
        constexpr uint64_t SMALL_K = 128UL;
        constexpr uint64_t SMALL_TILE_LIMIT = 128UL;
        if (rows == 0 || reuseFactor == 0) {
            ka = 0;
            kb = 0;
            k0 = SMALL_K;
            return;
        }
        const uint64_t mThreshold = modelBytes / sizeof(ElementType) / LARGE_K / BLOCK_CUBE * BLOCK_CUBE;
        kb = rows <= mThreshold && columns <= SMALL_TILE_LIMIT ? LARGE_K : MEDIUM_K;
        const uint64_t alignedRows = CeilAlign(rows, static_cast<uint64_t>(BLOCK_CUBE));
        if constexpr (FullWidth != 0) {
            reuseFactor = alignedRows >= FullWidth / reuseFactor && columns == FullWidth ? 1 : reuseFactor;
        }
        uint64_t depth = CeilDiv(columns, alignedRows * reuseFactor);
        depth = depth == 0 ? 1 : depth;
        const uint64_t modelDepth = (modelBytes / sizeof(ElementType)) / (alignedRows * kb);
        const uint64_t actualDepth = (actualBytes / sizeof(ElementType)) / (alignedRows * kb);
        uint64_t maxDepth = modelDepth < actualDepth ? modelDepth : actualDepth;
        maxDepth = maxDepth == 0 ? 1 : maxDepth;
        depth = depth < maxDepth ? depth : maxDepth;
        ka = depth * kb;
        k0 = rows <= SMALL_TILE_LIMIT && columns <= SMALL_TILE_LIMIT ? MEDIUM_K : SMALL_K;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
        // Each L0A/L0B ping-pong slot is half of TOTAL_L0A_SIZE (32 KiB). Rows larger than 256
        // (used by the A8W4 M=512 tile) need a 64-K L0 slice so one A operand stays in one slot.
        if (alignedRows * k0 > AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT ||
            columns * k0 > AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT) {
            k0 = SMALL_K / DOUBLE_BUFFER_COUNT;
        }
#endif
    }

    /*!
     * \brief Shared MX operand operations; buffer ownership and fences belong to the caller.
     */

    template <typename Index = int64_t, typename SourceA, typename SourceB, typename DestinationA,
              typename DestinationB>
    __aicore__ static inline void CopyMxScalesToL1(const SourceA& a, const SourceB& b, const DestinationA& outA,
                                                   const DestinationB& outB, uint64_t rows, uint64_t columns,
                                                   uint64_t kOffset, uint64_t kColumns, uint64_t nOffset = 0)
    {
        constexpr uint64_t HALF_COUNT = 2UL;
        auto copy = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        asc::te::copy(copy, outA,
                      a.slice(asc::te::make_coord(0, static_cast<Index>(kOffset)),
                              asc::te::make_shape(static_cast<Index>(rows), static_cast<Index>(kColumns))));
        const uint64_t partColumns = columns / HALF_COUNT;
        const uint64_t sourceStride = asc::te::get_total_column_shape(b.layout()) / HALF_COUNT;
        for (uint64_t part = 0; part < HALF_COUNT; ++part) {
            auto destination = outB.slice(
                asc::te::make_coord(0, static_cast<Index>(part * partColumns)),
                asc::te::make_shape(static_cast<Index>(kColumns), static_cast<Index>(partColumns)));
            asc::te::copy(copy, destination,
                          b.slice(asc::te::make_coord(static_cast<Index>(kOffset),
                                                      static_cast<Index>(nOffset + part * sourceStride)),
                                  asc::te::make_shape(static_cast<Index>(kColumns), static_cast<Index>(partColumns))));
        }
    }

private:
    // Tensor API atoms carry no runtime state. Class constants avoid rebuilding descriptors in K loops.
    static constexpr auto COPY_GM_TO_L1_ATOM = asc::te::make_copy(asc::te::copy_gm_to_l1{});
    static constexpr auto COPY_L1_TO_L0A_ATOM = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
    static constexpr auto COPY_L1_TO_L0B_ATOM = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
    static constexpr auto COPY_L1_TO_L0SCALE_A_ATOM = asc::te::make_copy(asc::te::copy_l1_to_l0scalea{});
    static constexpr auto COPY_L1_TO_L0SCALE_B_ATOM = asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{});
    static constexpr auto COPY_L1_TO_BT_ATOM = asc::te::make_copy(asc::te::copy_l1_to_biastable{});
    static constexpr auto COPY_L0C_TO_UB_ATOM = asc::te::make_copy(
        asc::te::copy_l0c_to_ub{},
        AscendC::Std::conditional_t<DEFERRED_UB, Tile::CopyL0C2UBTraitMix, Tile::CopyL0C2UBTraitMixSplitM>{});
    static constexpr auto COPY_L0C_TO_GM_ATOM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});

    __aicore__ inline void Init(const GroupedMatmulParams& params)
    {
        uint64_t l1BaseM = static_cast<uint64_t>(asc::te::get<MNK_M>(params.l1TileShape));
        uint64_t l1BaseN = static_cast<uint64_t>(asc::te::get<MNK_N>(params.l1TileShape));
        kL1Size_ = static_cast<uint64_t>(asc::te::get<MNK_K>(params.l1TileShape));
        scaleKL1Size_ = static_cast<uint64_t>(asc::te::get<SCALE_K_INDEX>(params.l1TileShape));
        kL0Size_ = static_cast<uint64_t>(asc::te::get<MNK_K>(params.l0TileShape));
        l1BufferNum_ = params.l1BufferNum;
        l1BufferMask_ = l1BufferNum_ - 1U;
        hasBias_ = params.hasBias;
        l1Storage_.Init(l1BaseM, l1BaseN, kL1Size_, scaleKL1Size_, l1BufferNum_, hasBias_, params.aBufferBytes,
                        params.bBufferBytes);
        if (params.explicitL1Offsets) {
            l1Storage_.SetOffsets(params);
        }
        readyFlag_ = params.readyFlag;
        freeFlag_ = params.freeFlag;
        kAL1Size_ = kL1Size_;
        InitBufferSlots();
        if (params.seedWeightCredits) {
            for (uint16_t index = 0; index < l1BufferNum_; ++index) {
                ReleaseWeightBufferToVector(index);
            }
        }
        AscendC::SetMMLayoutTransform(true);
    }

    template <typename TensorA, typename TensorC>
    __aicore__ inline void InitBlockShape(const TensorA& tensorA, const TensorC& tensorC)
    {
        const auto& layoutA = tensorA.layout();
        const auto& layoutC = tensorC.layout();
        kSize_ = static_cast<uint64_t>(asc::te::get_total_column_shape(layoutA));
        mL1Len_ = static_cast<uint64_t>(asc::te::get_total_row_shape(layoutC));
        nL1Len_ = static_cast<uint64_t>(asc::te::get_total_column_shape(layoutC));
        nL1LenAligned_ = Align16(nL1Len_);
        if constexpr (IS_MATMUL) {
            kTileCount_ = CeilDiv(kSize_, static_cast<uint64_t>(asc::te::get<MNK_K>(params_.l1TileShape)));
        } else {
            kTileCount_ = CeilDiv(kSize_, kL1Size_);
        }
    }

    template <typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorC>
    __aicore__ inline void ProcessBlock(const TensorA& tensorA, const TensorScaleA& tensorScaleA,
                                        const TensorScaleB& tensorScaleB, const TensorC& tensorC)
    {
        const bool splitNForK256 = CanSplitNForK256();
        auto layoutL0C = asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<BLOCK_CUBE>>(mL1Len_,
                                                                                                           nL1Len_);
        const auto& l0cSlot = l0cSlot_;
        auto tensorL0C = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(l0cSlot.Addr()),
                                              layoutL0C);

        uint64_t scaleWindowIter = 0;
        // GM 窗口偏移使用有符号 64 位整数，避免切片前发生无符号运算。
        int64_t aWindowStart = 0;
        int64_t aWindowLen = 0;
        uint64_t scaleWindowCols = 0;
        uint64_t scaleWindowOffset = 0;
        int64_t kL1Offset = 0;
        uint64_t kL1Size = kL1Size_;
        uint64_t kAL1Size = kAL1Size_;
        uint64_t scaleKL1Size = scaleKL1Size_;
        uint64_t l1BufferNum = l1BufferNum_;
        if constexpr (IS_MATMUL) {
            kL1Size = static_cast<uint64_t>(asc::te::get<MNK_K>(params_.l1TileShape));
            kAL1Size = kL1Size;
            scaleKL1Size = static_cast<uint64_t>(asc::te::get<SCALE_K_INDEX>(params_.l1TileShape));
            l1BufferNum = params_.l1BufferNum;
        }
        for (uint64_t kLoopIdx = 0; kLoopIdx < kTileCount_; ++kLoopIdx) {
            uint64_t l1BufIdx = l1BufIdx_;
            uint64_t scaleBufIdx = scaleBufIdx_;
            int64_t kL1Len = Min(static_cast<int64_t>(kSize_) - kL1Offset, static_cast<int64_t>(kL1Size));
            uint64_t kL1LenAligned = Align64(kL1Len);
            int64_t scaleKOffset = kL1Offset / static_cast<int64_t>(MX_GROUP_SIZE);
            // A and B advance independently: an A load may serve several converted-B stages.
            if (kL1Offset % static_cast<int64_t>(kAL1Size) == 0) {
                aWindowStart = kL1Offset;
                aWindowLen = Min(static_cast<int64_t>(kSize_) - aWindowStart, static_cast<int64_t>(kAL1Size));
            }
            auto tensorAL1 = l1Storage_.MakeATensor(aL1BufIdx_, mL1Len_, Align64(aWindowLen));
            auto tensorBL1 = l1Storage_.MakeWeightTensor(l1BufIdx, 0, 0, nL1LenAligned_, nL1Len_, kL1LenAligned);

            if (scaleWindowIter == 0) {
                scaleWindowCols = CalcScaleWindowCols(kL1Offset, scaleKL1Size);
            }
            auto tensorScaleAL1 = l1Storage_.MakeScaleATensor(scaleBufIdx, mL1Len_, scaleWindowCols);
            auto tensorScaleBL1 = l1Storage_.MakeScaleBTensor(scaleBufIdx, scaleWindowCols, nL1Len_);
            auto tensorBiasL1 = l1Storage_.MakeBiasTensor(l1BufIdx, nL1Len_);
            const auto& l1DataSlot = aSlots_[aL1BufIdx_];
            const auto& scaleASlot = scaleASlots_[scaleBufIdx];
            const auto& scaleBSlot = scaleBSlots_[scaleBufIdx];
            if (scaleWindowIter == 0) {
                auto scaleALock = scaleASlot.LockMte2();
                auto scaleBLock = scaleBSlot.LockMte2();
                CopyMxScaleGmToL1(tensorScaleA, tensorScaleB, tensorScaleAL1, tensorScaleBL1, scaleKOffset,
                                  scaleWindowCols);
            }
            if (kL1Offset == aWindowStart) {
                auto l1DataLock = l1DataSlot.LockMte2();
                CopyAGmToL1(tensorA, tensorAL1, aWindowStart, aWindowLen);
            }
            const auto& weightSlot = weightSlots_[l1BufIdx];
            {
                auto weightLock = weightSlot.LockMte2();
                ClearConvertedWeightL1Tail(tensorBL1, kL1Len);
            }
            if (splitNForK256) {
                IterateNFragmentsK256(kLoopIdx, tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1,
                                      kL1Offset - aWindowStart, scaleWindowOffset, l1DataSlot, scaleASlot, scaleBSlot,
                                      weightSlot, l0cSlot);
            } else {
                WaitConvertedWeightReady(l1BufIdx);
                IterateMatmul(kLoopIdx, tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, tensorBiasL1,
                              kL1Len, kL1Offset - aWindowStart, scaleWindowOffset, l1DataSlot, scaleASlot, scaleBSlot,
                              weightSlot, l0cSlot);
            }
            bool releaseScaleBuffer = ((scaleWindowIter + 1U) * kL1Size >= scaleKL1Size) ||
                                      (kLoopIdx + 1U == kTileCount_);
            if (kL1Offset + kL1Len >= aWindowStart + aWindowLen) {
                if constexpr (IS_MATMUL) {
                    aL1BufIdx_ = NextBufferId(aL1BufIdx_, l1BufferNum);
                } else {
                    aL1BufIdx_ = (aL1BufIdx_ + 1U) & l1BufferMask_;
                }
            }
            ReleaseWeightBufferToVector(l1BufIdx);
            if constexpr (IS_MATMUL) {
                l1BufIdx_ = NextBufferId(l1BufIdx, l1BufferNum);
            } else {
                l1BufIdx_ = (l1BufIdx + 1U) & l1BufferMask_;
            }
            if (releaseScaleBuffer) {
                scaleBufIdx_ ^= 1U;
            }
            scaleWindowIter = releaseScaleBuffer ? 0U : scaleWindowIter + 1U;
            scaleWindowOffset = releaseScaleBuffer ? 0U : scaleWindowOffset + kL1Size;
            kL1Offset += static_cast<int64_t>(kL1Size);
        }
        if constexpr (AscendC::Std::is_same_v<DispatchPolicy, GroupedMatmulFinalizeRoutingWithWeightQuantMx>) {
            // The next two weight strips are staged before AIV releases its W8/output arena.
            Sync::WaitForVector<SyncProtocol::MODE, PIPE_FIX>(FINALIZE_ROUTING_OUTPUT_FREE_FLAG, true);
        }
        CopyCL0c2Gm(tensorC, tensorL0C, l0cSlot);
    }

    __aicore__ inline void InitBufferSlots()
    {
        uint64_t l1BufferNum = l1BufferNum_;
        if constexpr (IS_MATMUL) {
            l1BufferNum = params_.l1BufferNum;
        }
        for (uint32_t index = 0; index < l1BufferNum; ++index) {
            // A is protected independently so it can outlive an individual converted-B stage.
            aSlots_[index] = {l1Storage_.AOffset(index), static_cast<uint8_t>(index)};
            weightSlots_[index] = {0UL, static_cast<uint8_t>(WEIGHT_BUFFER_ID_BASE + index)};
        }
        for (uint32_t index = 0; index < DOUBLE_BUFFER_COUNT; ++index) {
            scaleASlots_[index] = {l1Storage_.ScaleAOffset(index), static_cast<uint8_t>(SCALE_A_LOCK_ID_BASE + index)};
            scaleBSlots_[index] = {l1Storage_.ScaleBOffset(index), static_cast<uint8_t>(SCALE_B_LOCK_ID_BASE + index)};
        }
        btSlot_ = {0UL, BT_BUFFER_ID};
        constexpr uint64_t L0_STAGE_SIZE = AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT;
        for (uint32_t index = 0; index < DOUBLE_BUFFER_COUNT; ++index) {
            l0Slots_[index] = {L0_STAGE_SIZE * index, static_cast<uint8_t>(L0_BUFFER_ID_BASE + index)};
        }
        l0cSlot_ = {0UL, L0C_BUFFER_ID};
        // Explicit slot IDs reserve 8..11 for converted-weight tail fills.
        // BT=12, L0C=13, L0 ping/pong=14/15.
    }

    __aicore__ inline void WaitConvertedWeightReady(uint64_t l1Stage)
    {
        const uint16_t flag = IS_MATMUL ? static_cast<uint16_t>(l1Stage) : readyFlag_;
        WaitWeightFlag(flag);
    }

    __aicore__ inline void ReleaseWeightBufferToVector(uint64_t l1Stage)
    {
        const uint16_t flag = IS_MATMUL ? static_cast<uint16_t>(l1Stage) : freeFlag_;
        SetWeightFlag(flag);
    }

    __aicore__ inline void WaitWeightFlag(uint16_t flag) const
    {
        Sync::WaitForVector<SyncProtocol::MODE, PIPE_MTE1>(flag, !DispatchPolicy::SINGLE_AIV);
    }

    __aicore__ inline void SetWeightFlag(uint16_t flag) const
    {
        Sync::NotifyVector<SyncProtocol::MODE, PIPE_MTE1>(flag, !DispatchPolicy::SINGLE_AIV);
    }

    __aicore__ inline uint64_t CalcScaleWindowCols(int64_t kL1Offset, uint64_t scaleKL1Size) const
    {
        int64_t totalScaleCols = static_cast<int64_t>(Align64(kSize_) / MX_GROUP_SIZE);
        int64_t scaleKOffset = kL1Offset / static_cast<int64_t>(MX_GROUP_SIZE);
        if (scaleKOffset >= totalScaleCols) {
            return 0UL;
        }
        int64_t scaleWindowKLen = Min(static_cast<int64_t>(kSize_) - kL1Offset, static_cast<int64_t>(scaleKL1Size));
        int64_t scaleWindowCols = static_cast<int64_t>(Align64(scaleWindowKLen) / MX_GROUP_SIZE);
        return Min(scaleWindowCols, totalScaleCols - scaleKOffset);
    }

    // K256 keeps one A/scale-A operand in L0A and feeds two half-L0B N fragments.
    static constexpr uint64_t K256_N_SPLIT_BASE_K = 128UL;
    static constexpr uint64_t K256_N_SPLIT_SIZE = 256UL;
    static constexpr uint64_t K256_N_SPLIT_N = AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT / K256_N_SPLIT_SIZE /
                                               sizeof(ConvertedBType);
    static constexpr uint64_t K256_N_SPLIT_MAX_M = AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT / K256_N_SPLIT_SIZE /
                                                   sizeof(AType);

    __aicore__ inline bool CanSplitNForK256() const
    {
        if constexpr (IS_MATMUL && IsWeightNz<LayoutB>::value) {
            return !params_.hasBias && mL1Len_ <= K256_N_SPLIT_MAX_M && kL0Size_ == K256_N_SPLIT_BASE_K &&
                   kL1Size_ == K256_N_SPLIT_SIZE && kSize_ % K256_N_SPLIT_SIZE == 0UL &&
                   scaleKL1Size_ >= K256_N_SPLIT_SIZE && scaleKL1Size_ % K256_N_SPLIT_SIZE == 0UL && mL1Len_ != 0UL &&
                   nL1Len_ == DOUBLE_BUFFER_COUNT * K256_N_SPLIT_N;
        }
        return false;
    }

    __aicore__ inline BufferSlot GetK256SplitBL0Slot(uint64_t index) const
    {
        constexpr uint8_t FIRST_K256_SPLIT_B_ID = 16U;
        static_assert(FIRST_K256_SPLIT_B_ID > L0_BUFFER_ID_BASE + 1U);
        return {(AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT) * index,
                static_cast<uint8_t>(FIRST_K256_SPLIT_B_ID + index)};
    }

    template <typename TensorL0C, typename TensorAL1, typename TensorBL1, typename TensorScaleAL1,
              typename TensorScaleBL1>
    __aicore__ inline void IterateNFragmentsK256(uint64_t kLoopIdx, const TensorL0C& tensorL0C,
                                                 const TensorAL1& tensorAL1, const TensorBL1& tensorBL1,
                                                 const TensorScaleAL1& tensorScaleAL1,
                                                 const TensorScaleBL1& tensorScaleBL1, uint64_t kOffsetInAWindow,
                                                 uint64_t kOffsetInScaleWindow, const BufferSlot& l1DataSlot,
                                                 const BufferSlot& scaleASlot, const BufferSlot& scaleBSlot,
                                                 const BufferSlot& weightSlot, const BufferSlot& l0cSlot)
    {
        const auto& aSlot = l0Slots_[l0BufIdx_ & 1U];
        constexpr uint64_t SCALE_COLS = K256_N_SPLIT_SIZE / MX_GROUP_SIZE;
        const uint64_t scaleKOffset = kOffsetInScaleWindow / MX_GROUP_SIZE;
        auto tensorAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0a, AType>(aSlot.Addr()),
            asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>(
                mL1Len_, K256_N_SPLIT_SIZE));
        auto tensorScaleAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleAType>(aSlot.Addr() >> 4),
            asc::te::make_frame_layout<asc::te::zz_layout_ptn, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(mL1Len_,
                                                                                                        SCALE_COLS));
        CopyK256AOperands(tensorAL0, tensorScaleAL0, tensorAL1, tensorScaleAL1, kOffsetInAWindow, scaleKOffset,
                          l1DataSlot, scaleASlot, aSlot);
        WaitConvertedWeightReady(l1BufIdx_);
        auto weightSource = weightSlot.LockMte1();
        auto scaleBSource = scaleBSlot.LockMte1();
        auto aRead = aSlot.LockM();
        auto cRead = l0cSlot.LockM();
        asc::te::mmad_params mmadParams;
        mmadParams.m = static_cast<uint16_t>(mL1Len_);
        mmadParams.k = static_cast<uint16_t>(K256_N_SPLIT_SIZE);
        mmadParams.n = static_cast<uint16_t>(Align16(K256_N_SPLIT_N));
        mmadParams.init_with_zero = kLoopIdx == 0UL;
        mmadParams.unit_flag = kLoopIdx + 1UL == kTileCount_ ? asc::te::unit_flag_mode::enable_update :
                                                               asc::te::unit_flag_mode::enable_keep;
        const auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitMX{})
                                  .with(mmadParams);
        for (uint64_t fragment = 0UL; fragment < DOUBLE_BUFFER_COUNT; ++fragment) {
            ComputeK256NFragment(fragment, tensorL0C, tensorAL0, tensorBL1, tensorScaleBL1, scaleKOffset, mmadAtom);
        }
        l0BufIdx_ ^= 1U;
    }

    template <typename TensorAL0, typename TensorScaleAL0, typename TensorAL1, typename TensorScaleAL1>
    __aicore__ inline void CopyK256AOperands(const TensorAL0& tensorAL0, const TensorScaleAL0& tensorScaleAL0,
                                             const TensorAL1& tensorAL1, const TensorScaleAL1& tensorScaleAL1,
                                             uint64_t kOffsetInAWindow, uint64_t scaleKOffset,
                                             const BufferSlot& l1DataSlot, const BufferSlot& scaleASlot,
                                             const BufferSlot& aSlot)
    {
        constexpr uint64_t SCALE_COLS = K256_N_SPLIT_SIZE / MX_GROUP_SIZE;
        {
            auto dataSource = l1DataSlot.LockMte1();
            auto scaleSource = scaleASlot.LockMte1();
            auto aWrite = aSlot.LockMte1();
            auto tensorBlockAL1 = tensorAL1.slice(
                asc::te::make_coord(int64_t{0}, static_cast<int64_t>(kOffsetInAWindow)),
                asc::te::make_shape(static_cast<int64_t>(mL1Len_), int64_t{K256_N_SPLIT_SIZE}));
            asc::te::copy(COPY_L1_TO_L0A_ATOM, tensorAL0, tensorBlockAL1);
            auto tensorBlockScaleAL1 = tensorScaleAL1.slice(
                asc::te::make_coord(int64_t{0}, static_cast<int64_t>(scaleKOffset)),
                asc::te::make_shape(static_cast<int64_t>(mL1Len_), int64_t{SCALE_COLS}));
            asc::te::copy(COPY_L1_TO_L0SCALE_A_ATOM, tensorScaleAL0, tensorBlockScaleAL1);
        }
    }

    template <typename TensorL0C, typename TensorAL0, typename TensorBL1, typename TensorScaleBL1, typename MmadAtom>
    __aicore__ inline void ComputeK256NFragment(uint64_t fragment, const TensorL0C& tensorL0C,
                                                const TensorAL0& tensorAL0, const TensorBL1& tensorBL1,
                                                const TensorScaleBL1& tensorScaleBL1, uint64_t scaleKOffset,
                                                const MmadAtom& mmadAtom)
    {
        constexpr uint64_t SCALE_COLS = K256_N_SPLIT_SIZE / MX_GROUP_SIZE;
        const uint64_t nOffset = fragment * K256_N_SPLIT_N;
        const uint64_t nLength = Min(nL1Len_ - nOffset, K256_N_SPLIT_N);
        const auto bSlot = GetK256SplitBL0Slot(fragment);
        auto tensorBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0b, ConvertedBType>(bSlot.Addr()),
            asc::te::make_frame_layout<asc::te::zn_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>(
                K256_N_SPLIT_SIZE, nLength));
        auto tensorScaleBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(bSlot.Addr() >> 4),
            asc::te::make_frame_layout<asc::te::nn_layout_ptn, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(SCALE_COLS,
                                                                                                        nLength));
        {
            auto bWrite = bSlot.LockMte1();
            auto tensorBlockBL1 = tensorBL1.slice(
                asc::te::make_coord(int64_t{0}, static_cast<int64_t>(nOffset)),
                asc::te::make_shape(int64_t{K256_N_SPLIT_SIZE}, static_cast<int64_t>(nLength)));
            asc::te::copy(COPY_L1_TO_L0B_ATOM, tensorBL0, tensorBlockBL1);
            auto tensorBlockScaleBL1 = tensorScaleBL1.slice(
                asc::te::make_coord(static_cast<int64_t>(scaleKOffset), static_cast<int64_t>(nOffset)),
                asc::te::make_shape(int64_t{SCALE_COLS}, static_cast<int64_t>(nLength)));
            asc::te::copy(COPY_L1_TO_L0SCALE_B_ATOM, tensorScaleBL0, tensorBlockScaleBL1);
        }
        auto cFragment = tensorL0C.slice(
            asc::te::make_coord(int64_t{0}, static_cast<int64_t>(nOffset)),
            asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(nLength)));
        auto bRead = bSlot.LockM();
        asc::te::mmad(mmadAtom, cFragment, tensorAL0, tensorBL0);
    }

// Padding primitives below are device-only; host UT only parses the surrounding metadata.
#if defined(__NPU_ARCH__)
    template <typename TensorA, typename TensorAL1>
    __aicore__ inline void CopyAGmToL1(const TensorA& tensorA, const TensorAL1& tensorAL1, int64_t kL1Offset,
                                       int64_t kL1Len)
    {
        auto gmBlockA = tensorA.slice(asc::te::make_coord(0, kL1Offset),
                                      asc::te::make_shape(static_cast<int64_t>(mL1Len_), kL1Len));
        asc::te::copy(COPY_GM_TO_L1_ATOM, tensorAL1, gmBlockA);
        Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
    }

    template <typename TensorBL1>
    __aicore__ inline void ClearConvertedWeightL1Tail(const TensorBL1& tensorBL1, uint64_t kL1Len)
    {
        uint64_t kPhysicalLen = Align32(kL1Len);
        uint64_t kMmadLen = Align64(kL1Len);
        if (kPhysicalLen == kMmadLen) {
            return;
        }

        // AIV writes through the final physical K32 block. Clearing starts at the next block,
        // so AIC fill and AIV UB2L1 can run concurrently before their existing barriers converge.
        auto tailTensor = tensorBL1.slice(
            asc::te::make_coord(static_cast<int64_t>(kPhysicalLen), 0),
            asc::te::make_shape(static_cast<int64_t>(kMmadLen - kPhysicalLen), static_cast<int64_t>(Align16(nL1Len_))));
        Blaze::Gemm::Tile::PadMxKL1Base::PadZero(tailTensor, 1U, nL1Len_, 0U);
    }
#endif

    template <typename TensorScaleA, typename TensorScaleB, typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void CopyMxScaleGmToL1(const TensorScaleA& tensorScaleA, const TensorScaleB& tensorScaleB,
                                             const TensorScaleAL1& tensorScaleAL1, const TensorScaleBL1& tensorScaleBL1,
                                             int64_t scaleKOffset, uint64_t scaleWindowCols)
    {
        auto gmBlockScaleA = tensorScaleA.slice(
            asc::te::make_coord(0, scaleKOffset),
            asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(scaleWindowCols)));
        asc::te::copy(COPY_GM_TO_L1_ATOM, tensorScaleAL1, gmBlockScaleA);

        if constexpr (DispatchPolicy::SCALE_B_SOURCE == WeightPrologueMxScaleBSource::AIC) {
            auto gmBlockScaleB = tensorScaleB.slice(
                asc::te::make_coord(scaleKOffset, 0),
                asc::te::make_shape(static_cast<int64_t>(scaleWindowCols), static_cast<int64_t>(nL1Len_)));
            asc::te::copy(COPY_GM_TO_L1_ATOM, tensorScaleBL1, gmBlockScaleB);
        }
    }

    template <typename TensorL0C, typename TensorAL1, typename TensorBL1, typename TensorScaleAL1,
              typename TensorScaleBL1, typename TensorBiasL1>
    __aicore__ inline void IterateMatmul(uint64_t kLoopIdx, const TensorL0C& tensorL0C, const TensorAL1& tensorAL1,
                                         const TensorBL1& tensorBL1, const TensorScaleAL1& tensorScaleAL1,
                                         const TensorScaleBL1& tensorScaleBL1, const TensorBiasL1& tensorBiasL1,
                                         uint64_t kL1Len, uint64_t kOffsetInAWindow, uint64_t kOffsetInScaleWindow,
                                         const BufferSlot& l1DataSlot, const BufferSlot& scaleASlot,
                                         const BufferSlot& scaleBSlot, const BufferSlot& weightSlot,
                                         const BufferSlot& l0cSlot)
    {
        uint64_t kL0Size = kL0Size_;
        bool hasBias = hasBias_;
        if constexpr (IS_MATMUL) {
            kL0Size = static_cast<uint64_t>(asc::te::get<MNK_K>(params_.l0TileShape));
            hasBias = params_.hasBias;
        }
        uint64_t kL0Iter = CeilDiv(kL1Len, kL0Size);
        const auto& btSlot = btSlot_;
        auto layoutBt = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(static_cast<int64_t>(1),
                                                                               static_cast<int64_t>(nL1LenAligned_));
        auto tensorBt = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::bias, float>(btSlot.Addr()),
                                             layoutBt);
        uint64_t kL0Offset = 0;
        for (uint64_t kL0Idx = 0; kL0Idx < kL0Iter; ++kL0Idx) {
            uint64_t realL0K = Min(kL1Len - kL0Offset, kL0Size);
            uint64_t realL0KAligned = Align64(realL0K);
            uint64_t l0BufIdx = l0BufIdx_ & 1U;
            const auto& l0Slot = l0Slots_[l0BufIdx];
            uint64_t l0Offset = l0Slot.Addr();

            auto layoutAL0 = asc::te::make_frame_layout<asc::te::nz_layout_ptn,
                                                        AscendC::Std::Int<asc::te::c0_element<AType>>>(mL1Len_,
                                                                                                       realL0KAligned);
            auto tensorAL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset),
                                                  layoutAL0);
            auto layoutBL0 = asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                                                        AscendC::Std::Int<asc::te::c0_element<AType>>>(realL0KAligned,
                                                                                                       nL1Len_);
            auto tensorBL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0b, ConvertedBType>(l0Offset), layoutBL0);
            const bool needBias = hasBias && kLoopIdx == 0U && kL0Idx == 0U;
            {
                auto l1DataLock = l1DataSlot.LockMte1();
                auto scaleALock = scaleASlot.LockMte1();
                auto scaleBLock = scaleBSlot.LockMte1();
                auto l0Lock = l0Slot.LockMte1();
                auto tensorBlockAL1 = tensorAL1.slice(
                    asc::te::make_coord(0, static_cast<int64_t>(kOffsetInAWindow + kL0Offset)),
                    asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(realL0KAligned)));
                asc::te::copy(COPY_L1_TO_L0A_ATOM, tensorAL0, tensorBlockAL1);
                {
                    auto weightLock = weightSlot.LockMte1();
                    auto tensorBlockBL1 = tensorBL1.slice(
                        asc::te::make_coord(static_cast<int64_t>(kL0Offset), 0),
                        asc::te::make_shape(static_cast<int64_t>(realL0KAligned), static_cast<int64_t>(nL1Len_)));
                    asc::te::copy(COPY_L1_TO_L0B_ATOM, tensorBL0, tensorBlockBL1);
                }
                CopyScaleL1ToL0(tensorScaleAL1, tensorScaleBL1, kOffsetInScaleWindow + kL0Offset, realL0K, l0Offset);
                if (needBias) {
                    auto btLock = btSlot.LockMte1();
                    asc::te::copy(COPY_L1_TO_BT_ATOM, tensorBt, tensorBiasL1);
                }
            }

            asc::te::mmad_params mmadParams;
            mmadParams.m = static_cast<uint16_t>(mL1Len_);
            mmadParams.k = static_cast<uint16_t>(realL0KAligned);
            mmadParams.n = static_cast<uint16_t>(nL1LenAligned_);
            mmadParams.unit_flag = (kLoopIdx + 1U == kTileCount_ && kL0Idx + 1U == kL0Iter) ?
                                       asc::te::unit_flag_mode::enable_update :
                                       asc::te::unit_flag_mode::enable_keep;
            mmadParams.init_with_zero = (kLoopIdx == 0U && kL0Idx == 0U && !needBias);
            auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, Blaze::Gemm::Tile::MmadTraitMX{})
                                .with(mmadParams);
            auto l0Lock = l0Slot.LockM();
            auto l0cLock = l0cSlot.LockM();
            if (needBias) {
                auto btLock = btSlot.LockM();
                asc::te::mmad(mmadAtom, tensorL0C, tensorAL0, tensorBL0, tensorBt);
            } else {
                asc::te::mmad(mmadAtom, tensorL0C, tensorAL0, tensorBL0);
            }
            l0BufIdx_ ^= 1U;
            kL0Offset += kL0Size;
        }
    }

    template <typename TensorL0C, typename TensorAL1, typename TensorBL1, typename TensorScaleAL1,
              typename TensorScaleBL1, typename TensorBiasL1>
    __aicore__ inline void IterateDeferredMatmul(uint64_t kLoopIdx, const TensorL0C& tensorL0C,
                                                 const TensorAL1& tensorAL1, const TensorBL1& tensorBL1,
                                                 const TensorScaleAL1& tensorScaleAL1,
                                                 const TensorScaleBL1& tensorScaleBL1, const TensorBiasL1& tensorBiasL1,
                                                 uint64_t kL1Len, uint64_t kOffsetInAWindow,
                                                 uint64_t kOffsetInScaleWindow, const BufferSlot& l1DataSlot,
                                                 const BufferSlot& scaleASlot, const BufferSlot& scaleBSlot,
                                                 const BufferSlot& weightSlot, const BufferSlot& l0cSlot)
    {
        const uint64_t kL0Iter = CeilDiv(kL1Len, kL0Size_);
        for (uint64_t kL0Idx = 0; kL0Idx < kL0Iter; ++kL0Idx) {
            const uint64_t kL0Offset = kL0Idx * kL0Size_;
            const uint64_t realL0K = Min(kL1Len - kL0Offset, kL0Size_);
            const uint64_t operandK = DEFERRED_UB ? realL0K : Align64(realL0K);
            const auto l0Slot = GetOperandSlot();
            const BufferSlot btSlot{0UL, BT_BUFFER_ID};
            auto tensorAL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Slot.Addr()),
                asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>(
                    mL1Len_, operandK));
            auto tensorBL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0b, ConvertedBType>(l0Slot.Addr()),
                asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                                           AscendC::Std::Int<asc::te::c0_element<ConvertedBType>>>(operandK, nL1Len_));
            auto tensorBt = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::bias, float>(btSlot.Addr()),
                asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn, AscendC::Std::Int<asc::te::c0_element<float>>>(
                    int64_t{1L}, static_cast<int64_t>(Align16(nL1Len_))));
            const bool needBias = hasBias_ && kLoopIdx == 0U && kL0Idx == 0U;
            LoadL0Operands(tensorAL0, tensorBL0, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, tensorBiasL1,
                           tensorBt, kOffsetInAWindow + kL0Offset, kL0Offset, kOffsetInScaleWindow + kL0Offset, realL0K,
                           operandK, needBias, l1DataSlot, scaleASlot, scaleBSlot, weightSlot, l0Slot, btSlot);
            auto params = DeferredMakeMmadParams(kLoopIdx, kL0Idx, kL0Iter, realL0K, needBias);
            DeferredComputeMmad(params, tensorL0C, tensorAL0, tensorBL0, tensorBt, needBias, l0Slot, l0cSlot, btSlot);
            l0BufIdx_ ^= 1U;
        }
    }

    __aicore__ inline BufferSlot GetOperandSlot()
    {
        const uint64_t index = l0BufIdx_ & 1U;
        return {index * L0_BUF_OFFSET, static_cast<uint8_t>(L0_BUFFER_ID_BASE + index)};
    }

    template <typename AL0, typename BL0, typename AL1, typename BL1, typename SA, typename SB, typename Bias,
              typename BT>
    __aicore__ inline void LoadL0Operands(const AL0& a0, const BL0& b0, const AL1& a1, const BL1& b1, const SA& sa,
                                          const SB& sb, const Bias& bias, const BT& bt, uint64_t aK, uint64_t bK,
                                          uint64_t scaleK, uint64_t realK, uint64_t operandK, bool needBias,
                                          const BufferSlot& aSlot, const BufferSlot& saSlot, const BufferSlot& sbSlot,
                                          const BufferSlot& bSlot, const BufferSlot& l0Slot, const BufferSlot& btSlot)
    {
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + l0BufIdx_);
        CopyL0Operand<false>(a0, a1, aK, operandK);
        const uint64_t cols = CeilDiv(realK, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        const uint64_t offset = scaleK / MXFP_DIVISOR_SIZE * MXFP_MULTI_BASE_SIZE;
        Common::template CopyMxScaleToL0<ScaleAType, false>(sa, l0Slot.Addr(), mL1Len_, cols, 0UL, offset);
        CopyL0Operand<true>(b0, b1, bK, operandK);
        Common::template CopyMxScaleToL0<ScaleBType, true>(sb, l0Slot.Addr(), cols, nL1Len_, offset, 0UL);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID_MTE1_TO_M);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID_MTE1_TO_M);
    }

    template <bool IsB, typename Destination, typename Source>
    __aicore__ inline void CopyL0Operand(const Destination& destination, const Source& source, uint64_t kOffset,
                                         uint64_t kSize)
    {
        if constexpr (IsB) {
            asc::te::copy(
                COPY_L1_TO_L0B_ATOM, destination,
                source.slice(asc::te::make_coord(static_cast<int64_t>(kOffset), int64_t{0L}),
                             asc::te::make_shape(static_cast<int64_t>(kSize), static_cast<int64_t>(nL1Len_))));
        } else {
            asc::te::copy(
                COPY_L1_TO_L0A_ATOM, destination,
                source.slice(asc::te::make_coord(int64_t{0L}, static_cast<int64_t>(kOffset)),
                             asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(kSize))));
        }
    }

    __aicore__ inline asc::te::mmad_params DeferredMakeMmadParams(uint64_t kLoopIdx, uint64_t kL0Idx, uint64_t kL0Iter,
                                                                  uint64_t realL0K, bool needBias) const
    {
        asc::te::mmad_params mmadParams;
        mmadParams.m = static_cast<uint16_t>(mL1Len_);
        mmadParams.n = static_cast<uint16_t>(nL1Len_);
        mmadParams.k = static_cast<uint16_t>(realL0K);
        mmadParams.unit_flag = ((kLoopIdx + 1U) * kL1Size_ >= kSize_) && kL0Idx + 1U == kL0Iter ?
                                   asc::te::unit_flag_mode::enable_update :
                                   asc::te::unit_flag_mode::enable_keep;
        mmadParams.init_with_zero = (kLoopIdx == 0U && kL0Idx == 0U) && !(needBias);
        return mmadParams;
    }

    template <typename TensorL0C, typename TensorAL0, typename TensorBL0, typename TensorBt>
    __aicore__ inline void DeferredComputeMmad(const asc::te::mmad_params& mmadParams, const TensorL0C& tensorL0C,
                                               const TensorAL0& tensorAL0, const TensorBL0& tensorBL0,
                                               const TensorBt& tensorBt, bool needBias, const BufferSlot& l0Slot,
                                               const BufferSlot& l0cSlot, const BufferSlot& btSlot)
    {
        auto mxMmad = asc::te::make_mmad(asc::te::mmad_operation{}, Tile::MmadTraitMX{}).with(mmadParams);
        asc::te::mmad(mxMmad, tensorL0C, tensorAL0, tensorBL0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + l0BufIdx_);
    }

    template <typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void CopyScaleL1ToL0(const TensorScaleAL1& tensorScaleAL1, const TensorScaleBL1& tensorScaleBL1,
                                           uint64_t kOffsetInScaleWindow, uint64_t realL0K, uint64_t l0Offset)
    {
        uint64_t realL0ScaleCols = CeilDiv(realL0K, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        auto layoutScaleAL0 = asc::te::make_frame_layout<asc::te::zz_layout_ptn,
                                                         AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(mL1Len_,
                                                                                                  realL0ScaleCols);
        auto tensorScaleAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleAType>(l0Offset >> 4), layoutScaleAL0);
        uint64_t scaleKOffset = (kOffsetInScaleWindow / MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        auto tensorBlockScaleAL1 = tensorScaleAL1.slice(
            asc::te::make_coord(0, static_cast<int64_t>(scaleKOffset)),
            asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(realL0ScaleCols)));
        asc::te::copy(COPY_L1_TO_L0SCALE_A_ATOM, tensorScaleAL0, tensorBlockScaleAL1);

        auto layoutScaleBL0 = asc::te::make_frame_layout<asc::te::nn_layout_ptn,
                                                         AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(realL0ScaleCols,
                                                                                                  nL1Len_);
        auto tensorScaleBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(l0Offset >> 4), layoutScaleBL0);
        auto tensorBlockScaleBL1 = tensorScaleBL1.slice(
            asc::te::make_coord(static_cast<int64_t>(scaleKOffset), 0),
            asc::te::make_shape(static_cast<int64_t>(realL0ScaleCols), static_cast<int64_t>(nL1Len_)));
        asc::te::copy(COPY_L1_TO_L0SCALE_B_ATOM, tensorScaleBL0, tensorBlockScaleBL1);
    }

    template <typename TensorC, typename TensorL0C>
    __aicore__ inline void CopyCL0c2Gm(const TensorC& tensorC, const TensorL0C& tensorL0C, const BufferSlot& l0cSlot)
    {
        if constexpr (AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC>, asc::te::location::ub>) {
            asc::te::copy(COPY_L0C_TO_UB_ATOM.with(asc::te::l0c_to_ub_params{asc::te::unit_flag_mode::enable_update}),
                          tensorC, tensorL0C);
        } else {
            constexpr uint64_t FP32_64_AS_UINT64 = 0x42800000;
            asc::te::copy(COPY_L0C_TO_GM_ATOM.with(asc::te::l0c_to_gm_params{asc::te::unit_flag_mode::enable_update}),
                          tensorC, tensorL0C, FP32_64_AS_UINT64);
        }
    }

    static constexpr uint16_t FINALIZE_ROUTING_OUTPUT_FREE_FLAG = 3U;
    static constexpr uint32_t SCALE_A_LOCK_ID_BASE = QUADRUPLE_BUFFER_COUNT;
    static constexpr uint32_t SCALE_B_LOCK_ID_BASE = SCALE_A_LOCK_ID_BASE + DOUBLE_BUFFER_COUNT;
    // Disjoint local lock IDs: A 0..3, scales 4..7, B 8..11, BT 12, L0C 13, L0 14..15.
    static constexpr uint8_t WEIGHT_BUFFER_ID_BASE = 8;
    static constexpr uint8_t BT_BUFFER_ID = 12;
    static constexpr uint8_t L0C_BUFFER_ID = 13;
    static constexpr uint8_t L0_BUFFER_ID_BASE = 14;

    uint16_t readyFlag_{6};
    uint16_t freeFlag_{8};
    uint64_t kSize_{0};
    uint64_t kL1Size_{0};
    uint64_t kAL1Size_{0};
    uint64_t aL1BufIdx_{0};
    uint64_t scaleKL1Size_{0};
    uint64_t kL0Size_{0};
    uint64_t mL1Len_{0};
    uint64_t nL1Len_{0};
    uint64_t nL1LenAligned_{0};
    uint64_t kTileCount_{0};
    uint64_t l1BufIdx_{0};
    uint64_t scaleBufIdx_{0};
    uint64_t l0BufIdx_{0};
    AscendC::Std::conditional_t<IS_MATMUL, const MatmulParams&, AscendC::Std::tuple<>> params_;
    uint64_t l1BufferNum_{DOUBLE_BUFFER_COUNT};
    uint64_t l1BufferMask_{DOUBLE_BUFFER_COUNT - 1U};
    bool hasBias_{false};
    AscendC::Std::conditional_t<DEFERRED_UB, AscendC::Std::tuple<>, L1Storage> l1Storage_;
    BufferSlot aSlots_[QUADRUPLE_BUFFER_COUNT];
    BufferSlot scaleASlots_[DOUBLE_BUFFER_COUNT];
    BufferSlot scaleBSlots_[DOUBLE_BUFFER_COUNT];
    BufferSlot weightSlots_[QUADRUPLE_BUFFER_COUNT];
    BufferSlot btSlot_;
    BufferSlot l0Slots_[DOUBLE_BUFFER_COUNT];
    BufferSlot l0cSlot_;

public:
    static_assert(!DEFERRED_UB ||
                  asc::te::is_satisfied_ptn_format_v<
                      decltype(asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>((AType*)0),
                                                    asc::te::frame_layout_format<LayoutA>{}(0UL, 0UL))),
                      asc::te::nd_ext_layout_ptn>);

    constexpr static int32_t C0_SIZE = asc::te::c0_element<AType>;
    constexpr static int32_t SCALE_C0 = MXFP_MULTI_BASE_SIZE;
    constexpr static int32_t L0C_C0 = BLOCK_CUBE;
    static constexpr uint64_t SWIGLU_HALF_COUNT = 2UL;
    static constexpr uint64_t SPLIT_M_ROW_ALIGNMENT = 2UL;

    __aicore__ inline BlockMmad();
    template <typename A, typename S, typename B>
    __aicore__ inline auto ComputeContinuousToL0c(const A& a, const S& scaleA, const B& scaleB, uint64_t rows,
                                                  uint64_t halfN, uint64_t nOffset)
    {
        tensorScaleBGm_ = scaleB;
        scaleBNOffset_ = nOffset;
        scaleBufIdx_ = 0;
        mL1Len_ = rows;
        kSize_ = asc::te::get_total_column_shape(a.layout());
        nL1Len_ = halfN * SWIGLU_HALF_COUNT;
        CalcWeightQuantMxKBlock<AType, L1_N>(rows, nL1Len_,
                                             Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::A_L1_SINGLE_BUF_SIZE,
                                             Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::A_L1_SINGLE_BUF_SIZE,
                                             A_B_LOAD_BALANCE_FACTOR, kAL1Size_, kL1Size_, kL0Size_);
        // Match the one-AIV prologue K window while keeping its per-AIV UB footprint unchanged.
        if constexpr (MIX_CV_RATIO == 1U) {
            kAL1Size_ /= SWIGLU_HALF_COUNT;
            kL1Size_ /= SWIGLU_HALF_COUNT;
        }
        const uint64_t copyRows = CeilAlign(rows, SPLIT_M_ROW_ALIGNMENT);
        const uint64_t bytes = CeilAlign(rows, static_cast<uint64_t>(BLOCK_CUBE)) * nL1Len_ * sizeof(float);
        if (continuousL0cOffset_ + bytes > AscendC::TOTAL_L0C_SIZE)
            continuousL0cOffset_ = 0;
        auto layout = asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<L0C_C0>>(copyRows, nL1Len_);
        auto accumulator = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0c, float>(continuousL0cOffset_), layout);
        if (kSize_ % kL1Size_ == 0)
            ComputeTile<true>(a, scaleA, accumulator);
        else
            ComputeTile<false>(a, scaleA, accumulator);
        return accumulator;
    }
    template <typename C>
    __aicore__ inline void CopyContinuousResultToUb(const C& output, uint64_t rows, uint64_t halfN)
    {
        const uint64_t copyRows = CeilAlign(rows, SPLIT_M_ROW_ALIGNMENT);
        auto layout = asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<L0C_C0>>(
            copyRows, halfN * SWIGLU_HALF_COUNT);
        auto accumulator = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0c, float>(continuousL0cOffset_), layout);
        // MMAD and FIX both check/update the L0C unit flags, as in the native GMM pipeline.
        // The next MMAD can proceed as soon as its L0C region is released.
        asc::te::copy(COPY_L0C_TO_UB_ATOM.with(asc::te::l0c_to_ub_params{asc::te::unit_flag_mode::enable_update}),
                      output, accumulator);
        continuousL0cOffset_ += CeilAlign(rows, static_cast<uint64_t>(BLOCK_CUBE)) * halfN * SWIGLU_HALF_COUNT *
                                sizeof(float);
    }

private:
    __aicore__ inline void WaitAivToAic();
    __aicore__ inline void SetAicToAiv();

    template <typename TensorL0C_>
    __aicore__ inline void ProcessTileL1(int64_t kbOffset, uint64_t kbL1RealSize, const TensorL0C_& tensorL0C);
    __aicore__ inline void SetMTE1ToMTE2();
    __aicore__ inline void SetScaleMTE1ToMTE2();
    template <typename TensorA_>
    __aicore__ inline void CopyAGmToL1(const TensorA_& tensorA, int64_t kaGmOffset);
    template <typename TensorScaleA_>
    __aicore__ inline void CopyMxScaleGmToL1(const TensorScaleA_& tensorScaleA, uint64_t kbL1Offset);
    template <bool FullKStages, typename TensorA_, typename TensorScaleA_, typename TensorL0C_>
    __aicore__ inline void ComputeTile(const TensorA_& tensorA, const TensorScaleA_& tensorScaleA,
                                       const TensorL0C_& tensorL0C);

    using MakeLayoutAL1 = asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE>>;
    using MakeLayoutScaleAL1 = typename asc::te::frame_layout_format<asc::te::zz_layout_ptn,
                                                                     AscendC::Std::Int<SCALE_C0>>;
    using MakeLayoutScaleBL1 = typename asc::te::frame_layout_format<asc::te::nn_layout_ptn,
                                                                     AscendC::Std::Int<SCALE_C0>>;

    static constexpr uint64_t L1_N = 256UL;

    static constexpr uint64_t MX_SCALE_K_L1_SIZE = 4096UL;
    static constexpr uint64_t A_B_LOAD_BALANCE_FACTOR = 2UL;

    uint64_t continuousL0cOffset_ = 0;
    uint64_t scaleBNOffset_ = 0;
    using TensorScaleBGm = decltype(asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(static_cast<__gm__ ScaleBType*>(nullptr)),
        asc::te::make_frame_layout<LayoutScaleB, AscendC::Std::Int<MXFP_MULTI_BASE_SIZE>>(int64_t{BLOCK_CUBE},
                                                                                          int64_t{BLOCK_CUBE})));
    AscendC::Std::conditional_t<DEFERRED_UB, TensorScaleBGm, AscendC::Std::tuple<>> tensorScaleBGm_;

    using TensorAL1 = decltype(asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, AType>(0UL),
        MakeLayoutAL1{}(static_cast<uint64_t>(BLOCK_CUBE), static_cast<uint64_t>(BLOCK_CUBE))));
    using TensorScaleAL1 = decltype(asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(0UL),
        MakeLayoutScaleAL1{}(static_cast<uint64_t>(BLOCK_CUBE), static_cast<uint64_t>(BLOCK_CUBE))));
    using TensorScaleBL1 = decltype(asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, ScaleBType>(0UL),
        MakeLayoutScaleBL1{}(static_cast<uint64_t>(BLOCK_CUBE), static_cast<uint64_t>(BLOCK_CUBE))));

    AscendC::Std::conditional_t<DEFERRED_UB, TensorAL1, AscendC::Std::tuple<>> tensorAL1_;
    AscendC::Std::conditional_t<DEFERRED_UB, TensorScaleAL1, AscendC::Std::tuple<>> tensorScaleAL1_;
    AscendC::Std::conditional_t<DEFERRED_UB, TensorScaleBL1, AscendC::Std::tuple<>> tensorScaleBL1_;

    // --- sync ---
    // 2 buffer
    static constexpr TEventID EVENT_IDS_MTE1_TO_MTE2 = 0;
    // 2 buffer
    static constexpr TEventID EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 = 2;
    static constexpr TEventID EVENT_ID_MTE1_TO_MTE2 = 4;
    static constexpr TEventID EVENT_ID_MTE2_TO_MTE1 = 0;
    // Match the original basic API event assignment: M_MTE1 ping/pong uses
    // slots 3/4 and the shared MTE1_M fence uses slot 3.
    static constexpr TEventID EVENT_ID_M_TO_MTE1 = 3;
    static constexpr TEventID EVENT_ID_MTE1_TO_M = 3;
    static constexpr uint64_t SYNC_AIV_AIC_FLAG = 0UL;
    static constexpr uint64_t SYNC_AIC_AIV_FLAG = 1UL;

    /**
     * L1 512KB Memory Map
     * * Segment 1 [0KB - 256KB]:
     * [0k]    [64k]      [96k]    [128k]                        [256k]
     * |--B B0---|--scA0---|--scB0---|----------- A (Part 1) -------|
     *     (64KB)     (32KB)    (32KB)            (128KB)
     * * Segment 2 [256KB - 512KB]:
     * [256k]                    [384k]        [448k]   [480k]   [512k]
     * |-------- A (Part 2) -------|---- B B1 ----|--scA1--|--scB1--|
     *          (128KB)               (64KB)        (32KB)    (32KB)
     * * Note: A is a contiguous 256KB block spanning the middle of the buffer.
     */

    /**
     * L0 64KB Memory Map (double-buffered B tiles)
     * [0k]      [32KB]    [64KB]
     * |--- B0 ---|--- B1 ---|
     *    (32KB)     (32KB)
     */
    static constexpr uint64_t L0_BUF_OFFSET = 32UL * 1024UL;
};

#define BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM                                                                       \
    template <class ScheduleType_, WeightPrologueMxKSchedule KSchedule_, WeightPrologueMxScaleBSource ScaleBSource_, \
              WeightPrologueMxOutput Output_, bool SingleAiv_, class ATypeTuple_, class LayoutATuple_,               \
              class BTypeTuple_, class LayoutBTuple_, class CType_, class LayoutC_, class BiasType_,                 \
              class LayoutBias_>

#define BLAZE_WQGMM_MX_MIX_MMAD_CLASS                                                                          \
    BlockMmad<WeightQuantMxPolicy<ScheduleType_, KSchedule_, ScaleBSource_, Output_, SingleAiv_>, ATypeTuple_, \
              LayoutATuple_, BTypeTuple_, LayoutBTuple_, CType_, LayoutC_, BiasType_, LayoutBias_>

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
template <typename TensorL0C_>
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::ProcessTileL1(int64_t kbOffset, uint64_t kbL1RealSize,
                                                                    const TensorL0C_& tensorL0C)
{
    auto tensorBL1 = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, AType>(
            l1BufIdx_ * Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::L1_BUF_OFFSET),
        asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE>>{}(kbL1RealSize, nL1Len_));
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_MTE2_TO_MTE1);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_MTE2_TO_MTE1);
    const BufferSlot unused{0, 0};
    const uint64_t stage = static_cast<uint64_t>(kbOffset) / kL1Size_;
    IterateDeferredMatmul(stage, tensorL0C, tensorAL1_, tensorBL1, tensorScaleAL1_, tensorScaleBL1_, tensorBL1,
                          kbL1RealSize, static_cast<uint64_t>(kbOffset) % kAL1Size_,
                          static_cast<uint64_t>(kbOffset) % MX_SCALE_K_L1_SIZE, unused, unused, unused, unused, unused);
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::SetScaleMTE1ToMTE2()
{
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + scaleBufIdx_);
    scaleBufIdx_ ^= 1;
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::SetMTE1ToMTE2()
{
    SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + aL1BufIdx_);
    aL1BufIdx_ ^= 1;
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
template <typename TensorA_>
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::CopyAGmToL1(const TensorA_& tensorA, int64_t kaGmOffset)
{
    int64_t kaL1RealSize = (kaGmOffset + kAL1Size_) >= kSize_ ? kSize_ - kaGmOffset : kAL1Size_;
    auto layoutAL1 = MakeLayoutAL1{}(mL1Len_, kaL1RealSize);
    tensorAL1_ = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, AType>(
            Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::A_L1_OFFSET +
            aL1BufIdx_ * Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::A_L1_BUF_OFFSET),
        layoutAL1);
    asc::te::copy(COPY_GM_TO_L1_ATOM, tensorAL1_,
                  tensorA.slice(asc::te::make_coord(0, kaGmOffset), asc::te::make_shape(mL1Len_, kaL1RealSize)));
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
template <typename TensorScaleA_>
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::CopyMxScaleGmToL1(const TensorScaleA_& tensorScaleA,
                                                                        uint64_t kbL1Offset)
{
    uint64_t scaleKL1StandardLen = MX_SCALE_K_L1_SIZE / WQGMM_MX_GROUP_SIZE;
    uint64_t scaleKL1RealSize = (kbL1Offset + MX_SCALE_K_L1_SIZE) > kSize_ ?
                                    (kSize_ - kbL1Offset) / WQGMM_MX_GROUP_SIZE :
                                    scaleKL1StandardLen;
    auto layoutScaleAL1 = MakeLayoutScaleAL1{}(mL1Len_, scaleKL1RealSize);
    tensorScaleAL1_ = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, fp8_e8m0_t>(
            Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::SCALE_AL1_OFFSET +
            scaleBufIdx_ * Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::L1_BUF_OFFSET),
        layoutScaleAL1);
    auto layoutScaleBL1 = MakeLayoutScaleBL1{}(scaleKL1RealSize, nL1Len_);
    tensorScaleBL1_ = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, fp8_e8m0_t>(
            Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::SCALE_BL1_OFFSET +
            scaleBufIdx_ * Blaze::Gemm::Block::Detail::MxWeightQuantGmmL1Layout::L1_BUF_OFFSET),
        layoutScaleBL1);
    CopyMxScalesToL1<uint64_t>(tensorScaleA, tensorScaleBGm_, tensorScaleAL1_, tensorScaleBL1_, mL1Len_, nL1Len_,
                               kbL1Offset / WQGMM_MX_GROUP_SIZE, scaleKL1RealSize, scaleBNOffset_);
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
__aicore__ inline BLAZE_WQGMM_MX_MIX_MMAD_CLASS::BlockMmad()
{
    static_assert(DEFERRED_UB, "Default construction requires deferred UB output");
    for (uint64_t i = 0; i < DOUBLE_BUFFER_COUNT; i++) {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + i);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + i);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
    }
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
template <bool FullKStages, typename TensorA_, typename TensorScaleA_, typename TensorL0C_>
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::ComputeTile(const TensorA_& tensorA,
                                                                  const TensorScaleA_& tensorScaleA,
                                                                  const TensorL0C_& tensorL0C)
{
    for (uint64_t kbGmOffset = 0; kbGmOffset < kSize_; kbGmOffset += kL1Size_, l1BufIdx_ ^= 1) {
        uint64_t kbL1RealSize = FullKStages ? kL1Size_ :
                                              ((kbGmOffset + kL1Size_) >= kSize_ ? kSize_ - kbGmOffset : kL1Size_);
        if (kbGmOffset % MX_SCALE_K_L1_SIZE == 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + scaleBufIdx_);
            CopyMxScaleGmToL1(tensorScaleA, kbGmOffset);
        }

        if (kbGmOffset % kAL1Size_ == 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + aL1BufIdx_);
            CopyAGmToL1(tensorA, kbGmOffset);
        }

        WaitAivToAic();
        ProcessTileL1(kbGmOffset, kbL1RealSize, tensorL0C);
        uint64_t nextKbGmOffset = kbGmOffset + kL1Size_;
        if (nextKbGmOffset % kAL1Size_ == 0 || nextKbGmOffset >= kSize_) {
            SetMTE1ToMTE2();
        }
        if (nextKbGmOffset % MX_SCALE_K_L1_SIZE == 0 || nextKbGmOffset >= kSize_) {
            SetScaleMTE1ToMTE2();
        }
        SetAicToAiv();
    }
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::WaitAivToAic()
{
    // Preserve second-AIV-first ordering with the existing Sync interface.
    if constexpr (MIX_CV_RATIO > 1U || !DEFERRED_UB) {
        Sync::WaitForVector<WQGMM_MX_SYNC_MODE, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + WQGMM_MX_FLAG_ID_MAX);
    }
    Sync::WaitForVector<WQGMM_MX_SYNC_MODE, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);
}

BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
__aicore__ inline void BLAZE_WQGMM_MX_MIX_MMAD_CLASS::SetAicToAiv()
{
    if constexpr (MIX_CV_RATIO > 1U || !DEFERRED_UB) {
        Sync::NotifyVector<WQGMM_MX_SYNC_MODE, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + WQGMM_MX_FLAG_ID_MAX);
    }
    Sync::NotifyVector<WQGMM_MX_SYNC_MODE, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
}

#undef BLAZE_WQGMM_MX_MIX_MMAD_TEMPLATE_PARAM
#undef BLAZE_WQGMM_MX_MIX_MMAD_CLASS

#endif

} // namespace Block
} // namespace Gemm
} // namespace Blaze
