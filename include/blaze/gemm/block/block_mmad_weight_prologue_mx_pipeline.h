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
 * \file block_mmad_weight_prologue_mx_pipeline.h
 * \brief MX grouped weight-pipeline BlockMmad specialization; shares storage and operand primitives.
 */
#pragma once

#include "blaze/gemm/block/block_mmad_decl.h"
#include "blaze/gemm/block/block_mmad_weight_prologue_mx.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/gemm/tile/tile_trait.h"
#include "blaze/gemm/utils/buffer_manager.h"
#include "blaze/gemm/utils/sync.h"

namespace Blaze {
namespace Gemm {

namespace Block {
using AscendC::HardEvent;
using AscendC::SetFlag;
using AscendC::TEventID;
using AscendC::WaitFlag;

template <uint32_t Mode_, bool IsSingleMultiSingle_, class ATypeTuple_, class LayoutATuple_, class BTypeTuple_,
          class LayoutBTuple_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_>
class BlockMmad<GroupedMatmulWithWeightQuantMxPipeline<Mode_, IsSingleMultiSingle_>, ATypeTuple_, LayoutATuple_,
                BTypeTuple_, LayoutBTuple_, CType_, LayoutC_, BiasType_, LayoutBias_>
    : private Detail::WeightPrologueMxBlockCommon<ATypeTuple_, BTypeTuple_, BiasType_> {
    using Common = Detail::WeightPrologueMxBlockCommon<ATypeTuple_, BTypeTuple_, BiasType_>;

public:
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
    using DispatchPolicy = GroupedMatmulWithWeightQuantMxPipeline<Mode_, IsSingleMultiSingle_>;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using L1TileShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using L0TileShape = asc::te::shape<int64_t, int64_t, int64_t>;

    static_assert(IsFp4<BType>(), "Weight Quant MX expects packed FP4 B");
    static_assert(sizeof(AType) == 1, "Weight Quant MX expects 8-bit A");
    static_assert(IsTrans<LayoutB>::value, "Weight Quant MX expects a transposed B layout");
    static_assert(AscendC::Std::is_same_v<ScaleAType, AscendC::fp8_e8m0_t> &&
                      AscendC::Std::is_same_v<ScaleBType, AscendC::fp8_e8m0_t>,
                  "Weight Quant MX expects E8M0 scales");

    using PipelineConfig = Detail::MxWeightPipelineConfig<DispatchPolicy, AType, BiasType>;
    template <typename TensorA_, typename TensorScaleA_, typename TensorScaleB_, typename TensorC_>
    __aicore__ inline void operator()(const TensorA_& tensorA, const TensorScaleA_& scaleA, const TensorScaleB_& scaleB,
                                      const TensorC_& tensorC, bool hasBias)
    {
        if constexpr (!(MODE == MxPipelineMode::ParameterDriven)) {
            const auto plan = MakePipelinePlan(tensorA, tensorC, hasBias);
            const auto& param = plan.block;
            const uint64_t offset = plan.wholeTile ? tileL0cSlot_ * ACCUMULATOR_REGION_BYTES : 0;
            auto ping = MakePipelineAccumulator(plan.leftM, plan.leftN, offset);
            auto pong = MakePipelineAccumulator(plan.rightM, plan.rightN, ACCUMULATOR_REGION_BYTES);
            for (uint64_t k = 0UL; k < param.kSize; k += param.kbL1Size) {
                const uint64_t realK = Min(param.kbL1Size, param.kSize - k);
                LoadPipelineStage(tensorA, scaleA, scaleB, param, k);
                if constexpr (!(MODE == MxPipelineMode::ParameterDriven)) {
                    Sync::WaitForVector<Sync::SYNC_MODE_INTRA, PIPE_MTE1>(SYNC_AIC_AIV_FLAG,
                                                                          !(MODE == MxPipelineMode::Aligned));
                }
                ProcessTileL1(k, realK, param, ping);
                if (plan.splitM || plan.splitN) {
                    ComputePipelineRemainder(plan, k, realK, tensorC, ping, pong);
                }
                ReleasePipelineStage(param, k + param.kbL1Size);
            }
            if (!plan.splitM && !plan.splitN) {
                CopyMxAccumulatorOutput(tensorC, ping);
            }
            if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
                if (plan.wholeTile) {
                    tileL0cSlot_ ^= 1;
                }
            }
        }
    }

    struct Params {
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
        uint16_t readyFlag{6};
        uint16_t freeFlag{8};
        bool seedWeightCredits{true};
        bool disableWeightL2{false};
        uint64_t problemM{0};
    };

    struct L1Offsets {
        static constexpr uint64_t l1BufferNum = DOUBLE_BUFFER_COUNT;
        uint64_t weightOffsets[QUADRUPLE_BUFFER_COUNT]{};
        uint64_t biasOffsets[QUADRUPLE_BUFFER_COUNT]{};
        uint64_t aOffsets[QUADRUPLE_BUFFER_COUNT]{};
        uint64_t scaleAOffsets[DOUBLE_BUFFER_COUNT]{};
        uint64_t scaleBOffsets[DOUBLE_BUFFER_COUNT]{};
    };

    __aicore__ static inline L1Offsets MakeL1Offsets(bool hasBias)
    {
        L1Offsets offsets{};
        for (uint64_t i = 0UL; i < DOUBLE_BUFFER_COUNT; ++i) {
            const uint64_t shift = hasBias && i == 0UL ? BIAS_L1_SINGLE_BUF_SIZE : 0UL;
            offsets.weightOffsets[i] = PipelineConfig::DOUBLE_B_L1_OFFSETS[i];
            offsets.biasOffsets[i] = PipelineConfig::DOUBLE_BIAS_L1_OFFSETS[i];
            offsets.aOffsets[i] = PipelineConfig::DOUBLE_A_L1_OFFSETS[i] + shift;
            offsets.scaleAOffsets[i] = PipelineConfig::DOUBLE_SCALE_A_L1_OFFSETS[i] + shift;
            offsets.scaleBOffsets[i] = PipelineConfig::DOUBLE_SCALE_B_L1_OFFSETS[i] + shift;
        }
        return offsets;
    }

    // Own the physical partition and tile defaults in BlockMmad, not in the kernel adapter.
    __aicore__ static inline Params MakeParams(const Params& inputs, bool hasBias)
    {
        Params result = inputs;
        if constexpr ((MODE == MxPipelineMode::ParameterDriven)) {
            constexpr uint64_t BIAS_BYTES = 4UL * PipelineConfig::KB;
            constexpr uint64_t L1_M = 256UL;
            constexpr uint64_t L1_N = 256UL;
            constexpr uint64_t K_STAGE = 256UL;
            constexpr uint64_t SCALE_WINDOW = 4096UL;
            const bool bias = hasBias;
            const uint64_t biasBytes = bias ? BIAS_BYTES : 0;
            constexpr uint64_t weightBytes = L1_M * K_STAGE;
            constexpr uint64_t l0K = K_STAGE / DOUBLE_BUFFER_COUNT;
            result.aGmAddr = inputs.aGmAddr;
            result.scaleAGmAddr = inputs.scaleAGmAddr;
            result.scaleBGmAddr = inputs.scaleBGmAddr;
            result.biasGmAddr = inputs.biasGmAddr;
            result.cGmAddr = inputs.cGmAddr;
            result.aBufferBytes = (128UL * PipelineConfig::KB) - biasBytes;
            result.bBufferBytes = weightBytes;
            result.l1TileShape = {L1_M, L1_N, K_STAGE, SCALE_WINDOW};
            result.l0TileShape = {L1_M, L1_N, l0K};
            result.l1BufferNum = DOUBLE_BUFFER_COUNT;
            result.hasBias = bias;
            result.readyFlag = PipelineConfig::READY_FLAG;
            result.freeFlag = PipelineConfig::FREE_FLAG;
            result.seedWeightCredits = false;
        }
        return result;
    }

    __aicore__ inline explicit BlockMmad(const Params& params) { Init(params); }

    __aicore__ inline explicit BlockMmad(uint64_t l1BufferStage = DispatchPolicy::WEIGHT_STAGES)
    {
        static_assert(!(MODE == MxPipelineMode::ParameterDriven),
                      "The original path requires explicit block parameters");
        if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            l1BufferStage_ = l1BufferStage == TRIPLE_BUFFER_COUNT ? TRIPLE_BUFFER_COUNT : DOUBLE_BUFFER_COUNT;
        }
        for (uint64_t i = 0UL; i < DOUBLE_BUFFER_COUNT; i++) {
            SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + i);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + i);
            if constexpr (!(MODE == MxPipelineMode::OperandTriple)) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
            }
        }
        if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            for (uint64_t i = 0UL; i < TRIPLE_BUFFER_COUNT; i++) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
            }
        }
    }

    __aicore__ inline ~BlockMmad()
    {
        if constexpr ((MODE == MxPipelineMode::ParameterDriven)) {
            AscendC::SetMMLayoutTransform(false);
        } else if constexpr ((MODE == MxPipelineMode::Aligned) || (MODE == MxPipelineMode::OperandTriple)) {
            // A fused successor reuses these event IDs, so consume every seeded credit before returning.
            for (uint64_t i = 0UL; i < DOUBLE_BUFFER_COUNT; ++i) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + i);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + i);
            }
            constexpr uint64_t operandSlots = MODE == MxPipelineMode::OperandTriple ? TRIPLE_BUFFER_COUNT :
                                                                                      DOUBLE_BUFFER_COUNT;
            for (uint64_t i = 0UL; i < operandSlots; ++i) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
            }
        } else if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            for (uint64_t i = 0UL; i < DOUBLE_BUFFER_COUNT; i++) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + i);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + i);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
            }
        }
    }

    template <typename TensorA_, typename TensorScaleA_, typename TensorScaleB_, typename TensorC_>
    __aicore__ inline void operator()(const TensorA_& tensorA, const TensorScaleA_& tensorScaleA,
                                      const TensorScaleB_& tensorScaleB, const TensorC_& tensorC)
    {
        RunBlock<false>(tensorA, tensorScaleA, tensorScaleB, tensorC);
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
        RunBlock<true>(tensorA, tensorScaleA, tensorScaleB, tensorC, kaL1Size, kbL1Size, l0KSize);
    }

    static constexpr uint64_t MX_GROUP_SIZE = MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE;

private:
    static constexpr auto MODE = static_cast<MxPipelineMode>(Mode_);
    struct SyncProtocol {
        static constexpr uint16_t MODE = Sync::SYNC_MODE_INTRA;
        static constexpr uint16_t AIV_READY_FLAG = 6U;
        static constexpr uint16_t AIC_FREE_FLAG = 8U;
        static constexpr uint16_t FLAG_ID_MAX = Sync::MIX_FLAG_ID_MAX;
    };

private:
    using L1Storage = typename Common::L1Storage;

private:
    static constexpr uint64_t ACCUMULATOR_REGION_BYTES = 128UL * 1024UL;
    static constexpr uint64_t CACHE_LINE_BYTES = 128UL;

    __aicore__ inline static bool IsScaleCacheLineAligned(uint64_t innerSize)
    {
        return innerSize % CACHE_LINE_BYTES == 0UL;
    }

    __aicore__ inline void Init(const Params& params)
    {
        constexpr uint32_t SCALE_K_INDEX = 3;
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
        if constexpr (MODE == MxPipelineMode::ParameterDriven) {
            l1Storage_.SetOffsets(MakeL1Offsets(params.hasBias));
        }
        readyFlag_ = params.readyFlag;
        freeFlag_ = params.freeFlag;
        disableWeightL2_ = params.disableWeightL2;
        problemM_ = params.problemM;
        kAL1Size_ = kL1Size_;
        InitBufferSlots(l1BaseN);
        if (params.seedWeightCredits) {
            for (uint16_t index = 0; index < l1BufferNum_; ++index) {
                Sync::NotifyVector<SyncProtocol::MODE, PIPE_MTE1>(freeFlag_, true);
            }
        }
        AscendC::SetMMLayoutTransform(true);
    }

    template <bool OverrideK, typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorC>
    __aicore__ inline void RunBlock(const TensorA& tensorA, const TensorScaleA& tensorScaleA,
                                    const TensorScaleB& tensorScaleB, const TensorC& tensorC, uint64_t kaL1Size = 0UL,
                                    uint64_t kbL1Size = 0UL, uint64_t l0KSize = 0UL)
    {
        if constexpr (OverrideK) {
            kAL1Size_ = kaL1Size;
            kL1Size_ = kbL1Size;
            kL0Size_ = l0KSize;
            l1Storage_.SetKSize(kL1Size_);
        }
        const auto& layoutA = tensorA.layout();
        const auto& layoutC = tensorC.layout();
        kSize_ = static_cast<uint64_t>(asc::te::get_total_column_shape(layoutA));
        mL1Len_ = static_cast<uint64_t>(asc::te::get_total_row_shape(layoutC));
        nL1Len_ = static_cast<uint64_t>(asc::te::get_total_column_shape(layoutC));
        kTileCount_ = CeilDiv(kSize_, kL1Size_);
        ProcessBlock(tensorA, tensorScaleA, tensorScaleB, tensorC);
    }

    __aicore__ inline void InitBufferSlots(uint64_t baseN)
    {
        for (uint32_t index = 0; index < l1BufferNum_; ++index) {
            uint8_t bufferId = BufferLayout::L1ADataBufferId(index);
            // A is protected independently so it can outlive an individual converted-B stage.
            bufferManager_.InitAL1(index, l1Storage_.AOffset(index), bufferId);
        }
        for (uint32_t index = 0; index < DOUBLE_BUFFER_COUNT; ++index) {
            uint32_t scaleASlot = SCALE_A_SLOT_BASE + index;
            uint32_t scaleBSlot = SCALE_B_SLOT_BASE + index;
            bufferManager_.InitBL1(scaleASlot, l1Storage_.ScaleAOffset(index),
                                   BufferLayout::L1BDataBufferId(scaleASlot));
            bufferManager_.InitBL1(scaleBSlot, l1Storage_.ScaleBOffset(index),
                                   BufferLayout::L1BDataBufferId(scaleBSlot));
        }
        bufferManager_.InitBT(Align16(baseN) * sizeof(float));
        bufferManager_.InitL0();
        bufferManager_.InitL0C();
        // Explicit slot IDs reserve 8..11 for converted-weight tail fills.
        // BT=12, L0C=13, L0 ping/pong=14/15.
    }

    __aicore__ static inline uint64_t CalcMxScaleWindowCols(int64_t kL1Offset, uint64_t kSize, uint64_t scaleKL1Size)
    {
        int64_t totalScaleCols = static_cast<int64_t>(Align64(kSize) / (MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE));
        int64_t scaleKOffset = kL1Offset / static_cast<int64_t>((MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE));
        if (scaleKOffset >= totalScaleCols) {
            return 0UL;
        }
        int64_t scaleWindowKLen = Min(static_cast<int64_t>(kSize) - kL1Offset, static_cast<int64_t>(scaleKL1Size));
        int64_t scaleWindowCols = static_cast<int64_t>(Align64(scaleWindowKLen) /
                                                       (MXFP_DIVISOR_SIZE / MXFP_MULTI_BASE_SIZE));
        return Min(scaleWindowCols, totalScaleCols - scaleKOffset);
    }

    template <typename TensorA, typename TensorAL1>
    __aicore__ static inline void CopyMxAGmToL1(const TensorA& tensorA, const TensorAL1& tensorAL1, int64_t kL1Offset,
                                                int64_t kL1Len, uint64_t mL1Len)
    {
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        auto gmBlockA = tensorA.slice(asc::te::make_coord(0, kL1Offset),
                                      asc::te::make_shape(static_cast<int64_t>(mL1Len), kL1Len));
        asc::te::copy(copyGM2L1, tensorAL1, gmBlockA);
        Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
    }

    template <typename TensorBL1>
    __aicore__ static inline void ClearMxConvertedWeightL1Tail(const TensorBL1& tensorBL1, uint64_t kL1Len,
                                                               uint64_t nL1Len)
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
            asc::te::make_shape(static_cast<int64_t>(kMmadLen - kPhysicalLen), static_cast<int64_t>(Align16(nL1Len))));
        Blaze::Gemm::Tile::PadMxKL1Base::PadZero(tailTensor, 1U, nL1Len, 0U);
    }

    template <typename TensorScaleA, typename TensorScaleB, typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void CopyMxScaleGmToL1(const TensorScaleA& tensorScaleA, const TensorScaleB& tensorScaleB,
                                             const TensorScaleAL1& tensorScaleAL1, const TensorScaleBL1& tensorScaleBL1,
                                             int64_t scaleKOffset, uint64_t scaleWindowCols)
    {
        auto copyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        auto gmBlockScaleA = tensorScaleA.slice(
            asc::te::make_coord(0, scaleKOffset),
            asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(scaleWindowCols)));
        asc::te::copy(copyScaleGM2L1, tensorScaleAL1, gmBlockScaleA);

        if constexpr (DispatchPolicy::SCALE_B_SOURCE == WeightPrologueMxScaleBSource::AIC) {
            auto gmBlockScaleB = tensorScaleB.slice(
                asc::te::make_coord(scaleKOffset, 0),
                asc::te::make_shape(static_cast<int64_t>(scaleWindowCols), static_cast<int64_t>(nL1Len_)));
            const bool disableScaleBL2 = disableWeightL2_ && mL1Len_ >= problemM_ &&
                                         IsScaleCacheLineAligned(scaleWindowCols);
            gmBlockScaleB.set_l2_cache_hint(disableScaleBL2 ? asc::te::cache_mode::disable :
                                                              asc::te::cache_mode::normal);
            asc::te::copy(copyScaleGM2L1, tensorScaleBL1, gmBlockScaleB);
        }
    }

    template <bool TailWeightLockOnly, typename TensorL0C, typename TensorAL1, typename TensorBL1,
              typename TensorScaleAL1, typename TensorScaleBL1, typename TensorBiasL1>
    __aicore__ inline void IterateMatmul(uint64_t kLoopIdx, const TensorL0C& tensorL0C, const TensorAL1& tensorAL1,
                                         const TensorBL1& tensorBL1, const TensorScaleAL1& tensorScaleAL1,
                                         const TensorScaleBL1& tensorScaleBL1, const TensorBiasL1& tensorBiasL1,
                                         uint64_t kL1Len, uint64_t kOffsetInAWindow, uint64_t kOffsetInScaleWindow,
                                         const BufferSlot& l1DataSlot, const BufferSlot& scaleASlot,
                                         const BufferSlot& scaleBSlot, const BufferSlot& weightSlot,
                                         const BufferSlot& l0cSlot)
    {
        uint64_t kL0Iter = CeilDiv(kL1Len, kL0Size_);
        for (uint64_t kL0Idx = 0UL; kL0Idx < kL0Iter; ++kL0Idx) {
            uint64_t kL0Offset = kL0Idx * kL0Size_;
            uint64_t realL0K = Min(kL1Len - kL0Offset, kL0Size_);
            uint64_t realL0KAligned = Align64(realL0K);
            uint64_t l0BufIdx = l0BufIdx_ & 1U;
            const BufferSlot l0Slot{bufferManager_.GetL0Slot(l0BufIdx).Addr(),
                                    static_cast<uint8_t>(L0_BUFFER_ID_BASE + l0BufIdx)};
            const BufferSlot btSlot{bufferManager_.GetBTSlot(0U).Addr(), BT_BUFFER_ID};
            uint64_t l0Offset = l0Slot.Addr();
            auto tensorAL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset),
                asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>(
                    mL1Len_, realL0KAligned));
            auto tensorBL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0b, ConvertedBType>(l0Offset),
                asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                                           AscendC::Std::Int<asc::te::c0_element<ConvertedBType>>>(realL0KAligned,
                                                                                                   nL1Len_));
            auto tensorBt = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::bias, float>(btSlot.Addr()),
                asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn, AscendC::Std::Int<asc::te::c0_element<float>>>(
                    int64_t{1L}, static_cast<int64_t>(Align16(nL1Len_))));
            bool needBias = hasBias_ && kLoopIdx == 0U && kL0Idx == 0U;
            {
                auto l1DataLock = l1DataSlot.LockMte1();
                auto scaleALock = scaleASlot.LockMte1();
                auto scaleBLock = scaleBSlot.LockMte1();
                auto l0Lock = l0Slot.LockMte1();
                asc::te::copy(
                    COPY_L1_TO_L0A_ATOM, tensorAL0,
                    tensorAL1.slice(
                        asc::te::make_coord(0, static_cast<int64_t>(kOffsetInAWindow + kL0Offset)),
                        asc::te::make_shape(static_cast<int64_t>(mL1Len_), static_cast<int64_t>(realL0KAligned))));
                if (!TailWeightLockOnly || Align32(kL1Len) != Align64(kL1Len)) {
                    auto weightLock = weightSlot.LockMte1();
                    CopyWeightL1ToL0(tensorBL0, tensorBL1, kL0Offset, realL0KAligned);
                } else {
                    CopyWeightL1ToL0(tensorBL0, tensorBL1, kL0Offset, realL0KAligned);
                }
                CopyScaleL1ToL0(tensorScaleAL1, tensorScaleBL1, kOffsetInScaleWindow + kL0Offset, realL0K, l0Offset);
                if (needBias) {
                    CopyMxBiasL1ToL0(tensorBt, tensorBiasL1, btSlot);
                }
            }
            auto mmadParams = MakeMmadParams(kLoopIdx, kL0Idx, kL0Iter, realL0K, needBias);
            ComputeMxMmad(mmadParams, tensorL0C, tensorAL0, tensorBL0, tensorBt, needBias, l0Slot, l0cSlot, btSlot);
            l0BufIdx_ ^= 1U;
        }
    }

    template <typename TensorBL0, typename TensorBL1>
    __aicore__ inline void CopyWeightL1ToL0(const TensorBL0& tensorBL0, const TensorBL1& tensorBL1, uint64_t kL0Offset,
                                            uint64_t realL0KAligned)
    {
        auto weightTile = tensorBL1.slice(
            asc::te::make_coord(static_cast<int64_t>(kL0Offset), 0),
            asc::te::make_shape(static_cast<int64_t>(realL0KAligned), static_cast<int64_t>(nL1Len_)));
        asc::te::copy(COPY_L1_TO_L0B_ATOM, tensorBL0, weightTile);
    }

    __aicore__ inline asc::te::mmad_params MakeMmadParams(uint64_t kLoopIdx, uint64_t kL0Idx, uint64_t kL0Iter,
                                                          uint64_t realL0K, bool needBias)
    {
        asc::te::mmad_params mmadParams;
        mmadParams.m = static_cast<uint16_t>(mL1Len_);
        mmadParams.k = static_cast<uint16_t>(Align64(realL0K));
        mmadParams.n = static_cast<uint16_t>(Align16(nL1Len_));
        mmadParams.unit_flag = (kLoopIdx + 1U == kTileCount_ && kL0Idx + 1U == kL0Iter) ?
                                   asc::te::unit_flag_mode::enable_update :
                                   asc::te::unit_flag_mode::enable_keep;
        mmadParams.init_with_zero = (kLoopIdx == 0U && kL0Idx == 0U && !needBias);
        return mmadParams;
    }

    template <typename TensorL0C, typename TensorAL0, typename TensorBL0, typename TensorBt>
    __aicore__ static inline void ComputeMxMmad(const asc::te::mmad_params& mmadParams, const TensorL0C& tensorL0C,
                                                const TensorAL0& tensorAL0, const TensorBL0& tensorBL0,
                                                const TensorBt& tensorBt, bool needBias, const BufferSlot& l0Slot,
                                                const BufferSlot& l0cSlot, const BufferSlot& btSlot)
    {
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
    }

    template <typename TensorBt, typename TensorBiasL1>
    __aicore__ static inline void CopyMxBiasL1ToL0(const TensorBt& tensorBt, const TensorBiasL1& tensorBiasL1,
                                                   const BufferSlot& btSlot)
    {
        auto btLock = btSlot.LockMte1();
        auto copyL12BT = asc::te::make_copy(asc::te::copy_l1_to_biastable{});
        asc::te::copy(copyL12BT, tensorBt, tensorBiasL1);
    }

    template <typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void CopyScaleL1ToL0(const TensorScaleAL1& tensorScaleAL1, const TensorScaleBL1& tensorScaleBL1,
                                           uint64_t kOffsetInScaleWindow, uint64_t realL0K, uint64_t l0Offset)
    {
        uint64_t realL0ScaleCols = CeilDiv(realL0K, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        uint64_t scaleKOffset = (kOffsetInScaleWindow / MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        Common::template CopyMxScaleToL0<ScaleAType, false>(tensorScaleAL1, l0Offset, mL1Len_, realL0ScaleCols, 0UL,
                                                            scaleKOffset);
        Common::template CopyMxScaleToL0<ScaleBType, true>(tensorScaleBL1, l0Offset, realL0ScaleCols, nL1Len_,
                                                           scaleKOffset, 0UL);
    }

    template <typename TensorC, typename TensorL0C>
    __aicore__ static inline void CopyMxAccumulatorOutput(const TensorC& tensorC, const TensorL0C& tensorL0C)
    {
        if constexpr (AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC>, asc::te::location::ub>) {
            auto copyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, Tile::CopyL0C2UBTraitMixSplitM{});
            asc::te::copy(copyL0C2UB.with(asc::te::l0c_to_ub_params{asc::te::unit_flag_mode::enable_update}), tensorC,
                          tensorL0C);
        } else {
            constexpr uint64_t FP32_64_AS_UINT64 = 0x42800000UL;
            auto copyL0C2GM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
            asc::te::copy(copyL0C2GM.with(asc::te::l0c_to_gm_params{asc::te::unit_flag_mode::enable_update}), tensorC,
                          tensorL0C, FP32_64_AS_UINT64);
        }
    }

    __aicore__ inline void PostProcess(bool releaseScaleBuffer, uint64_t l1BufIdx)
    {
        Sync::NotifyVector<SyncProtocol::MODE, PIPE_MTE1>(freeFlag_, true);
        l1BufIdx_ = (l1BufIdx + 1U) & l1BufferMask_;
        if (releaseScaleBuffer) {
            scaleBufIdx_ ^= 1U;
        }
    }

    struct OriginalWindow {
        uint64_t scaleIteration = 0UL;
        int64_t aStart = 0L;
        int64_t aLength = 0L;
        uint64_t scaleColumns = 0UL;
    };
    struct OriginalStage {
        uint64_t weightSlot;
        uint64_t scaleSlot;
        int64_t kOffset;
        int64_t kLength;
    };
    struct OriginalSlots {
        const BufferSlot& a;
        const BufferSlot& scaleA;
        const BufferSlot& scaleB;
        const BufferSlot& weight;
    };

    __aicore__ inline OriginalStage MakeOriginalStage(uint64_t index, OriginalWindow& window)
    {
        const int64_t k = static_cast<int64_t>(index) * static_cast<int64_t>(kL1Size_);
        if (k % static_cast<int64_t>(kAL1Size_) == 0) {
            window.aStart = k;
            window.aLength = Min(static_cast<int64_t>(kSize_) - k, static_cast<int64_t>(kAL1Size_));
        }
        if (window.scaleIteration == 0) {
            window.scaleColumns = CalcMxScaleWindowCols(k, kSize_, scaleKL1Size_);
        }
        return {l1BufIdx_, scaleBufIdx_, k, Min(static_cast<int64_t>(kSize_) - k, static_cast<int64_t>(kL1Size_))};
    }

    template <typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorAL1, typename TensorBL1,
              typename TensorScaleAL1, typename TensorScaleBL1>
    __aicore__ inline void LoadOriginalStage(const TensorA& a, const TensorScaleA& scaleA, const TensorScaleB& scaleB,
                                             const TensorAL1& aL1, const TensorBL1& bL1, const TensorScaleAL1& scaleAL1,
                                             const TensorScaleBL1& scaleBL1, const OriginalStage& stage,
                                             const OriginalWindow& window, const OriginalSlots& slots)
    {
        if (window.scaleIteration == 0) {
            auto lockA = slots.scaleA.LockMte2();
            auto lockB = slots.scaleB.LockMte2();
            CopyMxScaleGmToL1(scaleA, scaleB, scaleAL1, scaleBL1, stage.kOffset / static_cast<int64_t>(MX_GROUP_SIZE),
                              window.scaleColumns);
        }
        if (stage.kOffset == window.aStart) {
            auto lock = slots.a.LockMte2();
            CopyMxAGmToL1(a, aL1, window.aStart, window.aLength, mL1Len_);
        }
        if (Align32(stage.kLength) != Align64(stage.kLength)) {
            auto lock = slots.weight.LockMte2();
            ClearMxConvertedWeightL1Tail(bL1, stage.kLength, nL1Len_);
        }
        Sync::WaitForVector<SyncProtocol::MODE, PIPE_MTE1>(readyFlag_, true);
    }

    template <typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorL0C>
    __aicore__ inline void ComputeOriginalStage(uint64_t index, OriginalWindow& window, const TensorA& a,
                                                const TensorScaleA& scaleA, const TensorScaleB& scaleB,
                                                const TensorL0C& c, const BufferSlot& cSlot)
    {
        const auto stage = MakeOriginalStage(index, window);
        auto aL1 = l1Storage_.MakeATensor(aL1BufIdx_, mL1Len_, Align64(window.aLength));
        auto bL1 = l1Storage_.MakeWeightTensor(stage.weightSlot, 0, 0, Align16(nL1Len_), nL1Len_,
                                               Align64(stage.kLength));
        auto scaleAL1 = l1Storage_.MakeScaleATensor(stage.scaleSlot, mL1Len_, window.scaleColumns);
        auto scaleBL1 = l1Storage_.MakeScaleBTensor(stage.scaleSlot, window.scaleColumns, nL1Len_);
        auto biasL1 = l1Storage_.MakeBiasTensor(stage.weightSlot, nL1Len_);
        const BufferSlot weightSlot{0, static_cast<uint8_t>(WEIGHT_BUFFER_ID_BASE + stage.weightSlot)};
        OriginalSlots slots{bufferManager_.GetL1ASlot(aL1BufIdx_),
                            bufferManager_.GetL1BSlot(SCALE_A_SLOT_BASE + stage.scaleSlot),
                            bufferManager_.GetL1BSlot(SCALE_B_SLOT_BASE + stage.scaleSlot), weightSlot};
        LoadOriginalStage(a, scaleA, scaleB, aL1, bL1, scaleAL1, scaleBL1, stage, window, slots);
        IterateMatmul<true>(index, c, aL1, bL1, scaleAL1, scaleBL1, biasL1, stage.kLength,
                            stage.kOffset - window.aStart, window.scaleIteration * kL1Size_, slots.a, slots.scaleA,
                            slots.scaleB, slots.weight, cSlot);
        const bool release = (window.scaleIteration + 1U) * kL1Size_ >= scaleKL1Size_ || index + 1U == kTileCount_;
        if (stage.kOffset + stage.kLength >= window.aStart + window.aLength) {
            aL1BufIdx_ = (aL1BufIdx_ + 1U) & l1BufferMask_;
        }
        PostProcess(release, stage.weightSlot);
        window.scaleIteration = release ? 0U : window.scaleIteration + 1U;
    }

    template <typename TensorA, typename TensorScaleA, typename TensorScaleB, typename TensorC>
    __aicore__ inline void ProcessBlock(const TensorA& a, const TensorScaleA& scaleA, const TensorScaleB& scaleB,
                                        const TensorC& c)
    {
        const BufferSlot slot{bufferManager_.GetL0CSlot(0U).Addr(), L0C_BUFFER_ID};
        auto accumulator = MakePipelineAccumulator(mL1Len_, nL1Len_, slot.Addr());
        OriginalWindow window{};
        for (uint64_t index = 0UL; index < kTileCount_; ++index) {
            ComputeOriginalStage(index, window, a, scaleA, scaleB, accumulator, slot);
        }
        if constexpr (AscendC::Std::is_same_v<DispatchPolicy, GroupedMatmulFinalizeRoutingWithWeightQuantMx>) {
            // Wait for both AIVs before reusing the shared W8/output arena.
            Sync::WaitForVector<SyncProtocol::MODE, PIPE_FIX>(FINALIZE_ROUTING_OUTPUT_FREE_FLAG, true);
        }
        CopyMxAccumulatorOutput(c, accumulator);
    }

    using BufferLayout = BufferIdLayout<QUADRUPLE_BUFFER_COUNT, QUADRUPLE_BUFFER_COUNT, DOUBLE_BUFFER_COUNT>;
    static constexpr uint16_t FINALIZE_ROUTING_OUTPUT_FREE_FLAG = 3U;
    static constexpr uint32_t SCALE_A_SLOT_BASE = 0U;
    static constexpr uint32_t SCALE_B_SLOT_BASE = DOUBLE_BUFFER_COUNT;
    // Disjoint local lock IDs: A 0..3, scales 4..7, B 8..11, BT 12, L0C 13, L0 14..15.
    static constexpr uint8_t WEIGHT_BUFFER_ID_BASE = 8;
    static constexpr uint8_t BT_BUFFER_ID = 12;
    static constexpr uint8_t L0C_BUFFER_ID = 13;
    static constexpr uint8_t L0_BUFFER_ID_BASE = 14;

    static constexpr uint16_t DEFAULT_READY_FLAG = 6U;
    static constexpr uint16_t DEFAULT_FREE_FLAG = 8U;
    uint16_t readyFlag_{DEFAULT_READY_FLAG};
    uint16_t freeFlag_{DEFAULT_FREE_FLAG};
    uint64_t kSize_{0};
    uint64_t kL1Size_{0};
    uint64_t kAL1Size_{0};
    uint64_t aL1BufIdx_{0};
    uint64_t scaleKL1Size_{0};
    uint64_t kL0Size_{0};
    uint64_t mL1Len_{0};
    uint64_t nL1Len_{0};
    uint64_t kTileCount_{0};
    uint64_t l1BufIdx_{0};
    uint64_t scaleBufIdx_{0};
    uint64_t l0BufIdx_{0};
    uint64_t l1BufferNum_{DOUBLE_BUFFER_COUNT};
    uint64_t l1BufferMask_{DOUBLE_BUFFER_COUNT - 1U};
    bool hasBias_{false};
    bool disableWeightL2_{false};
    uint64_t problemM_{0UL};
    L1Storage l1Storage_;
    BufferManager<QUADRUPLE_BUFFER_COUNT, QUADRUPLE_BUFFER_COUNT, DOUBLE_BUFFER_COUNT> bufferManager_;

private:
    struct BlockMmadOffsetParam {
        uint64_t mL1Size;
        uint64_t kaL1Size;
        uint64_t kbL1Size;
        uint64_t l0KSize;
        uint64_t nL1Size;
        uint64_t kSize;
    };

    struct PipelinePlan {
        BlockMmadOffsetParam block{};
        uint64_t leftM;
        uint64_t rightM;
        uint64_t leftN;
        uint64_t rightN;
        bool splitM = false;
        bool splitN = false;
        bool wholeTile = false;
    };

    __aicore__ inline void ConfigureFullLoadA(BlockMmadOffsetParam& param)
    {
        if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            const uint64_t alignedM = CeilAlign(param.mL1Size, static_cast<uint64_t>(BLOCK_CUBE));
            fullLoadA_ = !hasBias_ && alignedM != 0 && param.kSize != 0 && param.kSize % L1_K_CONFIG_256 == 0 &&
                         param.kSize <= PipelineConfig::SCALE_WINDOW_K &&
                         param.kSize <=
                             (PipelineConfig::QUAD_A_STRIDE * DOUBLE_BUFFER_COUNT / sizeof(AType)) / alignedM;
            if (fullLoadA_) {
                param.kaL1Size = param.kSize;
                for (uint64_t i = 0UL; i < DOUBLE_BUFFER_COUNT; ++i) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
                }
            }
        }
    }

    template <typename TensorA_, typename TensorC_>
    __aicore__ inline PipelinePlan MakePipelinePlan(const TensorA_& tensorA, const TensorC_& tensorC, bool hasBias)
    {
        hasBias_ = hasBias;
        if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            if (hasBias_) {
                l1BufferStage_ = DOUBLE_BUFFER_COUNT;
            }
        }
        PipelinePlan plan{};
        auto& p = plan.block;
        p.mL1Size = asc::te::get_element<asc::te::attr_info::shape, asc::te::attr_info::row, 1>(tensorC.layout());
        p.kSize = asc::te::get_element<asc::te::attr_info::shape, asc::te::attr_info::column, 1>(tensorA.layout());
        p.nL1Size = asc::te::get_element<asc::te::attr_info::shape, asc::te::attr_info::column, 1>(tensorC.layout());
        CalcDynamicKBlock(p.mL1Size, p.nL1Size, p.kaL1Size, p.kbL1Size);
        constexpr uint64_t halfK = L1_K_CONFIG_256 / DOUBLE_BUFFER_COUNT;
        p.l0KSize = p.mL1Size <= halfK && p.nL1Size <= halfK ? L1_K_CONFIG_256 : halfK;
        ConfigureFullLoadA(p);
        ConfigureOutputSplit(plan);
        plan.leftM = plan.splitM ? CeilAlign(p.mL1Size / DOUBLE_BUFFER_COUNT, static_cast<uint64_t>(BLOCK_CUBE)) :
                                   p.mL1Size;
        plan.rightM = plan.splitM ? p.mL1Size - plan.leftM : p.mL1Size;
        plan.leftN = plan.splitN ? CeilAlign(p.nL1Size / DOUBLE_BUFFER_COUNT, static_cast<uint64_t>(BLOCK_CUBE)) :
                                   p.nL1Size;
        plan.rightN = plan.splitN ? p.nL1Size - plan.leftN : p.nL1Size;
        return plan;
    }

    __aicore__ inline void ConfigureOutputSplit(PipelinePlan& plan) const
    {
        const auto& p = plan.block;
        if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            plan.wholeTile = !hasBias_ && CeilAlign(p.mL1Size, static_cast<uint64_t>(BLOCK_CUBE)) *
                                                  CeilAlign(p.nL1Size, static_cast<uint64_t>(BLOCK_CUBE)) *
                                                  sizeof(float) <=
                                              ACCUMULATOR_REGION_BYTES;
            plan.splitM = !plan.wholeTile && !hasBias_ && p.mL1Size > MX_GROUP_SIZE && p.mL1Size <= L1_M &&
                          p.nL1Size <= L1_N && p.kbL1Size == L1_K_CONFIG_256 && p.kSize % L1_K_CONFIG_256 == 0;
        } else if constexpr ((MODE == MxPipelineMode::Aligned)) {
            // Keep both N halves cube-aligned, including balanced M and resplit N tails.
            plan.splitN = !hasBias_ && p.mL1Size > 0 && p.mL1Size <= L1_M && p.nL1Size > L1_N / DOUBLE_BUFFER_COUNT &&
                          p.nL1Size <= L1_N && p.nL1Size % (DOUBLE_BUFFER_COUNT * BLOCK_CUBE) == 0 &&
                          p.kbL1Size == L1_K_CONFIG_256 && p.kSize % L1_K_CONFIG_256 == 0;
        } else {
            plan.splitN = !hasBias_ && p.mL1Size > 0 && p.mL1Size < L1_M && p.nL1Size >= MX_GROUP_SIZE &&
                          p.nL1Size <= L1_N && p.nL1Size % BLOCK_CUBE == 0;
        }
    }

    __aicore__ inline auto MakePipelineAccumulator(uint64_t rows, uint64_t columns, uint64_t offset) const
    {
        auto layout = asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<L0C_C0>>(rows, columns);
        return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(offset), layout);
    }

    template <typename TensorA_, typename ScaleA_, typename ScaleB_>
    __aicore__ inline void LoadPipelineStage(const TensorA_& a, const ScaleA_& scaleA, const ScaleB_& scaleB,
                                             const BlockMmadOffsetParam& p, uint64_t offset)
    {
        const uint64_t window = PipelineConfig::ScaleWindow(hasBias_);
        if (offset % window == 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + scaleL1BufIdx_);
            CopyMxScaleGmToL1(scaleA, p, offset);
            if constexpr ((MODE == MxPipelineMode::Aligned)) {
                const uint64_t realScale = Min(window, p.kSize - offset) / MX_GROUP_SIZE;
                auto slice = scaleB.slice(asc::te::make_coord(offset / MX_GROUP_SIZE, 0),
                                          asc::te::make_shape(realScale, p.nL1Size));
                asc::te::copy(COPY_GM_TO_L1_ATOM, tensorScaleBL1_, slice);
            }
        }
        if (offset % p.kaL1Size == 0) {
            if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
                if (!fullLoadA_) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + aL1BufIdx_);
                }
            } else {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + aL1BufIdx_);
            }
            CopyAGmToL1(a, p, offset);
        }
    }

    template <typename TensorC_, typename TensorL0C_, typename TensorPong_>
    __aicore__ inline void ComputePipelineRemainder(const PipelinePlan& plan, uint64_t k, uint64_t realK,
                                                    const TensorC_& c, const TensorL0C_& ping, const TensorPong_& pong)
    {
        const bool last = k + realK == plan.block.kSize;
        if (last) {
            auto left = c.slice(asc::te::make_coord(0, 0), asc::te::make_shape(plan.leftM, plan.leftN));
            CopyMxAccumulatorOutput(left, ping);
        }
        if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            ProcessTileL1(k, realK, plan.block, pong, plan.leftM);
        } else {
            ProcessTileL1(k, realK, plan.block, pong, plan.leftN, 0);
        }
        if (last) {
            auto right = c.slice(asc::te::make_coord(plan.splitM ? plan.leftM : 0, plan.splitN ? plan.leftN : 0),
                                 asc::te::make_shape(plan.rightM, plan.rightN));
            CopyMxAccumulatorOutput(right, pong);
        }
    }

    __aicore__ inline void ReleasePipelineStage(const BlockMmadOffsetParam& p, uint64_t next)
    {
        if (next % p.kaL1Size == 0 || next >= p.kSize) {
            if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
                if (fullLoadA_) {
                    for (uint64_t i = 0UL; i < DOUBLE_BUFFER_COUNT; ++i) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + i);
                    }
                } else {
                    SetMTE1ToMTE2();
                }
            } else {
                SetMTE1ToMTE2();
            }
        }
        if (next % PipelineConfig::ScaleWindow(hasBias_) == 0 || next >= p.kSize) {
            SetScaleMTE1ToMTE2();
        }
        if constexpr (!(MODE == MxPipelineMode::ParameterDriven)) {
            Sync::NotifyVector<Sync::SYNC_MODE_INTRA, PIPE_MTE1>(SYNC_AIV_AIC_FLAG, !(MODE == MxPipelineMode::Aligned));
        }
        if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            bL1BufIdx_ = (l1BufferStage_ == TRIPLE_BUFFER_COUNT ? (bL1BufIdx_ + 1UL) % TRIPLE_BUFFER_COUNT :
                                                                  ((bL1BufIdx_ + 1UL) & 1UL));
        } else if constexpr ((MODE == MxPipelineMode::Aligned)) {
            bL1BufIdx_ ^= 1;
        } else {
            bL1BufIdx_ = (bL1BufIdx_ + 1) & ((PipelineConfig::WeightStages(hasBias_)) - 1);
        }
    }

    static constexpr uint64_t WQGMM_MX_GROUP_SIZE = MX_GROUP_SIZE;

    constexpr static int32_t C0_SIZE = asc::te::c0_element<AType>;
    constexpr static int32_t SCALE_C0 = 2;
    constexpr static int32_t L0C_C0 = 16;
    static constexpr uint64_t L1_M = 256UL;
    static constexpr uint64_t L1_N = 256UL;
    static constexpr uint64_t L1_K_CONFIG_512 = 512UL;
    static constexpr uint64_t L1_K_CONFIG_256 = 256UL;
    static constexpr uint64_t MX_SCALE_K_L1_SIZE = (MODE == MxPipelineMode::WeightQuad) ?
                                                       PipelineConfig::DEFAULT_SCALE_WINDOW_K :
                                                       PipelineConfig::SCALE_WINDOW_K;
    static constexpr uint64_t L1_K_DYNAMIC_CONFIG_N_THRESHOLD = L1_N >> 1UL;
    static constexpr uint64_t A_L1_MODEL_SINGLE_BUF_SIZE = 80UL * 1024UL;
    static constexpr uint64_t A_B_LOAD_BALANCE_FACTOR = 2UL;
    static constexpr uint64_t L1_K_DYNAMIC_CONFIG_M_THRESHOLD = (A_L1_MODEL_SINGLE_BUF_SIZE / sizeof(AType) /
                                                                 L1_K_CONFIG_512 / AscendC::BLOCK_CUBE) *
                                                                AscendC::BLOCK_CUBE;
    static constexpr AscendC::TEventID EVENT_IDS_MTE1_TO_MTE2 = 0;
    static constexpr AscendC::TEventID EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 = ((MODE == MxPipelineMode::Aligned) ||
                                                                          (MODE == MxPipelineMode::WeightQuad)) ?
                                                                             (2) :
                                                                             (3);
    static constexpr AscendC::TEventID EVENT_ID_MTE1_TO_MTE2 = ((MODE == MxPipelineMode::Aligned) ||
                                                                (MODE == MxPipelineMode::WeightQuad)) ?
                                                                   (4) :
                                                                   (5);
    static constexpr AscendC::TEventID EVENT_ID_MTE2_TO_MTE1 = 0;
    static constexpr AscendC::TEventID EVENT_ID_M_TO_MTE1 = 3;
    static constexpr AscendC::TEventID EVENT_ID_MTE1_TO_M = 3;
    static constexpr uint64_t SYNC_AIV_AIC_FLAG = PipelineConfig::READY_FLAG;
    static constexpr uint64_t SYNC_AIC_AIV_FLAG = PipelineConfig::FREE_FLAG;
    static constexpr uint64_t SCALE_AL1_OFFSET = PipelineConfig::DOUBLE_SCALE_A_L1_OFFSETS[0UL];
    static constexpr uint64_t SCALE_BL1_OFFSET = PipelineConfig::DOUBLE_SCALE_B_L1_OFFSETS[0UL];
    static constexpr uint64_t A_L1_OFFSET = PipelineConfig::DOUBLE_A_L1_OFFSETS[0UL];
    static constexpr uint64_t L1_BUF_OFFSET = PipelineConfig::DOUBLE_SCALE_A_L1_OFFSETS[1UL] - SCALE_AL1_OFFSET;
    static constexpr uint64_t A_L1_BUF_OFFSET = PipelineConfig::DOUBLE_A_L1_OFFSETS[1UL] - A_L1_OFFSET;
    static constexpr uint64_t A_L1_SINGLE_BUF_SIZE = 128UL * 1024UL;
    static constexpr uint64_t BIAS_L1_SINGLE_BUF_SIZE = PipelineConfig::BIAS_L1_BYTES;
    static constexpr uint64_t BIAS_L1_OFFSETS[DOUBLE_BUFFER_COUNT] = {PipelineConfig::DOUBLE_BIAS_L1_OFFSETS[0UL],
                                                                      PipelineConfig::DOUBLE_BIAS_L1_OFFSETS[1UL]};
    static constexpr uint64_t BIAS_TABLE_SLOT_SIZE = 2UL * 256UL * sizeof(float);
    static constexpr uint64_t L0_BUF_OFFSET = 32UL * 1024UL;
    static constexpr auto COPY_GM_TO_L1_ATOM = asc::te::make_copy(asc::te::copy_gm_to_l1{});
    static constexpr auto COPY_L1_TO_L0A_ATOM = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
    static constexpr auto COPY_L1_TO_L0B_ATOM = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
    static constexpr auto COPY_L1_TO_BT_ATOM = asc::te::make_copy(asc::te::copy_l1_to_biastable{});
    static constexpr auto COPY_L0C_TO_GM_ATOM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});

    using MakeLayoutAL1 = asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE>>;
    using MakeLayoutScaleAL1 = typename asc::te::frame_layout_format<asc::te::zz_layout_ptn,
                                                                     AscendC::Std::Int<SCALE_C0>>;
    using MakeLayoutScaleBL1 = typename asc::te::frame_layout_format<asc::te::nn_layout_ptn,
                                                                     AscendC::Std::Int<SCALE_C0>>;

    using TensorAL1 = decltype(asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, AType>(0UL),
        MakeLayoutAL1{}(static_cast<uint64_t>(BLOCK_CUBE), static_cast<uint64_t>(BLOCK_CUBE))));
    using TensorScaleAL1 = decltype(asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(0UL),
        MakeLayoutScaleAL1{}(static_cast<uint64_t>(BLOCK_CUBE), static_cast<uint64_t>(BLOCK_CUBE))));
    using TensorScaleBL1 = decltype(asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::l1, ScaleBType>(0UL),
        MakeLayoutScaleBL1{}(static_cast<uint64_t>(BLOCK_CUBE), static_cast<uint64_t>(BLOCK_CUBE))));
    uint64_t bL1BufIdx_ = 0UL;
    uint64_t scaleL1BufIdx_ = 0UL;
    TensorAL1 tensorAL1_;
    TensorScaleAL1 tensorScaleAL1_;
    TensorScaleBL1 tensorScaleBL1_;
    uint64_t scaleBL1Seq_ = 0UL;
    uint64_t tileL0cSlot_ = 0UL;
    bool fullLoadA_ = false;
    uint64_t l1BufferStage_{DOUBLE_BUFFER_COUNT};

    __aicore__ inline uint64_t GetAL1Offset(uint64_t bufferId) const
    {
        uint64_t offset = l1BufferStage_ == TRIPLE_BUFFER_COUNT ? PipelineConfig::TRIPLE_A_L1_OFFSETS[bufferId] :
                                                                  PipelineConfig::DOUBLE_A_L1_OFFSETS[bufferId];
        return offset +
               (l1BufferStage_ == DOUBLE_BUFFER_COUNT && hasBias_ && bufferId == 0 ? BIAS_L1_SINGLE_BUF_SIZE : 0UL);
    }

    __aicore__ inline uint64_t GetScaleAL1Offset(uint64_t bufferId) const
    {
        uint64_t offset = l1BufferStage_ == TRIPLE_BUFFER_COUNT ? PipelineConfig::TRIPLE_SCALE_A_L1_OFFSETS[bufferId] :
                                                                  PipelineConfig::DOUBLE_SCALE_A_L1_OFFSETS[bufferId];
        return offset +
               (l1BufferStage_ == DOUBLE_BUFFER_COUNT && hasBias_ && bufferId == 0 ? BIAS_L1_SINGLE_BUF_SIZE : 0UL);
    }
    __aicore__ inline uint64_t GetScaleBL1Offset(uint64_t bufferId) const
    {
        uint64_t offset = l1BufferStage_ == TRIPLE_BUFFER_COUNT ? PipelineConfig::TRIPLE_SCALE_B_L1_OFFSETS[bufferId] :
                                                                  PipelineConfig::DOUBLE_SCALE_B_L1_OFFSETS[bufferId];
        return offset +
               (l1BufferStage_ == DOUBLE_BUFFER_COUNT && hasBias_ && bufferId == 0 ? BIAS_L1_SINGLE_BUF_SIZE : 0UL);
    }

    struct L0SlicePlan {
        uint64_t m;
        uint64_t n;
        uint64_t mOffset = 0UL;
        uint64_t nOffset = 0UL;
        bool reuseA = false;
        bool reuseB = false;
        bool copyA = true;
        bool copyB = true;
        bool waitBefore = true;
        bool releaseAfter = true;
    };

    __aicore__ inline void ConfigureAReuse(L0SlicePlan& plan, const BlockMmadOffsetParam& p, uint64_t realK) const
    {
        constexpr uint64_t halfK = L1_K_CONFIG_256 / DOUBLE_BUFFER_COUNT;
        if constexpr ((MODE == MxPipelineMode::Aligned)) {
            plan.reuseA = !hasBias_ && plan.m > 0 && plan.m <= L1_M && plan.n <= halfK &&
                          p.nL1Size == DOUBLE_BUFFER_COUNT * plan.n && p.l0KSize == halfK && realK == L1_K_CONFIG_256;
            plan.copyA = !plan.reuseA || plan.nOffset == 0;
            plan.copyB = plan.mOffset == 0;
        } else {
            plan.reuseA = !hasBias_ && p.mL1Size > 0 && p.mL1Size <= L1_M && plan.n <= halfK &&
                          p.nL1Size == DOUBLE_BUFFER_COUNT * plan.n && p.l0KSize == halfK && realK == L1_K_CONFIG_256;
            plan.copyA = !plan.reuseA || plan.nOffset == 0;
        }
        plan.waitBefore = !plan.reuseA || plan.nOffset == 0;
        plan.releaseAfter = !plan.reuseA || plan.nOffset + plan.n == p.nL1Size;
    }

    __aicore__ inline void ConfigureBReuse(L0SlicePlan& plan, const BlockMmadOffsetParam& p, uint64_t realK,
                                           uint64_t storageM) const
    {
        constexpr uint64_t halfK = L1_K_CONFIG_256 / DOUBLE_BUFFER_COUNT;
        const uint64_t alignment = BLOCK_CUBE;
        plan.m = plan.mOffset != 0 ? p.mL1Size - plan.mOffset :
                                     (storageM < CeilAlign(p.mL1Size, alignment) ?
                                          CeilAlign(p.mL1Size / DOUBLE_BUFFER_COUNT, alignment) :
                                          p.mL1Size);
        plan.n = p.nL1Size;
        plan.reuseB = !hasBias_ && plan.m < p.mL1Size && plan.m <= halfK && p.l0KSize == halfK &&
                      realK == L1_K_CONFIG_256;
        plan.copyB = !plan.reuseB || plan.mOffset == 0;
        plan.waitBefore = plan.copyB;
        plan.releaseAfter = !plan.reuseB || plan.mOffset + plan.m == p.mL1Size;
    }

    template <typename TensorL0C_>
    __aicore__ inline L0SlicePlan MakeL0SlicePlan(const BlockMmadOffsetParam& p, uint64_t realK, const TensorL0C_& l0c,
                                                  uint64_t offset0, uint64_t offset1) const
    {
        L0SlicePlan plan{};
        plan.m = (MODE == MxPipelineMode::OperandTriple) ? p.mL1Size : asc::te::get_total_row_shape(l0c.layout());
        plan.n = asc::te::get_total_column_shape(l0c.layout());
        if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            plan.mOffset = offset0;
            ConfigureBReuse(plan, p, realK, asc::te::get_total_row_shape(l0c.layout()));
        } else {
            plan.nOffset = offset0;
            plan.mOffset = (MODE == MxPipelineMode::Aligned) ? offset1 : 0;
            ConfigureAReuse(plan, p, realK);
        }
        return plan;
    }

    __aicore__ inline uint64_t PipelineOperandOffset(bool split, bool second) const
    {
        const uint64_t stride = split ? L0_BUF_OFFSET / DOUBLE_BUFFER_COUNT : L0_BUF_OFFSET;
        return l0BufIdx_ * stride + (split && second ? L0_BUF_OFFSET : 0);
    }

    __aicore__ inline auto LoadPipelineOperandA(const L0SlicePlan& plan, const BlockMmadOffsetParam& p, uint64_t kb,
                                                uint64_t k, uint64_t realK)
    {
        const uint64_t offset = PipelineOperandOffset(plan.reuseB, plan.mOffset != 0);
        auto a = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0a, AType>(offset),
            asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>(plan.m,
                                                                                                              realK));
        const uint64_t scaleK = CeilDiv(realK, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        if (plan.copyA) {
            asc::te::copy(COPY_L1_TO_L0A_ATOM, a,
                          tensorAL1_.slice(asc::te::make_coord(plan.mOffset, (k + kb) % p.kaL1Size),
                                           asc::te::make_shape(plan.m, realK)));
            Common::template CopyMxScaleToL0<ScaleAType, false>(
                tensorScaleAL1_, offset, plan.m, scaleK, plan.mOffset,
                (((k + kb) % PipelineConfig::ScaleWindow(hasBias_) / MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE));
        }
        return a;
    }

    template <typename TensorBL1_>
    __aicore__ inline auto LoadPipelineOperandB(const L0SlicePlan& plan, const BlockMmadOffsetParam& p,
                                                const TensorBL1_& b, uint64_t kb, uint64_t k, uint64_t realK)
    {
        const uint64_t offset = PipelineOperandOffset(plan.reuseA, plan.nOffset != 0);
        auto result = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0b, AType>(offset),
            asc::te::make_frame_layout<asc::te::zn_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>(realK,
                                                                                                              plan.n));
        const uint64_t scaleK = CeilDiv(realK, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
        if (plan.copyB) {
            asc::te::copy(COPY_L1_TO_L0B_ATOM, result,
                          b.slice(asc::te::make_coord(k, plan.nOffset), asc::te::make_shape(realK, plan.n)));
            Common::template CopyMxScaleToL0<ScaleBType, true>(
                tensorScaleBL1_, offset, scaleK, plan.n,
                (((k + kb) % PipelineConfig::ScaleWindow(hasBias_) / MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE),
                plan.nOffset);
        }
        return result;
    }

    // Explicit stage events retain overlap for split operand reuse. Local scoped locks
    // serialized this path in regression tests; preserve the established event protocol.
    template <typename TensorL0C_, typename TensorAL0_, typename TensorBL0_>
    __aicore__ inline void IssuePipelineMmad(const L0SlicePlan& plan, const BlockMmadOffsetParam& p, uint64_t kb,
                                             uint64_t realKb, uint64_t k, uint64_t realK, const TensorL0C_& c,
                                             const TensorAL0_& a, const TensorBL0_& b)
    {
        const bool bias = hasBias_ && kb == 0 && k == 0;
        asc::te::mmad_params params;
        params.m = static_cast<uint16_t>(plan.m);
        params.n = static_cast<uint16_t>(plan.n);
        params.k = static_cast<uint16_t>(realK);
        params.unit_flag = kb + realKb >= p.kSize && k + p.l0KSize >= realKb ? asc::te::unit_flag_mode::enable_update :
                                                                               asc::te::unit_flag_mode::enable_keep;
        params.init_with_zero = (kb == 0 && k == 0) && !(bias);
        if (bias) {
            const uint64_t width = (MODE == MxPipelineMode::Aligned) ? plan.n : p.nL1Size;
            auto layout = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(
                1, CeilAlign(width, static_cast<uint64_t>(BLOCK_CUBE)));
            const uint64_t offset = (MODE == MxPipelineMode::OperandTriple) ?
                                        (PipelineConfig::DOUBLE_BIAS_L1_OFFSETS[(bL1BufIdx_)]) :
                                        BIAS_L1_OFFSETS[bL1BufIdx_];
            auto source = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, BiasType>(offset), layout);
            auto table = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::bias, float>(l0BufIdx_ * BIAS_TABLE_SLOT_SIZE), layout);
            asc::te::copy(COPY_L1_TO_BT_ATOM, table, source);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID_MTE1_TO_M);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID_MTE1_TO_M);
            auto atom = asc::te::make_mmad(asc::te::mmad_operation{}, Tile::MmadTraitMX{}).with(params);
            asc::te::mmad(atom, c, a, b, table);
        } else {
            SetFlag<HardEvent::MTE1_M>(EVENT_ID_MTE1_TO_M);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID_MTE1_TO_M);
            auto mxMmad = asc::te::make_mmad(asc::te::mmad_operation{}, Tile::MmadTraitMX{}).with(params);
            asc::te::mmad(mxMmad, c, a, b);
        }
    }

    __aicore__ inline auto MakePipelineWeightL1(const BlockMmadOffsetParam& p, uint64_t realK) const
    {
        uint64_t offset = 0UL;
        if constexpr ((MODE == MxPipelineMode::Aligned)) {
            offset = bL1BufIdx_ * L1_BUF_OFFSET;
        } else if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            offset = bL1BufIdx_ * (hasBias_ ? L1_BUF_OFFSET : PipelineConfig::QUAD_B_STRIDE);
        } else {
            offset = (l1BufferStage_ == TRIPLE_BUFFER_COUNT ? PipelineConfig::TRIPLE_B_L1_OFFSETS[(bL1BufIdx_)] :
                                                              PipelineConfig::DOUBLE_B_L1_OFFSETS[(bL1BufIdx_)]);
        }
        auto layout = asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE>>{}(realK,
                                                                                                         p.nL1Size);
        return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(offset), layout);
    }

    template <typename TensorL0C_>
    __aicore__ inline void ProcessTileL1(int64_t kbOffset, uint64_t kbL1RealSize, const BlockMmadOffsetParam& p,
                                         const TensorL0C_& c, uint64_t offset0 = 0UL, uint64_t offset1 = 0UL)
    {
        const auto plan = MakeL0SlicePlan(p, kbL1RealSize, c, offset0, offset1);
        const auto b = MakePipelineWeightL1(p, kbL1RealSize);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_MTE2_TO_MTE1);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_MTE2_TO_MTE1);
        for (uint64_t k = 0UL; k < kbL1RealSize; k += p.l0KSize) {
            const uint64_t realK = Min(p.l0KSize, kbL1RealSize - k);
            if (plan.waitBefore) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + l0BufIdx_);
            }
            const auto a = LoadPipelineOperandA(plan, p, kbOffset, k, realK);
            const auto operandB = LoadPipelineOperandB(plan, p, b, kbOffset, k, realK);
            IssuePipelineMmad(plan, p, kbOffset, kbL1RealSize, k, realK, c, a, operandB);
            if (plan.releaseAfter) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_TO_MTE1 + l0BufIdx_);
            }
            l0BufIdx_ ^= 1;
        }
    }

    __aicore__ inline void SetScaleMTE1ToMTE2()
    {
        if constexpr ((MODE == MxPipelineMode::Aligned) || (MODE == MxPipelineMode::OperandTriple)) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + scaleL1BufIdx_);
            scaleL1BufIdx_ ^= 1;
        } else if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MX_SCALE_MTE1_TO_MTE2 + scaleL1BufIdx_);
            scaleL1BufIdx_ ^= 1;
            ++scaleBL1Seq_;
        }
    }

    __aicore__ inline void SetMTE1ToMTE2()
    {
        if constexpr ((MODE == MxPipelineMode::Aligned) || (MODE == MxPipelineMode::WeightQuad)) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + aL1BufIdx_);
            aL1BufIdx_ ^= 1;
        } else if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_IDS_MTE1_TO_MTE2 + aL1BufIdx_);
            aL1BufIdx_ = (l1BufferStage_ == TRIPLE_BUFFER_COUNT ? (aL1BufIdx_ + 1UL) % TRIPLE_BUFFER_COUNT :
                                                                  ((aL1BufIdx_ + 1UL) & 1UL));
        }
    }

    __aicore__ inline uint64_t PipelineAL1Address() const
    {
        if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            return GetAL1Offset(aL1BufIdx_);
        } else {
            uint64_t base = A_L1_OFFSET;
            uint64_t stride = A_L1_BUF_OFFSET;
            uint64_t slot = aL1BufIdx_;
            if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
                if (!hasBias_) {
                    base = PipelineConfig::QUAD_A_BASE;
                    stride = PipelineConfig::QUAD_A_STRIDE;
                }
                slot = fullLoadA_ ? 0 : slot;
            }
            const uint64_t shift = hasBias_ && aL1BufIdx_ == 0 ? BIAS_L1_SINGLE_BUF_SIZE : 0;
            return base + slot * stride + shift;
        }
    }

    template <typename TensorA_>
    __aicore__ inline void CopyAGmToL1(const TensorA_& tensorA, const BlockMmadOffsetParam& param, int64_t kaGmOffset)
    {
        const int64_t realK = (kaGmOffset + param.kaL1Size) >= param.kSize ? param.kSize - kaGmOffset : param.kaL1Size;
        auto layout = MakeLayoutAL1{}(param.mL1Size, realK);
        auto source = tensorA.slice(asc::te::make_coord(0, kaGmOffset), asc::te::make_shape(param.mL1Size, realK));
        tensorAL1_ = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(PipelineAL1Address()),
                                          layout);
        asc::te::copy(COPY_GM_TO_L1_ATOM, tensorAL1_, source);
    }

    struct ScaleL1Offsets {
        uint64_t a;
        uint64_t b;
    };

    __aicore__ inline ScaleL1Offsets GetPipelineScaleAddresses() const
    {
        if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            return {GetScaleAL1Offset(scaleL1BufIdx_), GetScaleBL1Offset(scaleL1BufIdx_)};
        } else {
            if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
                if (!hasBias_) {
                    return {PipelineConfig::QUAD_SCALE_A_BASE + scaleL1BufIdx_ * PipelineConfig::QUAD_SCALE_STRIDE,
                            PipelineConfig::QUAD_SCALE_B_BASE + (scaleBL1Seq_ & (PipelineConfig::SCALE_STAGES - 1)) *
                                                                    PipelineConfig::QUAD_SCALE_STRIDE};
                }
            }
            const uint64_t shift = hasBias_ && scaleL1BufIdx_ == 0 ? BIAS_L1_SINGLE_BUF_SIZE : 0;
            return {SCALE_AL1_OFFSET + scaleL1BufIdx_ * L1_BUF_OFFSET + shift,
                    SCALE_BL1_OFFSET + scaleL1BufIdx_ * L1_BUF_OFFSET + shift};
        }
    }

    template <typename TensorScaleA_>
    __aicore__ inline void CopyMxScaleGmToL1(const TensorScaleA_& a, const BlockMmadOffsetParam& p, uint64_t offset)
    {
        const uint64_t window = PipelineConfig::ScaleWindow(hasBias_);
        const uint64_t realK = Min(window, p.kSize - offset) / WQGMM_MX_GROUP_SIZE;
        const auto addresses = GetPipelineScaleAddresses();
        tensorScaleAL1_ = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, fp8_e8m0_t>(addresses.a),
                                               MakeLayoutScaleAL1{}(p.mL1Size, realK));
        auto slice = a.slice(asc::te::make_coord(0, offset / WQGMM_MX_GROUP_SIZE),
                             asc::te::make_shape(p.mL1Size, realK));
        asc::te::copy(COPY_GM_TO_L1_ATOM, tensorScaleAL1_, slice);
        tensorScaleBL1_ = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, fp8_e8m0_t>(addresses.b),
                                               MakeLayoutScaleBL1{}(realK, p.nL1Size));
    }

    __aicore__ inline void CalcDynamicKBlock(uint64_t rows, uint64_t columns, uint64_t& ka, uint64_t& kb) const
    {
        if constexpr ((MODE == MxPipelineMode::ParameterDriven)) {
            return;
        }
        if constexpr ((MODE == MxPipelineMode::OperandTriple)) {
            if (l1BufferStage_ == TRIPLE_BUFFER_COUNT) {
                ka = L1_K_CONFIG_256;
                kb = L1_K_CONFIG_256;
                return;
            }
        }
        constexpr uint64_t halfK = L1_K_CONFIG_256 / DOUBLE_BUFFER_COUNT;
        kb = rows <= L1_K_DYNAMIC_CONFIG_M_THRESHOLD && columns <= L1_K_DYNAMIC_CONFIG_N_THRESHOLD ? L1_K_CONFIG_512 :
                                                                                                     L1_K_CONFIG_256;
        uint64_t actualA = A_L1_SINGLE_BUF_SIZE - (hasBias_ ? BIAS_L1_SINGLE_BUF_SIZE : 0);
        uint64_t balance = A_B_LOAD_BALANCE_FACTOR;
        if constexpr ((MODE == MxPipelineMode::WeightQuad)) {
            if (!hasBias_) {
                const uint64_t alignedN = CeilAlign(columns, static_cast<uint64_t>(BLOCK_CUBE));
                while (kb > halfK && alignedN * kb * sizeof(AType) > PipelineConfig::QUAD_B_STRIDE) {
                    kb >>= 1;
                }
                actualA = PipelineConfig::QUAD_A_STRIDE;
                balance = rows > halfK ? 1UL : A_B_LOAD_BALANCE_FACTOR;
            }
        }
        const uint64_t alignedM = CeilAlign(rows, static_cast<uint64_t>(BLOCK_CUBE));
        const uint64_t requested = CeilDiv(columns, alignedM * balance);
        const uint64_t modelLimit = (A_L1_MODEL_SINGLE_BUF_SIZE / sizeof(AType)) / (alignedM * kb);
        const uint64_t actualLimit = (actualA / sizeof(AType)) / (alignedM * kb);
        const uint64_t limit = Min(modelLimit, actualLimit);
        ka = Min(requested == 0 ? 1UL : requested, limit == 0 ? 1UL : limit) * kb;
    }
};

} // namespace Block
} // namespace Gemm
} // namespace Blaze
