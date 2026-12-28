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
 * \file block_mmad_qgmm_mx.h
 * \brief QGMM MX tensor_api block mmad implementation with independent kAL1 / kBL1 scheduling.
 */

#pragma once

#include "kernel_basic_intf.h"

#include "tensor_api/tensor.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_mmad_decl.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/gemm/tile/datamove.h"
#include "blaze/gemm/tile/tile_trait.h"

namespace Blaze {
namespace Gemm {
namespace Block {

template <uint64_t FullLoadMode_, bool AtomicAdd_, class ScheduleType_, bool IsDualLevel_, bool SplitOutput_,
          class AType_, class LayoutA_, class BType_, class LayoutB_, class CType_, class LayoutC_, class BiasType_,
          class LayoutBias_>
class BlockMmad<GroupedMatmulWithScaleMx<FullLoadMode_, AtomicAdd_, ScheduleType_, IsDualLevel_, SplitOutput_>, AType_,
                LayoutA_, BType_, LayoutB_, CType_, LayoutC_, BiasType_, LayoutBias_> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using LayoutA = LayoutA_;
    // LayoutB_ supports both legacy B layout input and tuple<LayoutB, LayoutScaleB> input.
    // The tuple form carries the scaleB GM layout, for example nn_layout_ptn for scale NZ.
    static constexpr bool isTuple = AscendC::Std::is_tuple_v<LayoutB_>;
    using LayoutBSelect = AscendC::Std::conditional_t<isTuple, LayoutB_, AscendC::Std::tuple<LayoutB_, LayoutB_>>;
    using LayoutB = typename AscendC::Std::tuple_element<0, LayoutBSelect>::type;
    using NDLayoutScaleB = AscendC::Std::conditional_t<IsTrans<LayoutB>::value, asc::te::scaleb_dn_layout_ptn,
                                                       asc::te::scaleb_nd_layout_ptn>;
    using LayoutScaleBSelect = AscendC::Std::conditional_t<isTuple, LayoutB_,
                                                           AscendC::Std::tuple<LayoutB, NDLayoutScaleB>>;
    using LayoutScaleB = typename AscendC::Std::tuple_element<1, LayoutScaleBSelect>::type;
    using LayoutC = LayoutC_;
    using BiasType = BiasType_;
    using LayoutBias = LayoutBias_;
    using DispatchPolicy = GroupedMatmulWithScaleMx<FullLoadMode_, AtomicAdd_, ScheduleType_, IsDualLevel_,
                                                    SplitOutput_>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using KZeroPadding = Tile::MxKZeroPaddingTrait<AType, LayoutA, BType, LayoutB>;

    static constexpr uint64_t K_ALIGN = KZeroPadding::K_ALIGNMENT;
    static constexpr bool NEED_K_ZERO_PADDING = K_ALIGN > 1;
    static constexpr bool TRANS_A = IsTrans<LayoutA>::value;
    static constexpr bool TRANS_B = IsTrans<LayoutB>::value;
    static constexpr bool IS_FP4_A = IsFp4<AType>();
    static constexpr bool IS_FP4_B = IsFp4<BType>();
    static constexpr bool IS_MX_A8W4 = IsFp8E4M3FN<AType>() && (IsFp4E2M1<BType>() || IsHif4<BType>()) &&
                                       IsNdExtLayout<LayoutA>() && IsZnLayout<LayoutB>() &&
                                       IsScaleBDnLayout<LayoutScaleB>();
    static constexpr bool HIF4_PRE_ALLOCATION = IsHif4<AType>() && IsHif4<BType>();
    static constexpr bool SUPPORTS_PREALLOCATION = !IsDualLevel_ && !IsHif4<AType>() && !IsHif4<BType>() &&
                                                   ((IsFp8<AType>() && IsFp8<BType>()) || (IS_FP4_A && IS_FP4_B));
    using ScaleAType = MxScaleType<AType>;
    using ScaleALayoutC0 = AscendC::Std::conditional_t<IsHif4<AType>(), asc::te::c0_element_half,
                                                       AscendC::Std::Int<SCALE_C0>>;
    using ScaleBType = MxScaleType<BType>;
    using ScaleBLayoutC0 = AscendC::Std::conditional_t<IsHif4<BType>(), asc::te::c0_element_half,
                                                       AscendC::Std::Int<SCALE_C0>>;
    static_assert(DOUBLE_BUFFER_COUNT == 2, "QGMM MX block mmad only supports double buffer.");
    static constexpr uint64_t SCALE_K_PAIR_SIZE = 2;
    static constexpr uint64_t SCALE_N_BLOCK = 16;
    static constexpr uint64_t MAX_SCALE_DMA_BLOCKS = 0xffffUL;
    static constexpr uint64_t SPLIT_M_ALIGN = 2;
    // 双级部分和生产路径单次 MMAD 的 M/N 基本块上限。
    static constexpr int64_t DUAL_LEVEL_L0_BASE_M = 128;
    static constexpr int64_t DUAL_LEVEL_L0_BASE_N = 128;
    static constexpr uint64_t CONCAT_N_FACTOR = 2UL;
    static constexpr uint16_t CONCAT_MATRIX_NUM = 2U;

    __aicore__ static constexpr bool SupportsDualLevelK(uint32_t segmentK, uint32_t scaleWindow)
    {
        return segmentK != 0 && segmentK % MXFP_DIVISOR_SIZE == 0 && scaleWindow >= segmentK &&
               scaleWindow % segmentK == 0 &&
               ElementsToBytes<AType>(DUAL_LEVEL_L0_BASE_M * segmentK) <=
                   AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT &&
               ElementsToBytes<BType>(DUAL_LEVEL_L0_BASE_N * segmentK) <= AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT;
    }

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        GM_ADDR scaleAGmAddr{nullptr};
        GM_ADDR scaleBGmAddr{nullptr};
    };

    struct L1Params {
        uint64_t kAL1;     // A matrix L1 K-axis split size.
        uint64_t kBL1;     // B matrix L1 K-axis split size.
        uint64_t scaleKL1; // Shared ScaleA/ScaleB L1 K-axis split size.
    };

    struct MmadParams {
        BlockShape tileShapeL0;
        L1Params l1Params;
        bool isBias;
        bool enableL0cPingPong;
        uint8_t l1BufferStage{DOUBLE_BUFFER_COUNT};
    };

    template <typename TensorScaleAL1, typename TensorScaleBL1>
    struct ScalePair {
        TensorScaleAL1 scaleA;
        TensorScaleBL1 scaleB;
    };

    __aicore__ inline BlockMmad()
    {
        if ASCEND_IS_AIV {
            return;
        }
#pragma unroll
        for (uint8_t i = 0; i < MTE1_MTE2_EVENT_ID_NUM; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_1);
        AscendC::SetMMLayoutTransform(true);
    }

    __aicore__ inline ~BlockMmad()
    {
        if ASCEND_IS_AIV {
            return;
        }
#pragma unroll
        for (uint8_t i = 0; i < MTE1_MTE2_EVENT_ID_NUM; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(i);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_1);
        AscendC::SetMMLayoutTransform(false);
    }

    __aicore__ inline void Init(const ProblemShape& problemShape, const MmadParams& params)
    {
        m_ = asc::te::get<MNK_M>(problemShape);
        n_ = asc::te::get<MNK_N>(problemShape);
        k_ = asc::te::get<MNK_K>(problemShape);
        kAL1_ = params.l1Params.kAL1;
        kBL1_ = params.l1Params.kBL1;
        baseM_ = asc::te::get<MNK_M>(params.tileShapeL0);
        baseN_ = asc::te::get<MNK_N>(params.tileShapeL0);
        baseK_ = asc::te::get<MNK_K>(params.tileShapeL0);
        isBias_ = params.isBias;
        enableL0cPingPong_ = params.enableL0cPingPong;
        l1BufferStage_ = params.l1BufferStage == TRIPLE_BUFFER_COUNT ? TRIPLE_BUFFER_COUNT : DOUBLE_BUFFER_COUNT;
        orderAL1BL1_ = kAL1_ >= kBL1_;
        scaleKL1_ = Max(params.l1Params.scaleKL1, 1UL);

        const uint64_t aMAlign = (IS_FP4_A && TRANS_A) ? CeilAlign(baseM_, C0_SIZE_A) : baseM_;
        aL1OneBuffer_ = ElementsToBytes<AType>(aMAlign * CeilAlign(kAL1_, MXFP_DIVISOR_SIZE));
        bL1OneBuffer_ = ElementsToBytes<BType>(baseN_ * CeilAlign(kBL1_, MXFP_DIVISOR_SIZE));
        concatBL1OneBuffer_ = ElementsToBytes<BType>(baseN_ * CONCAT_N_FACTOR * CeilAlign(kBL1_, MXFP_DIVISOR_SIZE));
        scaleKL1SpanA_ = MxScaleKLen<AType>(scaleKL1_);
        scaleKL1SpanB_ = MxScaleKLen<BType>(scaleKL1_);
        scaleAL1OneBuffer_ = baseM_ * scaleKL1SpanA_ * sizeof(ScaleAType);
        scaleBL1OneBuffer_ = baseN_ * scaleKL1SpanB_ * sizeof(ScaleBType);
        if (isBias_) {
            biasL1OneBuffer_ = baseN_ * sizeof(BiasType);
        }

        InitL1BufferOffsets();
    }

    __aicore__ inline void UpdateParamsForNextProblem(const ProblemShape& problemShape)
    {
        m_ = asc::te::get<MNK_M>(problemShape);
        n_ = asc::te::get<MNK_N>(problemShape);
        k_ = asc::te::get<MNK_K>(problemShape);
    }

private:
    static constexpr uint64_t SPLIT_OUTPUT_PANEL_N = 128UL;

    template <class Tensor_, uint32_t BufferCount, class PartialTiles_>
    struct PartialBuffers {
        const Tensor_ (&views)[BufferCount];
        uint64_t totalK;
        uint64_t segmentK;
    };

    static constexpr bool DUAL_LEVEL = DispatchPolicy::IS_DUAL_LEVEL;
    template <typename TensorAL1, typename TensorScaleAL1, typename CopyL12L0A, typename CopyL12L0ScaleA>
    __aicore__ inline auto CopyNoBiasAToL0(const TensorAL1& tensorAL1, const TensorScaleAL1& tensorBlockScaleAL1,
                                           const CopyL12L0A& copyL12L0A, const CopyL12L0ScaleA& copyL12L0ScaleA,
                                           uint64_t curM, uint64_t curKL0, uint64_t curKL0ScaleSpan,
                                           uint64_t scaleOffsetA, uint64_t kaL1Offset, uint64_t kL0Offset,
                                           uint64_t l0Offset)
    {
        auto tensorAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset),
            asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_A>>(curM, curKL0));
        auto tensorBlockAL1 = tensorAL1.slice(asc::te::make_coord(0, kaL1Offset + kL0Offset),
                                              asc::te::make_shape(curM, curKL0));
        asc::te::copy(copyL12L0A, tensorAL0, tensorBlockAL1);

        auto tensorScaleAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleAType>(l0Offset / GetScaleDivisor<AType>()),
            asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleALayoutC0>(curM, curKL0ScaleSpan));
        asc::te::copy(copyL12L0ScaleA, tensorScaleAL0,
                      tensorBlockScaleAL1.slice(asc::te::make_coord(0, scaleOffsetA),
                                                asc::te::make_shape(curM, curKL0ScaleSpan)));
        return tensorAL0;
    }

    template <typename TensorBL1, typename TensorScaleBL1, typename CopyL12L0B, typename CopyL12L0ScaleB>
    __aicore__ inline auto CopyNoBiasBToL0(const TensorBL1& tensorBL1, const TensorScaleBL1& tensorBlockScaleBL1,
                                           const CopyL12L0B& copyL12L0B, const CopyL12L0ScaleB& copyL12L0ScaleB,
                                           uint64_t curN, uint64_t curKL0, uint64_t curKL0ScaleBSpan,
                                           uint64_t scaleOffsetB, uint64_t kbL1Offset, uint64_t kL0Offset,
                                           uint64_t l0Offset)
    {
        auto tensorBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0b, BType>(l0Offset),
            asc::te::make_frame_layout<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE_B>>(curKL0, curN));
        auto tensorBlockBL1 = tensorBL1.slice(asc::te::make_coord(kbL1Offset + kL0Offset, 0),
                                              asc::te::make_shape(curKL0, curN));
        asc::te::copy(copyL12L0B, tensorBL0, tensorBlockBL1);

        auto tensorScaleBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(l0Offset / GetScaleDivisor<BType>()),
            asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleBLayoutC0>(curKL0ScaleBSpan, curN));
        asc::te::copy(copyL12L0ScaleB, tensorScaleBL0,
                      tensorBlockScaleBL1.slice(asc::te::make_coord(scaleOffsetB, 0),
                                                asc::te::make_shape(curKL0ScaleBSpan, curN)));
        return tensorBL0;
    }

    template <typename TensorL0C, typename TensorAL0, typename TensorBL0, typename MmadAtom>
    __aicore__ inline void RunNoBiasMmad(TensorL0C tensorL0C, TensorAL0 tensorAL0, TensorBL0 tensorBL0,
                                         MmadAtom mmADAtom, uint64_t curM, uint64_t curN, uint64_t curKL0,
                                         uint64_t absKOffset)
    {
        asc::te::mmad_params mmADParams;
        mmADParams.m = static_cast<uint16_t>(curM);
        mmADParams.k = static_cast<uint16_t>(curKL0);
        mmADParams.n = static_cast<uint16_t>(curN);
        mmADParams.unit_flag = (absKOffset + curKL0 >= k_) ? asc::te::unit_flag_mode::enable_update :
                                                             asc::te::unit_flag_mode::enable_keep;
        mmADParams.init_with_zero = (absKOffset == 0);
        asc::te::mmad(mmADAtom.with(mmADParams), tensorL0C, tensorAL0, tensorBL0);
    }

    template <typename TensorL0C, typename TensorAL1, typename TensorBL1, typename TensorScaleAL1,
              typename TensorScaleBL1>
    __aicore__ inline void IterateNoBias(TensorL0C tensorL0C, TensorAL1 tensorAL1, TensorBL1 tensorBL1,
                                         TensorScaleAL1 tensorScaleAL1, TensorScaleBL1 tensorScaleBL1, uint64_t curM,
                                         uint64_t curN, uint64_t curGmAKL1, uint64_t curGmBKL1, uint64_t absKStartA,
                                         uint64_t absKStartB, uint64_t kaL1Offset, uint64_t kbL1Offset)
    {
        uint64_t l1Ka = CeilAlign(curGmAKL1, K_ALIGN);
        uint64_t l1Kb = CeilAlign(curGmBKL1, K_ALIGN);
        uint64_t minPadKL1 = Min(l1Ka, l1Kb);
        uint64_t minGmKL1 = Min(curGmAKL1, curGmBKL1);
        uint64_t scaleBaseA = MxScaleKOffset<AType>(absKStartA % scaleKL1_);
        uint64_t scaleBaseB = MxScaleKOffset<BType>(absKStartB % scaleKL1_);
        auto tensorBlockScaleAL1 = tensorScaleAL1.slice(asc::te::make_coord(0, scaleBaseA),
                                                        asc::te::make_shape(curM, MxScaleKLen<AType>(curGmAKL1)));
        auto tensorBlockScaleBL1 = tensorScaleBL1.slice(asc::te::make_coord(scaleBaseB, 0),
                                                        asc::te::make_shape(MxScaleKLen<BType>(curGmBKL1), curN));
        auto copyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
        auto copyL12L0B = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        auto copyL12L0ScaleA = asc::te::make_copy(asc::te::copy_l1_to_l0scalea{});
        auto copyL12L0ScaleB = asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{});
        constexpr auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, Tile::MmadTraitMX{});
        const uint64_t halfL0Size = AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT;

        for (uint64_t kL0Offset = 0; kL0Offset < minGmKL1; kL0Offset += baseK_) {
            uint64_t curKL0 = (kL0Offset + baseK_ > minPadKL1) ? (minPadKL1 - kL0Offset) : baseK_;
            uint64_t absKOffset = absKStartA + kaL1Offset + kL0Offset;
            uint64_t scaleOffsetA = MxScaleKOffset<AType>(kaL1Offset + kL0Offset);
            uint64_t scaleOffsetB = MxScaleKOffset<BType>(kbL1Offset + kL0Offset);
            uint64_t curKL0ScaleSpan = MxScaleKLen<AType>(curKL0);
            uint64_t l0Offset = halfL0Size * (l0PingPong_ & 1UL);
            uint16_t mte1WaitMFlag = static_cast<uint16_t>((l0PingPong_ & 1UL) + M_MTE1_FLAG_0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);

            auto tensorAL0 = CopyNoBiasAToL0(tensorAL1, tensorBlockScaleAL1, copyL12L0A, copyL12L0ScaleA, curM, curKL0,
                                             curKL0ScaleSpan, scaleOffsetA, kaL1Offset, kL0Offset, l0Offset);
            auto tensorBL0 = CopyNoBiasBToL0(tensorBL1, tensorBlockScaleBL1, copyL12L0B, copyL12L0ScaleB, curN, curKL0,
                                             MxScaleKLen<BType>(curKL0), scaleOffsetB, kbL1Offset, kL0Offset, l0Offset);

            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 1UL);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 1UL);

            RunNoBiasMmad(tensorL0C, tensorAL0, tensorBL0, mmadAtom, curM, curN, curKL0, absKOffset);

            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);
            l0PingPong_++;
        }
    }

public:
    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorBias,
              typename TensorC>
    __aicore__ inline void operator()(const TensorA& gmA, const TensorB& gmB, const TensorScaleA& gmScaleA,
                                      const TensorScaleB& gmScaleB, const TensorBias& gmBias, const TensorC& gmC,
                                      const BlockShape& blockShape)
    {
        RunImpl(gmA, gmB, gmScaleA, gmScaleB, gmBias, gmC, blockShape);
    }

    template <class PartialTiles_, class TensorA_, class TensorB_, class TensorScaleA_, class TensorScaleB_,
              class TensorPartial_, uint32_t BufferCount, class Channel_>
    __aicore__ inline void operator()(const TensorA_& gmA, const TensorB_& gmB, const TensorScaleA_& gmScaleA,
                                      const TensorScaleB_& gmScaleB,
                                      const TensorPartial_ (&partialBuffers)[BufferCount], const BlockShape& blockShape,
                                      uint64_t totalK, uint64_t segmentK, Channel_& channel)
    {
        static_assert(DUAL_LEVEL, "Partial production requires the dual-level MX policy.");
        const int64_t rows = asc::te::get<MNK_M>(blockShape);
        const int64_t cols = asc::te::get<MNK_N>(blockShape);
        static_assert(AscendC::Std::is_same_v<asc::te::get_mem_location<TensorPartial_>, asc::te::location::ub>,
                      "Dual-level partial tensors must be located in UB.");
        using PartialType = asc::te::get_attribute_element_type<typename TensorPartial_::element_type*>;
        static_assert(AscendC::Std::is_same_v<PartialType, float>,
                      "Dual-level partial tensors must contain FP32 elements.");
        // Reuse the ordinary L1 traversal, carrying the caller-owned UB buffer views.
        const PartialBuffers<TensorPartial_, BufferCount, PartialTiles_> outputs{partialBuffers, totalK, segmentK};
        auto noBias = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(static_cast<__gm__ float*>(nullptr)),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1L, cols));
        // Both L1 strips cover one complete level0 segment.
        RunL1AOuter(gmA, gmB, gmScaleA, gmScaleB, noBias, outputs, rows, cols, &channel);
    }

    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorBias,
              typename TensorC>
    __aicore__ inline void operator()(const TensorA& gmA, const TensorB& gmB, const TensorScaleA& gmScaleA,
                                      const TensorScaleB& gmScaleB, const TensorBias& gmBias, const TensorC& ubPing,
                                      const TensorC& ubPong, const BlockShape& blockShape, uint64_t firstPanel)
    {
        static_assert(AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC>, asc::te::location::ub>,
                      "Panel output tensors must be located in UB.");
        RunImpl<true>(gmA, gmB, gmScaleA, gmScaleB, gmBias, ubPing, blockShape, &ubPong, firstPanel);
    }

    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorBias,
              typename TensorC>
    __aicore__ inline void operator()(const TensorA& gmA, const TensorB& gmBFirst, const TensorB& gmBSecond,
                                      const TensorScaleA& gmScaleA, const TensorScaleB& gmScaleBFirst,
                                      const TensorScaleB& gmScaleBSecond, const TensorBias& gmBias,
                                      const TensorC& ubCFirst, const TensorC& ubCSecond, const BlockShape& blockShape)
    {
        static_assert(AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC>, asc::te::location::ub>,
                      "Dual MMAD output tensors must be located in UB.");
        RunImpl(gmA, gmBFirst, gmScaleA, gmScaleBFirst, gmBias, ubCFirst, blockShape);
        RunImpl(gmA, gmBSecond, gmScaleA, gmScaleBSecond, gmBias, ubCSecond, blockShape);
    }

    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorUbC>
    __aicore__ inline void operator()(TensorA gmA, TensorB gmBLeft, TensorScaleA gmScaleA, TensorScaleB gmScaleBLeft,
                                      TensorUbC& ubC, const BlockShape& singleShape)
    {
        // Keep custom single-source views on their CopyConcatGM2L1 overloads.
        RunConcatN<false>(gmA, gmBLeft, gmBLeft, gmScaleA, gmScaleBLeft, gmScaleBLeft, ubC, singleShape);
    }

    // NZ/ZN weight layouts need both logical N halves as input tensors.  The
    // scheduler already has these two slices; passing them explicitly avoids
    // trying to address the right half relative to a left-half tensor view.
    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorUbC>
    __aicore__ inline void operator()(TensorA gmA, TensorB gmBLeft, TensorB gmBRight, TensorScaleA gmScaleA,
                                      TensorScaleB gmScaleBLeft, TensorScaleB gmScaleBRight, TensorUbC& ubC,
                                      const BlockShape& singleShape)
    {
        static_assert(IsWeightNz<LayoutB>::value, "Dual-source concatenation only supports NZ/ZN weight layouts.");
        RunConcatN<true>(gmA, gmBLeft, gmBRight, gmScaleA, gmScaleBLeft, gmScaleBRight, ubC, singleShape);
    }

    // Split concat-N execution so the AIC can compute the next tile while the
    // previous tile is still being consumed by the AIV epilogue.
    template <bool HasDualSource, typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB>
    __aicore__ inline void ComputeConcatN(TensorA gmA, TensorB gmBLeft, TensorB gmBRight, TensorScaleA gmScaleA,
                                          TensorScaleB gmScaleBLeft, TensorScaleB gmScaleBRight,
                                          const BlockShape& singleShape)
    {
        enablePreAllocation_ = false;
        const uint64_t curM = asc::te::get<MNK_M>(singleShape);
        const uint64_t curN = asc::te::get<MNK_N>(singleShape);
        const uint64_t concatN = curN * CONCAT_N_FACTOR;
        const uint64_t halfL0CSize = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT;
        const uint64_t l0cOffset = (l0cPingPong_ & 1UL) * halfL0CSize;
        const uint64_t l0cLayoutM = CeilAlign(curM, SPLIT_M_ALIGN);
        auto layoutL0C = asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_L0C>>{}(
            l0cLayoutM, concatN);
        auto tensorL0C = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(l0cOffset),
                                              layoutL0C);
        if (orderAL1BL1_) {
            RunConcatNWithAOuter<HasDualSource>(tensorL0C, gmA, gmBLeft, gmBRight, gmScaleA, gmScaleBLeft,
                                                gmScaleBRight, curM, curN, concatN);
        } else {
            RunConcatNWithBOuter<HasDualSource>(tensorL0C, gmA, gmBLeft, gmBRight, gmScaleA, gmScaleBLeft,
                                                gmScaleBRight, curM, curN, concatN);
        }
        pendingL0cOffset_ = l0cOffset;
        pendingL0cLayoutM_ = l0cLayoutM;
        pendingConcatN_ = concatN;
        hasPendingConcat_ = true;
        if (enableL0cPingPong_) {
            ++l0cPingPong_;
        }
    }

    template <typename TensorUbC>
    __aicore__ inline void FlushConcatN2Ub(TensorUbC& ubC)
    {
        if (!hasPendingConcat_) {
            return;
        }
        auto layoutL0C = asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_L0C>>{}(
            pendingL0cLayoutM_, pendingConcatN_);
        auto tensorL0C = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(pendingL0cOffset_),
                                              layoutL0C);
        CopyConcatL0C2SingleUb(ubC, tensorL0C, 0UL, 0UL);
        hasPendingConcat_ = false;
    }

private:
    template <class TensorA_, class TensorB_, class ScaleA_, class ScaleB_, class TensorPartial_, class Channel_>
    __aicore__ inline void RunDualLevelMicro(TensorA_ a, TensorB_ b, ScaleA_ sa, ScaleB_ sb, int64_t m, int64_t n,
                                             int64_t rows, int64_t cols, uint64_t segmentK, uint64_t scaleOffset,
                                             const TensorPartial_& partial, Channel_& channel)
    {
        // The last segment may be shorter than the configured K64-aligned segment.
        const uint64_t computeK = CeilAlign(segmentK, K_ALIGN);
        const uint64_t l0Slot = l0PingPong_ & 1UL;
        const uint64_t l0Offset = l0Slot * (AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + M_MTE1_FLAG_0);
        auto al0 = CopyNoBiasAToL0(a.slice(asc::te::make_coord(m, 0L), asc::te::make_shape(rows, computeK)),
                                   sa.slice(asc::te::make_coord(m, 0L), asc::te::make_shape(rows, scaleKL1SpanA_)),
                                   asc::te::make_copy(asc::te::copy_l1_to_l0a{}),
                                   asc::te::make_copy(asc::te::copy_l1_to_l0scalea{}), rows, computeK,
                                   MxScaleKLen<AType>(computeK), scaleOffset, 0, 0, l0Offset);
        auto bl0 = CopyNoBiasBToL0(b.slice(asc::te::make_coord(0L, n), asc::te::make_shape(computeK, cols)),
                                   sb.slice(asc::te::make_coord(0L, n), asc::te::make_shape(scaleKL1SpanB_, cols)),
                                   asc::te::make_copy(asc::te::copy_l1_to_l0b{}),
                                   asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{}), cols, computeK,
                                   MxScaleKLen<BType>(computeK), scaleOffset, 0, 0, l0Offset);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
        constexpr uint64_t L0C_TILE_BYTES = DUAL_LEVEL_L0_BASE_M * DUAL_LEVEL_L0_BASE_N * sizeof(float);
        // Three L0C slots keep Cube production ahead of the two UB consumer slots.
        constexpr uint64_t L0C_SLOTS = TRIPLE_BUFFER_COUNT;
        static_assert(L0C_TILE_BYTES * L0C_SLOTS <= AscendC::TOTAL_L0C_SIZE);
        auto c = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0c, float>(l0cPingPong_ % L0C_SLOTS * L0C_TILE_BYTES),
            asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_L0C>>(
                CeilAlign(rows, static_cast<int64_t>(SPLIT_M_ALIGN)), cols));
        auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, Tile::MmadTraitMX{});
        asc::te::mmad_params mmadParams{};
        mmadParams.m = static_cast<uint16_t>(rows);
        mmadParams.k = static_cast<uint16_t>(computeK);
        mmadParams.n = static_cast<uint16_t>(cols);
        mmadParams.unit_flag = asc::te::unit_flag_mode::enable_update;
        mmadParams.init_with_zero = true;
        asc::te::mmad(mmadAtom.with(mmadParams), c, al0, bl0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + M_MTE1_FLAG_0);
        ++l0PingPong_;
        // Credits protect UB reuse while allowing the next Cube MMAD to run.
        channel.Acquire();
        auto fixpipe = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, Tile::CopyL0C2UBTraitSplitM{});
        asc::te::copy(fixpipe.with(asc::te::l0c_to_ub_params(asc::te::unit_flag_mode::enable_update)), partial, c);
        ++l0cPingPong_;
        channel.Publish();
    }

    static constexpr bool
        IS_FINALIZE_ROUTING = AscendC::Std::is_same_v<ScheduleType_, Blaze::Gemm::KernelQgmmMxMixFinalizeRouting>;
    static constexpr uint64_t C0_SIZE_A = IS_FP4_A ? C0_SIZE_B4 : C0_SIZE_B8;
    static constexpr uint64_t C0_SIZE_B = IS_FP4_B ? C0_SIZE_B4 : C0_SIZE_B8;
    static constexpr uint8_t L1_OPERAND_NUM = 2;
    static constexpr uint8_t MTE1_MTE2_EVENT_ID_NUM = TRIPLE_BUFFER_COUNT * L1_OPERAND_NUM + SCALE_BUFFER_NUM;

    using MakeLayoutAL1 = AscendC::Std::conditional_t<
        TRANS_A, asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE_A>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_A>>>;
    using MakeLayoutBL1 = AscendC::Std::conditional_t<
        TRANS_B, asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE_B>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_B>>>;

    __aicore__ inline void InitL1BufferOffsets()
    {
        constexpr uint64_t halfL1Offset = AscendC::TOTAL_L1_SIZE >> 1;
        // These offsets serve ordinary MMAD. Concat computes its scale
        // offsets separately from concatBL1OneBuffer_ in CopyConcatScalesInL1.
        l1BufferAOffset_[0] = 0UL;
        l1BufferBOffset_[0] = aL1OneBuffer_;
        l1BufferAOffset_[1] = halfL1Offset;
        l1BufferBOffset_[1] = halfL1Offset + aL1OneBuffer_;
#pragma unroll
        for (int32_t bufferId = 0; bufferId < static_cast<int32_t>(SCALE_BUFFER_NUM); ++bufferId) {
            l1BufferScaleAOffset_[bufferId] = l1BufferBOffset_[bufferId] + bL1OneBuffer_;
            l1BufferScaleBOffset_[bufferId] = l1BufferScaleAOffset_[bufferId] + scaleAL1OneBuffer_;
            l1BufferBiasOffset_[bufferId] = l1BufferScaleBOffset_[bufferId] + scaleBL1OneBuffer_;
        }
        if (l1BufferStage_ == TRIPLE_BUFFER_COUNT) {
            l1BufferAOffset_[2] = l1BufferBiasOffset_[0] + biasL1OneBuffer_; // 2为l1BufferAOffset_数组的最后一位下标
            l1BufferBOffset_[2] = l1BufferBiasOffset_[1] + biasL1OneBuffer_; // 2为l1BufferBOffset_数组的最后一位下标
        }
    }

    __aicore__ inline uint64_t GetL1BufId(uint64_t loopCnt) const
    {
        return l1BufferStage_ == TRIPLE_BUFFER_COUNT ? loopCnt % TRIPLE_BUFFER_COUNT : (loopCnt & 1UL);
    }

    __aicore__ inline bool NeedBias(uint64_t absKOffset) const { return isBias_ && absKOffset == 0; }

    __aicore__ inline void UpdatePreAllocation(uint64_t curM, uint64_t curN)
    {
        constexpr uint64_t LARGE_TRANSFER_BYTES = 128UL * 1024UL;
        // mxfp4/mxfp8直接开启，hif4直接开启会有部分场景劣化，选择性开启
        if constexpr (SUPPORTS_PREALLOCATION) {
            enablePreAllocation_ = true;
            return;
        }
        if constexpr (HIF4_PRE_ALLOCATION) {
            const uint64_t aBytes = ElementsToBytes<AType>(curM * kAL1_);
            const uint64_t bBytes = ElementsToBytes<BType>(curN * kBL1_);
            enablePreAllocation_ = aBytes + bBytes <= LARGE_TRANSFER_BYTES;
            return;
        }
        if constexpr (!IS_MX_A8W4) {
            enablePreAllocation_ = false;
            return;
        }
        const uint64_t aBytes = ElementsToBytes<AType>(curM * Min(k_, kAL1_));
        const uint64_t bBytes = ElementsToBytes<BType>(curN * Min(k_, kBL1_));
        // Reuse the empirical thresholds from the A6 WeightQuantASWMxKernel::EnablePreAlloc in ops-transformer.
        // For large transfers and long K, later MTE2 requests compete with the current tile for outstanding slots.
        // For short K, issuing the next tile's transfers early keeps MTE2 busy between tiles.
        constexpr uint64_t SHORT_K_LIMIT = 1024UL;
        enablePreAllocation_ = aBytes + bBytes < LARGE_TRANSFER_BYTES || k_ <= SHORT_K_LIMIT;
    }

    template <typename TensorDst, typename TensorSrc>
    __aicore__ inline void CopyGmToL1WithPreAllocation(const TensorDst& dst, const TensorSrc& src)
    {
        if constexpr (!DUAL_LEVEL && (SUPPORTS_PREALLOCATION || IS_MX_A8W4 || HIF4_PRE_ALLOCATION)) {
            if (enablePreAllocation_) {
                auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                    Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
                asc::te::copy(copyGM2L1, dst, src);
                return;
            }
        }
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        asc::te::copy(copyGM2L1, dst, src);
    }

    template <typename TensorScaleA, typename TensorScaleB>
    __aicore__ inline auto CopyScalesInL1(const TensorScaleA& gmScaleA, const TensorScaleB& gmScaleB, uint64_t curM,
                                          uint64_t curN, uint64_t kL1Offset, uint64_t scaleL1BufId)
    {
        auto layoutScaleAL1 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleALayoutC0>(curM, scaleKL1SpanA_);
        auto tensorScaleAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(l1BufferScaleAOffset_[scaleL1BufId]),
            layoutScaleAL1);
        auto layoutScaleBL1 = asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleBLayoutC0>(scaleKL1SpanB_, curN);
        auto tensorScaleBL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleBType>(l1BufferScaleBOffset_[scaleL1BufId]),
            layoutScaleBL1);

        if (kL1Offset % scaleKL1_ == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_ * SCALE_BUFFER_NUM) +
                                                             scaleL1BufId);
            uint64_t curScaleKL1 = scaleKL1_;
            if (kL1Offset + curScaleKL1 > k_) {
                curScaleKL1 = k_ - kL1Offset;
            }
            auto gmBlockScaleA = gmScaleA.slice(asc::te::make_coord(0, MxScaleKOffset<AType>(kL1Offset)),
                                                asc::te::make_shape(curM, MxScaleKLen<AType>(curScaleKL1)));
            CopyGmToL1WithPreAllocation(tensorScaleAL1, gmBlockScaleA);

            auto gmBlockScaleB = gmScaleB.slice(asc::te::make_coord(MxScaleKOffset<BType>(kL1Offset), 0),
                                                asc::te::make_shape(MxScaleKLen<BType>(curScaleKL1), curN));
            CopyGmToL1WithPreAllocation(tensorScaleBL1, gmBlockScaleB);
        }
        return ScalePair<decltype(tensorScaleAL1), decltype(tensorScaleBL1)>{tensorScaleAL1, tensorScaleBL1};
    }

    template <typename TensorScaleA>
    __aicore__ inline auto PrepareConcatScalesInL1(TensorScaleA gmScaleA, uint64_t curM, uint64_t curN,
                                                   uint64_t kL1Offset, uint64_t scaleL1BufId)
    {
        const uint64_t concatN = curN * CONCAT_N_FACTOR;
        const uint64_t concatScaleAOffset = l1BufferBOffset_[scaleL1BufId] + concatBL1OneBuffer_;
        const uint64_t concatScaleBOffset = concatScaleAOffset + scaleAL1OneBuffer_;
        auto layoutScaleAL1 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleALayoutC0>(curM, scaleKL1SpanA_);
        auto tensorScaleAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(concatScaleAOffset), layoutScaleAL1);
        auto layoutScaleBL1 = asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleBLayoutC0>(scaleKL1SpanB_,
                                                                                                 concatN);
        auto tensorScaleBL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleBType>(concatScaleBOffset), layoutScaleBL1);

        if (kL1Offset % scaleKL1_ == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_ * SCALE_BUFFER_NUM) +
                                                             scaleL1BufId);
            uint64_t curScaleKL1 = scaleKL1_;
            if (kL1Offset + curScaleKL1 > k_) {
                curScaleKL1 = k_ - kL1Offset;
            }
            const uint64_t scaleOffset = MxScaleKOffset<AType>(kL1Offset);
            const uint64_t scaleSpan = MxScaleKLen<AType>(curScaleKL1);
            auto copyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
            auto gmBlockScaleA = gmScaleA.slice(asc::te::make_coord(0, scaleOffset),
                                                asc::te::make_shape(curM, scaleSpan));
            asc::te::copy(copyScaleGM2L1, tensorScaleAL1, gmBlockScaleA);
        }
        return ScalePair<decltype(tensorScaleAL1), decltype(tensorScaleBL1)>{tensorScaleAL1, tensorScaleBL1};
    }

    template <typename TensorScaleA, typename TensorScaleB>
    __aicore__ inline auto CopyConcatScalesInL1(TensorScaleA gmScaleA, TensorScaleB gmScaleBLeft, uint64_t curM,
                                                uint64_t curN, uint64_t kL1Offset, uint64_t scaleL1BufId)
    {
        auto scalePair = PrepareConcatScalesInL1(gmScaleA, curM, curN, kL1Offset, scaleL1BufId);
        if (kL1Offset % scaleKL1_ == 0) {
            const uint64_t curScaleKL1 = Min(scaleKL1_, k_ - kL1Offset);
            auto gmBlockScaleBLeft = gmScaleBLeft.slice(asc::te::make_coord(MxScaleKOffset<BType>(kL1Offset), 0),
                                                        asc::te::make_shape(MxScaleKLen<BType>(curScaleKL1), curN));
            auto copyConcatGM2L1 = asc::te::make_copy(Blaze::Gemm::Tile::CopyConcatGM2L1{});
            asc::te::copy(copyConcatGM2L1.with(Blaze::Gemm::Tile::CopyConcatGM2L1Params{n_, k_}), scalePair.scaleB,
                          gmBlockScaleBLeft);
        }
        return scalePair;
    }

    template <bool HasDualSource, typename TensorScaleA, typename TensorScaleB>
    __aicore__ inline auto CopyConcatScalesInL1(TensorScaleA gmScaleA, TensorScaleB gmScaleBLeft,
                                                TensorScaleB gmScaleBRight, uint64_t curM, uint64_t curN,
                                                uint64_t kL1Offset, uint64_t scaleL1BufId)
    {
        if constexpr (!HasDualSource || !IsWeightNz<LayoutB>::value) {
            return CopyConcatScalesInL1(gmScaleA, gmScaleBLeft, curM, curN, kL1Offset, scaleL1BufId);
        } else {
            // Weight NZ/ZN still has ND/DN MX scales. Reuse the multi-matrix
            // copy with the FULL scale-window layout and source half stride.
            if (curN % SCALE_N_BLOCK == 0 && scaleKL1SpanB_ / SCALE_K_PAIR_SIZE <= MAX_SCALE_DMA_BLOCKS &&
                (curN / SCALE_N_BLOCK) * (scaleKL1SpanB_ / SCALE_K_PAIR_SIZE) <= MAX_SCALE_DMA_BLOCKS) {
                return CopyConcatScalesInL1(gmScaleA, gmScaleBLeft, curM, curN, kL1Offset, scaleL1BufId);
            }
            auto scalePair = PrepareConcatScalesInL1(gmScaleA, curM, curN, kL1Offset, scaleL1BufId);

            if (kL1Offset % scaleKL1_ == 0) {
                const uint64_t curScaleKL1 = Min(scaleKL1_, k_ - kL1Offset);
                const uint64_t scaleOffset = MxScaleKOffset<BType>(kL1Offset);
                const uint64_t scaleSpan = MxScaleKLen<BType>(curScaleKL1);
                auto copyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
                auto gmBlockScaleBLeft = gmScaleBLeft.slice(asc::te::make_coord(scaleOffset, 0),
                                                            asc::te::make_shape(scaleSpan, curN));
                auto gmBlockScaleBRight = gmScaleBRight.slice(asc::te::make_coord(scaleOffset, 0),
                                                              asc::te::make_shape(scaleSpan, curN));
                auto tensorScaleBL1Left = scalePair.scaleB.slice(asc::te::make_coord(0, 0),
                                                                 asc::te::make_shape(scaleSpan, curN));
                auto tensorScaleBL1Right = scalePair.scaleB.slice(asc::te::make_coord(0, curN),
                                                                  asc::te::make_shape(scaleSpan, curN));
                // Fallback for a scale window outside the multi-copy
                // stride limits. Preserve the parent NN L1 layout.
                asc::te::copy(copyScaleGM2L1, tensorScaleBL1Left, gmBlockScaleBLeft);
                asc::te::copy(copyScaleGM2L1, tensorScaleBL1Right, gmBlockScaleBRight);
            }
            return scalePair;
        }
    }

    template <typename TensorA>
    __aicore__ inline auto CopyAInL1(const TensorA& gmA, uint64_t curM, uint64_t curGmAKL1, uint64_t aL1BufId,
                                     uint64_t kL1Offset)
    {
        const uint64_t l1K = CeilAlign(curGmAKL1, K_ALIGN);
        auto layoutAL1 = MakeLayoutAL1{}(curM, l1K);
        auto tensorAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, AType>(l1BufferAOffset_[aL1BufId]), layoutAL1);
        auto gmBlockA = gmA.slice(asc::te::make_coord(0, kL1Offset), asc::te::make_shape(curM, curGmAKL1));
        if constexpr (NEED_K_ZERO_PADDING) {
            Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
        }
        CopyGmToL1WithPreAllocation(tensorAL1, gmBlockA);
        return tensorAL1;
    }

    template <typename TensorB>
    __aicore__ inline auto CopyBInL1(const TensorB& gmB, uint64_t curN, uint64_t curGmBKL1, uint64_t bL1BufId,
                                     uint64_t kL1Offset)
    {
        const uint64_t l1K = CeilAlign(curGmBKL1, K_ALIGN);
        auto layoutBL1 = MakeLayoutBL1{}(l1K, curN);
        auto tensorBL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, BType>(l1BufferBOffset_[bL1BufId]), layoutBL1);
        auto gmBlockB = gmB.slice(asc::te::make_coord(kL1Offset, 0), asc::te::make_shape(curGmBKL1, curN));
        if constexpr (NEED_K_ZERO_PADDING) {
            Blaze::Gemm::Tile::PadMxKBL1::PadZero(tensorBL1, gmBlockB);
        }
        CopyGmToL1WithPreAllocation(tensorBL1, gmBlockB);
        return tensorBL1;
    }

    template <typename TensorB>
    __aicore__ inline auto CopyConcatBInL1(TensorB gmBLeft, uint64_t curN, uint64_t curGmBKL1, uint64_t bL1BufId,
                                           uint64_t kL1Offset)
    {
        const uint64_t l1K = CeilAlign(curGmBKL1, K_ALIGN);
        const uint64_t concatN = curN * CONCAT_N_FACTOR;
        auto layoutBL1 = MakeLayoutBL1{}(l1K, concatN);
        auto tensorBL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, BType>(l1BufferBOffset_[bL1BufId]), layoutBL1);
        auto gmBlockBLeft = gmBLeft.slice(asc::te::make_coord(kL1Offset, 0), asc::te::make_shape(curGmBKL1, curN));
        if constexpr (NEED_K_ZERO_PADDING) {
            Blaze::Gemm::Tile::PadMxKBL1::PadZero(tensorBL1, gmBlockBLeft);
        }
        // Preserve custom CopyConcatGM2L1 overloads for single-source views,
        // including callers that wrap an NZ/ZN tensor.
        auto copyConcatGM2L1 = asc::te::make_copy(Blaze::Gemm::Tile::CopyConcatGM2L1{});
        asc::te::copy(copyConcatGM2L1.with(Blaze::Gemm::Tile::CopyConcatGM2L1Params{n_, k_}), tensorBL1, gmBlockBLeft);
        return tensorBL1;
    }

    template <bool HasDualSource, typename TensorB>
    __aicore__ inline auto CopyConcatBInL1(TensorB gmBLeft, TensorB gmBRight, uint64_t curN, uint64_t curGmBKL1,
                                           uint64_t bL1BufId, uint64_t kL1Offset)
    {
        if constexpr (!HasDualSource || !IsWeightNz<LayoutB>::value) {
            return CopyConcatBInL1(gmBLeft, curN, curGmBKL1, bL1BufId, kL1Offset);
        } else {
            const uint64_t l1K = CeilAlign(curGmBKL1, K_ALIGN);
            const uint64_t concatN = curN * CONCAT_N_FACTOR;
            auto layoutBL1 = MakeLayoutBL1{}(l1K, concatN);
            auto tensorBL1 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l1, BType>(l1BufferBOffset_[bL1BufId]), layoutBL1);
            auto gmBlockBLeft = gmBLeft.slice(asc::te::make_coord(kL1Offset, 0), asc::te::make_shape(curGmBKL1, curN));
            auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
            auto tensorBL1Left = tensorBL1.slice(asc::te::make_coord(0, 0), asc::te::make_shape(l1K, curN));
            auto tensorBL1Right = tensorBL1.slice(asc::te::make_coord(0, curN), asc::te::make_shape(l1K, curN));
            auto gmBlockBRight = gmBRight.slice(asc::te::make_coord(kL1Offset, 0),
                                                asc::te::make_shape(curGmBKL1, curN));
            if constexpr (NEED_K_ZERO_PADDING) {
                Blaze::Gemm::Tile::PadMxKBL1::PadZero(tensorBL1Left, gmBlockBLeft);
                Blaze::Gemm::Tile::PadMxKBL1::PadZero(tensorBL1Right, gmBlockBRight);
            }
            // The GM tensors already use the NZ/ZN physical layout. Copy the two halves independently into two
            // slices of the concatenated L1 tensor, preserving the source layout.
            asc::te::copy(copyGM2L1, tensorBL1Left, gmBlockBLeft);
            asc::te::copy(copyGM2L1, tensorBL1Right, gmBlockBRight);
            return tensorBL1;
        }
    }

    template <typename TensorBias>
    __aicore__ inline auto CopyBiasInL1(const TensorBias& gmBias, uint64_t curN, uint64_t biasBufId, bool needCopyBias)
    {
        uint64_t biasNAlign = CeilAlign(curN, BLOCK_CUBE);
        auto layoutBiasL1 = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1UL, biasNAlign);
        auto tensorBiasL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, BiasType>(l1BufferBiasOffset_[biasBufId]), layoutBiasL1);
        if (isBias_ && needCopyBias) {
            CopyGmToL1WithPreAllocation(tensorBiasL1, gmBias);
        }
        return tensorBiasL1;
    }

    template <class TensorA_, class TensorB_, class ScaleA_, class ScaleB_, class TensorPartial_, uint32_t BufferCount,
              class PartialTiles_, class Channel_>
    __aicore__ inline void IterateDualLevel(TensorA_ tensorAL1, TensorB_ tensorBL1, ScaleA_ tensorScaleAL1,
                                            ScaleB_ tensorScaleBL1, uint64_t curM, uint64_t curN, uint64_t kStart,
                                            uint64_t segmentK,
                                            const PartialBuffers<TensorPartial_, BufferCount, PartialTiles_>& outputs,
                                            Channel_& channel)
    {
        // L1 strips remain resident across the entire producer K loop.
        PartialTiles_ partials(curM, curN);
        typename PartialTiles_::Tile partial;
        while (partials.Next(partial)) {
            const auto& buffer = outputs.views[channel.BufferIndex()];
            auto target = buffer.slice(asc::te::make_coord(0L, 0L),
                                       asc::te::make_shape(CeilAlign(partial.rows, static_cast<int64_t>(SPLIT_M_ALIGN)),
                                                           DUAL_LEVEL_L0_BASE_N));
            RunDualLevelMicro(tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, partial.m, partial.n, partial.rows,
                              partial.cols, segmentK, MxScaleKOffset<AType>(kStart % scaleKL1_), target, channel);
        }
    }

    template <typename OutputPair, typename TensorA, typename TensorB, typename TensorScaleB>
    __aicore__ inline void IterateSplitOutput(const OutputPair& outputs, const TensorA& a, const TensorB& b,
                                              const TensorScaleB& scales, uint64_t curM, uint64_t curN, uint64_t curK,
                                              uint64_t bKOffset, uint64_t scaleKOffset, uint64_t l0Offset,
                                              uint64_t absKOffset)
    {
        const uint64_t halfN = curN / DOUBLE_BUFFER_COUNT;
        const uint64_t halfBBytes = ElementsToBytes<BType>(curK * halfN);
        constexpr auto copyB = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        constexpr auto copyScaleB = asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{});
        constexpr auto mm = asc::te::make_mmad(asc::te::mmad_operation{}, Tile::MmadTraitMX{});
        constexpr auto copyC = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
        asc::te::mmad_params params;
        params.m = static_cast<uint16_t>(curM);
        params.k = static_cast<uint16_t>(curK);
        params.n = static_cast<uint16_t>(halfN);
        params.unit_flag = absKOffset + curK >= k_ ? asc::te::unit_flag_mode::enable_update :
                                                     asc::te::unit_flag_mode::enable_keep;
        params.init_with_zero = absKOffset == 0;
        for (uint64_t part = 0; part < DOUBLE_BUFFER_COUNT; ++part) {
            const uint64_t nOffset = part * halfN;
            const uint64_t bOffset = l0Offset + part * halfBBytes;
            auto bL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0b, BType>(bOffset),
                asc::te::make_frame_layout<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE_B>>(curK, halfN));
            asc::te::copy(copyB, bL0,
                          b.slice(asc::te::make_coord(bKOffset, nOffset), asc::te::make_shape(curK, halfN)));
            auto scaleL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(bOffset / GetScaleDivisor<BType>()),
                asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleBLayoutC0>(MxScaleKLen<BType>(curK), halfN));
            asc::te::copy(copyScaleB, scaleL0,
                          scales.slice(asc::te::make_coord(scaleKOffset, nOffset),
                                       asc::te::make_shape(MxScaleKLen<BType>(curK), halfN)));
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 1UL);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 1UL);
            auto accum = AscendC::Std::get<0>(outputs).slice(asc::te::make_coord(0UL, nOffset),
                                                             asc::te::make_shape(curM, halfN));
            asc::te::mmad(mm.with(params), accum, a, bL0);
            if (params.unit_flag == asc::te::unit_flag_mode::enable_update) {
                auto output = AscendC::Std::get<1>(outputs).slice(asc::te::make_coord(0UL, nOffset),
                                                                  asc::te::make_shape(curM, halfN));
                asc::te::copy(copyC.with(asc::te::l0c_to_gm_params(asc::te::unit_flag_mode::enable_update)), output,
                              accum);
            }
        }
    }

    template <typename TensorL0C, typename TensorAL1, typename TensorBL1, typename TensorScaleAL1,
              typename TensorScaleBL1, typename TensorBiasL1>
    __aicore__ inline void Iterate(TensorL0C tensorL0C, TensorAL1 tensorAL1, TensorBL1 tensorBL1,
                                   TensorScaleAL1 tensorScaleAL1, TensorScaleBL1 tensorScaleBL1,
                                   TensorBiasL1 tensorBiasL1, uint64_t curM, uint64_t curN, uint64_t curGmAKL1,
                                   uint64_t curGmBKL1, uint64_t scaleL1BufId, uint64_t absKStartA, uint64_t absKStartB,
                                   uint64_t kaL1Offset, uint64_t kbL1Offset)
    {
        uint64_t l1Ka = CeilAlign(curGmAKL1, K_ALIGN);
        uint64_t l1Kb = CeilAlign(curGmBKL1, K_ALIGN);

        // Match the actual A/B L1 layouts built by conditional MX K padding, especially for split-K tails.
        uint64_t minPadKL1 = Min(l1Ka, l1Kb);
        uint64_t minGmKL1 = Min(curGmAKL1, curGmBKL1);
        uint64_t scaleBaseA = MxScaleKOffset<AType>(absKStartA % scaleKL1_);
        uint64_t scaleBaseB = MxScaleKOffset<BType>(absKStartB % scaleKL1_);
        auto tensorBlockScaleAL1 = tensorScaleAL1.slice(asc::te::make_coord(0, scaleBaseA),
                                                        asc::te::make_shape(curM, MxScaleKLen<AType>(curGmAKL1)));
        auto tensorBlockScaleBL1 = tensorScaleBL1.slice(asc::te::make_coord(scaleBaseB, 0),
                                                        asc::te::make_shape(MxScaleKLen<BType>(curGmBKL1), curN));
        uint64_t biasNAlign = CeilAlign(curN, BLOCK_CUBE);
        auto layoutBt = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1UL, biasNAlign);
        auto tensorBt = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::bias, float>(baseN_ * scaleL1BufId * sizeof(float)), layoutBt);

        auto copyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
        auto copyL12L0B = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        auto copyL12L0ScaleA = asc::te::make_copy(asc::te::copy_l1_to_l0scalea{});
        auto copyL12L0ScaleB = asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{});
        auto copyL12BT = asc::te::make_copy(asc::te::copy_l1_to_biastable{});
        constexpr auto mmadAtom = asc::te::make_mmad(asc::te::mmad_operation{}, Tile::MmadTraitMX{});
        const uint64_t halfL0Size = AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT;

        // Walk the current L1 K strip in baseK L0 tiles, copying A/B/scale to L0 before each MMAD.
        for (uint64_t kL0Offset = 0; kL0Offset < minGmKL1; kL0Offset += baseK_) {
            uint64_t curKL0 = (kL0Offset + baseK_ > minPadKL1) ? (minPadKL1 - kL0Offset) : baseK_;
            uint64_t absKOffset = absKStartA + kaL1Offset + kL0Offset;
            uint64_t scaleOffsetA = MxScaleKOffset<AType>(kaL1Offset + kL0Offset);
            uint64_t scaleOffsetB = MxScaleKOffset<BType>(kbL1Offset + kL0Offset);
            uint64_t curKL0ScaleSpan = MxScaleKLen<AType>(curKL0);
            uint64_t curKL0ScaleBSpan = MxScaleKLen<BType>(curKL0);
            bool needBiasThisIter = NeedBias(absKOffset);
            uint64_t l0Offset = halfL0Size * (l0PingPong_ & 1UL);
            uint16_t mte1WaitMFlag = static_cast<uint16_t>((l0PingPong_ & 1UL) + M_MTE1_FLAG_0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);

            auto tensorAL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset),
                asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_A>>(curM, curKL0));
            auto tensorBlockAL1 = tensorAL1.slice(asc::te::make_coord(0, kaL1Offset + kL0Offset),
                                                  asc::te::make_shape(curM, curKL0));
            asc::te::copy(copyL12L0A, tensorAL0, tensorBlockAL1);

            auto tensorScaleAL0 = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleAType>(l0Offset / GetScaleDivisor<AType>()),
                asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleALayoutC0>(curM, curKL0ScaleSpan));
            asc::te::copy(copyL12L0ScaleA, tensorScaleAL0,
                          tensorBlockScaleAL1.slice(asc::te::make_coord(0, scaleOffsetA),
                                                    asc::te::make_shape(curM, curKL0ScaleSpan)));

            if constexpr (AscendC::Std::is_tuple_v<TensorL0C>) {
                IterateSplitOutput(tensorL0C, tensorAL0, tensorBL1, tensorBlockScaleBL1, curM, curN, curKL0,
                                   kbL1Offset + kL0Offset, scaleOffsetB, l0Offset, absKOffset);
            } else {
                if (needBiasThisIter) {
                    asc::te::copy(copyL12BT, tensorBt, tensorBiasL1);
                }

                auto tensorBL0 = asc::te::make_tensor(
                    asc::te::make_mem_ptr<asc::te::location::l0b, BType>(l0Offset),
                    asc::te::make_frame_layout<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE_B>>(curKL0, curN));
                auto tensorBlockBL1 = tensorBL1.slice(asc::te::make_coord(kbL1Offset + kL0Offset, 0),
                                                      asc::te::make_shape(curKL0, curN));
                asc::te::copy(copyL12L0B, tensorBL0, tensorBlockBL1);

                auto tensorScaleBL0 = asc::te::make_tensor(
                    asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(l0Offset / GetScaleDivisor<BType>()),
                    asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleBLayoutC0>(curKL0ScaleBSpan, curN));
                asc::te::copy(copyL12L0ScaleB, tensorScaleBL0,
                              tensorBlockScaleBL1.slice(asc::te::make_coord(scaleOffsetB, 0),
                                                        asc::te::make_shape(curKL0ScaleBSpan, curN)));

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 1UL);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPong_ & 1UL);

                asc::te::mmad_params mmadParams;
                mmadParams.m = static_cast<uint16_t>(curM);
                mmadParams.k = static_cast<uint16_t>(curKL0);
                mmadParams.n = static_cast<uint16_t>(curN);
                mmadParams.unit_flag = (absKOffset + curKL0 >= k_) ? asc::te::unit_flag_mode::enable_update :
                                                                     asc::te::unit_flag_mode::enable_keep;
                mmadParams.init_with_zero = !needBiasThisIter && (absKOffset == 0);
                if (needBiasThisIter) {
                    asc::te::mmad(mmadAtom.with(mmadParams), tensorL0C, tensorAL0, tensorBL0, tensorBt);
                } else {
                    asc::te::mmad(mmadAtom.with(mmadParams), tensorL0C, tensorAL0, tensorBL0);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);
            l0PingPong_++;
        }
    }

    __aicore__ inline void ReleaseScaleWindow(uint64_t nextK, uint64_t slot)
    {
        if (nextK % scaleKL1_ == 0 || nextK >= k_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_ * SCALE_BUFFER_NUM) +
                                                            slot);
            ++scaleLoopCnt_;
        }
    }

    template <class TensorA_, class TensorB_, class ScaleA_, class ScaleB_, class Bias_, class TensorC_,
              class Channel_ = void>
    __aicore__ inline void RunL1AOuter(TensorA_ gmA, TensorB_ gmB, ScaleA_ gmScaleA, ScaleB_ gmScaleB, Bias_ gmBias,
                                       TensorC_ tensorL0C, uint64_t curM, uint64_t curN, Channel_* channel = nullptr)
    {
        uint64_t totalK = k_;
        uint64_t stepA = kAL1_;
        uint64_t stepB = kBL1_;
        if constexpr (DUAL_LEVEL) {
            totalK = tensorL0C.totalK;
            stepA = tensorL0C.segmentK;
            stepB = stepA;
        }
        // A-major: kAL1 >= kBL1, so A is reused across the inner B K strips.
        for (uint64_t kOuter = 0; kOuter < totalK; kOuter += stepA) {
            uint64_t scaleL1BufId = scaleLoopCnt_ & 1UL;
            uint64_t aL1BufId = GetL1BufId(aL1LoopCnt_);
            uint64_t nextKOuter = kOuter + stepA;
            uint64_t curGmAKL1 = Min(stepA, totalK - kOuter);
            // Copy scales once per scaleKL1 window; this may be a no-op inside the window.
            auto scalePair = CopyScalesInL1(gmScaleA, gmScaleB, curM, curN, kOuter, scaleL1BufId);
            auto& tensorScaleAL1 = scalePair.scaleA;
            auto& tensorScaleBL1 = scalePair.scaleB;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
            auto tensorAL1 = CopyAInL1(gmA, curM, curGmAKL1, aL1BufId, kOuter);
            // Bias is consumed only by the first effective K tile.
            auto tensorBiasL1 = CopyBiasInL1(gmBias, curN, scaleL1BufId, NeedBias(kOuter));

            // Walk B K strips under the current A strip, then stage A/B/scale to L0 and MMAD.
            for (uint64_t kInner = kOuter; kInner < Min(nextKOuter, totalK); kInner += stepB) {
                uint64_t bL1BufId = GetL1BufId(bL1LoopCnt_);
                uint64_t curGmBKL1 = Min(stepB, totalK - kInner);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
                auto tensorBL1 = CopyBInL1(gmB, curN, curGmBKL1, bL1BufId, kInner);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(bL1BufId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bL1BufId);
                if constexpr (DUAL_LEVEL) {
                    IterateDualLevel(tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, curM, curN, kInner,
                                     curGmBKL1, tensorL0C, *channel);
                } else {
                    Iterate(tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, tensorBiasL1, curM, curN,
                            curGmAKL1, curGmBKL1, scaleL1BufId, kOuter, kInner, kInner - kOuter, 0);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
                bL1LoopCnt_++;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
            ReleaseScaleWindow(nextKOuter, scaleL1BufId);
            aL1LoopCnt_++;
        }
    }

    template <bool PanelOutput = false, typename TensorA, typename TensorB, typename TensorScaleA,
              typename TensorScaleB, typename TensorBias, typename TensorC>
    __aicore__ inline void RunImpl(const TensorA& gmA, const TensorB& gmB, const TensorScaleA& gmScaleA,
                                   const TensorScaleB& gmScaleB, const TensorBias& gmBias, const TensorC& tensorC,
                                   const BlockShape& blockShape, const TensorC* ubPong = nullptr,
                                   uint64_t firstPanel = 0)
    {
        constexpr bool isUbOutput = AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC>, asc::te::location::ub>;
        constexpr bool isGmOutput = AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC>, asc::te::location::gm>;
        static_assert(!DUAL_LEVEL, "Dual-level MMAD requires the partial-buffer overload.");
        static_assert(isUbOutput || isGmOutput, "Block MMAD output tensor must be located in GM or UB.");

        // Current output tile shape.
        uint64_t curM = asc::te::get<MNK_M>(blockShape);
        uint64_t curN = asc::te::get<MNK_N>(blockShape);
        UpdatePreAllocation(curM, curN);
        const uint64_t halfL0CSize = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT;
        uint64_t l0cOffset = (l0cPingPong_ & 1UL) * halfL0CSize;
        uint64_t l0cLayoutM = curM;
        if constexpr (isUbOutput && !PanelOutput) {
            // DUAL_DST_SPLIT_M requires an even Fixpipe mSize. Keep curM unchanged for GM slices and MMAD,
            // and expose one padding row only through the L0C-to-UB copy layout when the logical M is odd.
            l0cLayoutM = CeilAlign(curM, SPLIT_M_ALIGN);
        }
        auto layoutL0C = asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_L0C>>{}(
            l0cLayoutM, curN);
        auto tensorL0C = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(l0cOffset),
                                              layoutL0C);

        // Only the plain GMM adapter opts in; keep UB consumers and other policies unchanged.
        if constexpr (SplitOutput_ && isGmOutput && !AtomicAdd_) {
            constexpr uint64_t maxSplitM = AscendC::TOTAL_L0C_SIZE /
                                           (DOUBLE_BUFFER_COUNT * SPLIT_OUTPUT_PANEL_N * sizeof(float));
            if (!isBias_ && !enableL0cPingPong_ && orderAL1BL1_ && curN == SPLIT_OUTPUT_PANEL_N * DOUBLE_BUFFER_COUNT &&
                curM <= maxSplitM && curM % BLOCK_CUBE == 0 && baseK_ != 0UL && k_ % baseK_ == 0) {
                auto outputs = AscendC::Std::make_tuple(tensorL0C, tensorC);
                RunL1AOuter(gmA, gmB, gmScaleA, gmScaleB, gmBias, outputs, curM, curN);
                return;
            }
        }

        if (orderAL1BL1_) {
            RunL1AOuter(gmA, gmB, gmScaleA, gmScaleB, gmBias, tensorL0C, curM, curN);
        } else {
            // B-major: kBL1 > kAL1, so B is reused across the inner A K strips.
            for (uint64_t kOuter = 0; kOuter < k_; kOuter += kBL1_) {
                uint64_t scaleL1BufId = scaleLoopCnt_ & 1UL;
                uint64_t bL1BufId = GetL1BufId(bL1LoopCnt_);
                uint64_t nextKOuter = kOuter + kBL1_;
                uint64_t curGmBKL1 = (nextKOuter > k_) ? (k_ - kOuter) : kBL1_;
                // Copy scales once per scaleKL1 window; this may be a no-op inside the window.
                auto scalePair = CopyScalesInL1(gmScaleA, gmScaleB, curM, curN, kOuter, scaleL1BufId);
                auto& tensorScaleAL1 = scalePair.scaleA;
                auto& tensorScaleBL1 = scalePair.scaleB;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
                auto tensorBL1 = CopyBInL1(gmB, curN, curGmBKL1, bL1BufId, kOuter);
                // Bias is consumed only by the first effective K tile.
                auto tensorBiasL1 = CopyBiasInL1(gmBias, curN, scaleL1BufId, NeedBias(kOuter));

                // Walk A K strips under the current B strip, then stage A/B/scale to L0 and MMAD.
                for (uint64_t kInner = kOuter; kInner < Min(kOuter + kBL1_, k_); kInner += kAL1_) {
                    uint64_t aL1BufId = GetL1BufId(aL1LoopCnt_);
                    uint64_t curGmAKL1 = (kInner + kAL1_ > k_) ? (k_ - kInner) : kAL1_;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
                    auto tensorAL1 = CopyAInL1(gmA, curM, curGmAKL1, aL1BufId, kInner);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(aL1BufId);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(aL1BufId);
                    Iterate(tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, tensorBiasL1, curM, curN,
                            curGmAKL1, curGmBKL1, scaleL1BufId, kInner, kOuter, 0, kInner - kOuter);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
                    aL1LoopCnt_++;
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
                // Release the scale buffer when the copied scale window has been fully consumed.
                if ((nextKOuter % scaleKL1_) == 0 || nextKOuter >= k_) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                        static_cast<uint16_t>(l1BufferStage_ * SCALE_BUFFER_NUM) + scaleL1BufId);
                    scaleLoopCnt_++;
                }
                bL1LoopCnt_++;
            }
        }

        if constexpr (isUbOutput) {
            if constexpr (PanelOutput) {
                const int64_t panelM = static_cast<int64_t>(asc::te::get<0, 1>(tensorC.layout().shape()));
                for (int64_t row = 0, panel = 0; row < static_cast<int64_t>(curM); row += panelM, ++panel) {
                    const int64_t rows = Min(panelM, static_cast<int64_t>(curM) - row);
                    const uint16_t slot = static_cast<uint16_t>((firstPanel + panel) & 1UL);
                    const auto& ubC = slot == 0 ? tensorC : *ubPong;
                    auto ubPanel = ubC.slice(asc::te::make_coord(0L, 0L),
                                             asc::te::make_shape(rows, static_cast<int64_t>(curN)));
                    auto l0cPanel = tensorL0C.slice(asc::te::make_coord(row, 0L),
                                                    asc::te::make_shape(rows, static_cast<int64_t>(curN)));
                    CopyUbPanel(ubPanel, l0cPanel, slot);
                }
            } else {
                auto copyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{},
                                                     Blaze::Gemm::Tile::CopyL0C2UBTraitSplitM{});
                if constexpr (IS_FINALIZE_ROUTING) {
                    auto tensorL0CAligned = tensorL0C.slice(
                        asc::te::make_coord(0L, 0L), asc::te::make_shape(l0cLayoutM, CeilAlign(curN, C0_SIZE_L0C)));
                    asc::te::copy(copyL0C2UB.with(asc::te::l0c_to_ub_params(asc::te::unit_flag_mode::enable_update)),
                                  tensorC, tensorL0CAligned);
                } else {
                    asc::te::copy(copyL0C2UB.with(asc::te::l0c_to_ub_params(asc::te::unit_flag_mode::enable_update)),
                                  tensorC, tensorL0C);
                }
            }
        } else {
            auto copyL0C2GM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
            if constexpr (AtomicAdd_) {
                AscendC::PipeBarrier<PIPE_FIX>();
            }
            asc::te::copy(copyL0C2GM.with(asc::te::l0c_to_gm_params(asc::te::unit_flag_mode::enable_update)), tensorC,
                          tensorL0C);
        }
        if (enableL0cPingPong_) {
            l0cPingPong_++;
        }
    }

    template <typename TensorUbC, typename TensorL0C>
    __aicore__ inline void CopyUbPanel(const TensorUbC& ubC, const TensorL0C& l0c, uint16_t slot)
    {
        auto copy = asc::te::make_copy(asc::te::copy_l0c_to_ub{});
        // Wait until Vector releases this UB slot, then publish one completed panel.
        Sync::WaitForVector<Sync::SYNC_MODE_INTRA, PIPE_FIX>(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot);
        asc::te::copy(copy.with(asc::te::l0c_to_ub_params(asc::te::unit_flag_mode::enable_update)), ubC, l0c);
        Sync::NotifyVector<Sync::SYNC_MODE_INTRA, PIPE_FIX>(Sync::FIXPIPE_AIC_READY_FLAG_BASE + slot);
    }

    template <typename TensorUbC, typename TensorL0C>
    __aicore__ inline void CopyConcatL0C2SingleUb(TensorUbC& ubC, TensorL0C tensorL0C, uint64_t, uint64_t)
    {
        auto copyL0C2UBSplitM = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, Blaze::Gemm::Tile::CopyL0C2UBTraitMix{});
        asc::te::copy(copyL0C2UBSplitM.with(asc::te::l0c_to_ub_params(asc::te::unit_flag_mode::enable_update)), ubC,
                      tensorL0C);
    }

    template <bool HasDualSource, typename TensorL0C, typename TensorA, typename TensorB, typename TensorScaleA,
              typename TensorScaleB>
    __aicore__ inline void RunConcatNWithAOuter(TensorL0C tensorL0C, TensorA gmA, TensorB gmBLeft, TensorB gmBRight,
                                                TensorScaleA gmScaleA, TensorScaleB gmScaleBLeft,
                                                TensorScaleB gmScaleBRight, uint64_t curM, uint64_t curN,
                                                uint64_t concatN)
    {
        for (uint64_t kOuter = 0; kOuter < k_; kOuter += kAL1_) {
            uint64_t scaleL1BufId = scaleLoopCnt_ & 1UL;
            uint64_t aL1BufId = GetL1BufId(aL1LoopCnt_);
            uint64_t nextKOuter = kOuter + kAL1_;
            uint64_t curGmAKL1 = (nextKOuter > k_) ? (k_ - kOuter) : kAL1_;
            auto scalePair = CopyConcatScalesInL1<HasDualSource>(gmScaleA, gmScaleBLeft, gmScaleBRight, curM, curN,
                                                                 kOuter, scaleL1BufId);
            auto& tensorScaleAL1 = scalePair.scaleA;
            auto& tensorScaleBL1 = scalePair.scaleB;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
            auto tensorAL1 = CopyAInL1(gmA, curM, curGmAKL1, aL1BufId, kOuter);

            for (uint64_t kInner = kOuter; kInner < Min(kOuter + kAL1_, k_); kInner += kBL1_) {
                uint64_t bL1BufId = GetL1BufId(bL1LoopCnt_);
                uint64_t curGmBKL1 = (kInner + kBL1_ > k_) ? (k_ - kInner) : kBL1_;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
                auto tensorBL1 = CopyConcatBInL1<HasDualSource>(gmBLeft, gmBRight, curN, curGmBKL1, bL1BufId, kInner);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(bL1BufId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bL1BufId);
                IterateNoBias(tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, curM, concatN, curGmAKL1,
                              curGmBKL1, kOuter, kInner, kInner - kOuter, 0);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
                bL1LoopCnt_++;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
            if ((nextKOuter % scaleKL1_) == 0 || nextKOuter >= k_) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                    static_cast<uint16_t>(l1BufferStage_ * SCALE_BUFFER_NUM) + scaleL1BufId);
                scaleLoopCnt_++;
            }
            aL1LoopCnt_++;
        }
    }

    template <bool HasDualSource, typename TensorL0C, typename TensorA, typename TensorB, typename TensorScaleA,
              typename TensorScaleB>
    __aicore__ inline void RunConcatNWithBOuter(TensorL0C tensorL0C, TensorA gmA, TensorB gmBLeft, TensorB gmBRight,
                                                TensorScaleA gmScaleA, TensorScaleB gmScaleBLeft,
                                                TensorScaleB gmScaleBRight, uint64_t curM, uint64_t curN,
                                                uint64_t concatN)
    {
        for (uint64_t kOuter = 0; kOuter < k_; kOuter += kBL1_) {
            uint64_t scaleL1BufId = scaleLoopCnt_ & 1UL;
            uint64_t bL1BufId = GetL1BufId(bL1LoopCnt_);
            uint64_t nextKOuter = kOuter + kBL1_;
            uint64_t curGmBKL1 = (nextKOuter > k_) ? (k_ - kOuter) : kBL1_;
            auto scalePair = CopyConcatScalesInL1<HasDualSource>(gmScaleA, gmScaleBLeft, gmScaleBRight, curM, curN,
                                                                 kOuter, scaleL1BufId);
            auto& tensorScaleAL1 = scalePair.scaleA;
            auto& tensorScaleBL1 = scalePair.scaleB;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
            auto tensorBL1 = CopyConcatBInL1<HasDualSource>(gmBLeft, gmBRight, curN, curGmBKL1, bL1BufId, kOuter);

            for (uint64_t kInner = kOuter; kInner < Min(kOuter + kBL1_, k_); kInner += kAL1_) {
                uint64_t aL1BufId = GetL1BufId(aL1LoopCnt_);
                uint64_t curGmAKL1 = (kInner + kAL1_ > k_) ? (k_ - kInner) : kAL1_;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
                auto tensorAL1 = CopyAInL1(gmA, curM, curGmAKL1, aL1BufId, kInner);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(aL1BufId);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(aL1BufId);
                IterateNoBias(tensorL0C, tensorAL1, tensorBL1, tensorScaleAL1, tensorScaleBL1, curM, concatN, curGmAKL1,
                              curGmBKL1, kInner, kOuter, 0, kInner - kOuter);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(aL1BufId);
                aL1LoopCnt_++;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(static_cast<uint16_t>(l1BufferStage_) + bL1BufId);
            if ((nextKOuter % scaleKL1_) == 0 || nextKOuter >= k_) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(
                    static_cast<uint16_t>(l1BufferStage_ * SCALE_BUFFER_NUM) + scaleL1BufId);
                scaleLoopCnt_++;
            }
            bL1LoopCnt_++;
        }
    }

    template <bool HasDualSource, typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB,
              typename TensorUbC>
    __aicore__ inline void RunConcatN(TensorA gmA, TensorB gmBLeft, TensorB gmBRight, TensorScaleA gmScaleA,
                                      TensorScaleB gmScaleBLeft, TensorScaleB gmScaleBRight, TensorUbC& ubC,
                                      const BlockShape& singleShape)
    {
        // Concat uses its own copy operations; keep its existing allocation behavior.
        ComputeConcatN<HasDualSource>(gmA, gmBLeft, gmBRight, gmScaleA, gmScaleBLeft, gmScaleBRight, singleShape);
        FlushConcatN2Ub(ubC);
    }

private:
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t k_{0};
    uint64_t kAL1_{1};
    uint64_t kBL1_{1};
    uint64_t scaleKL1_{1};
    uint64_t scaleKL1SpanA_{1};
    uint64_t scaleKL1SpanB_{1};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    uint64_t aL1LoopCnt_{0};
    uint64_t bL1LoopCnt_{0};
    uint64_t scaleLoopCnt_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
    uint64_t aL1OneBuffer_{0};
    uint64_t bL1OneBuffer_{0};
    uint64_t concatBL1OneBuffer_{0};
    uint64_t scaleAL1OneBuffer_{0};
    uint64_t scaleBL1OneBuffer_{0};
    uint64_t biasL1OneBuffer_{0};
    uint64_t l1BufferStage_{DOUBLE_BUFFER_COUNT};
    uint64_t l1BufferAOffset_[TRIPLE_BUFFER_COUNT] = {0, 0, 0};
    uint64_t l1BufferBOffset_[TRIPLE_BUFFER_COUNT] = {0, 0, 0};
    uint64_t l1BufferScaleAOffset_[2] = {0, 0};
    uint64_t l1BufferScaleBOffset_[2] = {0, 0};
    uint64_t l1BufferBiasOffset_[2] = {0, 0};
    bool orderAL1BL1_{false};
    bool isBias_{false};
    bool enableL0cPingPong_{false};
    bool enablePreAllocation_{false};
    uint64_t pendingL0cOffset_{0};
    uint64_t pendingL0cLayoutM_{0};
    uint64_t pendingConcatN_{0};
    bool hasPendingConcat_{false};
};

} // namespace Block
} // namespace Gemm
} // namespace Blaze
