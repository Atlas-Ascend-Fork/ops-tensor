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
 * \file block_mmad_qbmm_mx.h
 * \brief BlockMmad specialization for QBMM MX quantized batch matmul.
 *
 * Performs L1/L0 tiling with multi-buffer pipelining for A, B, scaleA, scaleB and bias.
 * Supports both NONE_FULL_LOAD_MODE (A streamed per K-iteration) and A_FULL_LOAD_MODE
 * (A fully loaded into L1 once and reused across K-iterations).
 * Copies operands from GM to L1, then L1 to L0A/L0B for MMAD accumulation in L0C.
 * Optional L0C ping-pong double buffering and split-K accumulation.
 * Handles FP4/FP8 data types and weight NZ layout; output via L0C->GM or L0C->UB (fixpipe).
 * The QBMM SwiGLU schedule packs two FP8 N halves, their scales and optional bias before MMAD.
 */

#pragma once
#include "kernel_basic_intf.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_mmad_decl.h"
#include "tensor_api/tensor.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/gemm/tile/datamove.h"
#include "blaze/gemm/tile/tile_trait.h"

namespace Blaze {
namespace Gemm {
namespace Block {
template <uint64_t FullLoadMode_, bool AtomicAdd_, class ScheduleType_, uint64_t L0C2UBMode_,
          uint64_t NonContiguousType_, bool ConcatN_, class AType_, class LayoutA_, class BType_, class LayoutB_,
          class CType_, class LayoutC_, class BiasType_, class LayoutBias_>
class BlockMmad<MatmulWithScaleMx<FullLoadMode_, AtomicAdd_, ScheduleType_, L0C2UBMode_, NonContiguousType_, ConcatN_>,
                AType_, LayoutA_, BType_, LayoutB_, CType_, LayoutC_, BiasType_, LayoutBias_> {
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
    using LayoutBias = LayoutBias_;
    using BiasType = BiasType_;
    using DispatchPolicy = MatmulWithScaleMx<FullLoadMode_, AtomicAdd_, ScheduleType_, L0C2UBMode_, NonContiguousType_,
                                             ConcatN_>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using ScaleAType = MxScaleType<AType>;
    using ScaleBType = MxScaleType<BType>;
    using ScaleType = ScaleAType;
    using KZeroPadding = Blaze::Gemm::Tile::MxKZeroPaddingTrait<AType, LayoutA, BType, LayoutB>;

    static constexpr uint64_t K_ALIGN = KZeroPadding::K_ALIGNMENT;
    static constexpr bool NEED_K_ZERO_PADDING = K_ALIGN > 1;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = DispatchPolicy::NON_CONTIGUOUS_TYPE;
    static constexpr bool WEIGHT_NZ = IsWeightNz<LayoutB>::value;
    static constexpr bool TRANS_A = IsTrans<LayoutA>::value;
    static constexpr bool TRANS_B = IsTrans<LayoutB>::value;
    // Concat-N layout flag comes from the dispatch policy: the mmad produces
    // [gate|linear] concatenated N columns and the epilogue consumes N/2 columns.
    static constexpr bool CONCAT_N = ConcatN_;
    static constexpr uint64_t SWIGLU_BRANCH_COUNT = 2UL;
    static constexpr bool IS_HIF4_A = IsHif4<AType>();
    static constexpr bool IS_HIF4_B = IsHif4<BType>();
    static constexpr bool IS_HIF4 = IS_HIF4_A;
    using ScaleALayoutC0Trait = AscendC::Std::conditional_t<IS_HIF4_A, asc::te::c0_element_half,
                                                            AscendC::Std::Int<SCALE_C0>>;
    using ScaleBLayoutC0Trait = AscendC::Std::conditional_t<IS_HIF4_B, asc::te::c0_element_half,
                                                            AscendC::Std::Int<SCALE_C0>>;
    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        GM_ADDR scaleAGmAddr{nullptr};
        GM_ADDR scaleBGmAddr{nullptr};
    };

    struct L1Params {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint64_t l1BufNum;
    };

    __aicore__ inline BlockMmad()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_1);
        AscendC::SetMMLayoutTransform(true); // true means column first when fixpipe_l0c2out
    }

    __aicore__ inline ~BlockMmad()
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(INPUT_BUFFER_FLAG_3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(M_MTE1_FLAG_1);
        AscendC::SetMMLayoutTransform(false); // false means row first when fixpipe_l0c2out
    }

    __aicore__ inline void Init(const ProblemShape& problemShape, const BlockShape& l0TileShape,
                                const L1Params& l1Params, bool isBias, bool dbL0C, uint64_t splitKNum = 1)
    {
        k_ = asc::te::get<IDX_K_IDX>(problemShape);
        if constexpr (CONCAT_N) {
            n_ = asc::te::get<IDX_N_IDX>(problemShape);
        }
        kL1_ = l1Params.kL1;
        scaleKL1_ = l1Params.scaleKL1;
        splitKNum_ = splitKNum;
        abL1LoopCnt_ = 0UL;
        scaleLoopCnt_ = 0UL;
        l0PingPong_ = 0UL;
        l0cPingPong_ = 0UL;
        isBias_ = isBias;
        l1BufNum_ = l1Params.l1BufNum;
        enableL0cPingPong_ = dbL0C;
        uint64_t baseM = asc::te::get<IDX_M_IDX>(l0TileShape);
        baseN_ = asc::te::get<IDX_N_IDX>(l0TileShape);
        baseK_ = asc::te::get<IDX_K_IDX>(l0TileShape);
        kL1Iter_ = CeilDiv(k_, kL1_);
        constexpr uint64_t sizeShift = IsFp4<BType>() ? 1 : 0;
        uint64_t l1HalfBufNum = l1BufNum_ >> 1;
        uint64_t bL1OneBuffer = (baseN_ * Align64(kL1_)) >> sizeShift;
        uint64_t scaleBL1OneBuffer = ScaleL1OneBufferBytes<BType>(baseN_, scaleKL1_);
        uint64_t biasL1OneBuffer = isBias_ ? baseN_ * sizeof(BiasType) : 0;
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE) {
            InitNoneFullLoadL1BufferOffsets(baseM, l1HalfBufNum, bL1OneBuffer, scaleBL1OneBuffer, biasL1OneBuffer);
        } else {
            InitAFullLoadL1BufferOffsets(baseM, l1HalfBufNum, bL1OneBuffer, scaleBL1OneBuffer, biasL1OneBuffer);
        }
    }

    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorBias,
              typename TensorC>
    __aicore__ inline void operator()(TensorA const& gmA, TensorB const& gmB, TensorScaleA const& gmScaleA,
                                      TensorScaleB const& gmScaleB, TensorBias const& gmBias, TensorC const& tensorOut,
                                      BlockShape const& singleShape, uint64_t splitKIdx = 0)
    {
        TileL1L0Param tileL1L0Param;
        tileL1L0Param.curM = asc::te::get<IDX_M_TILEIDX>(singleShape);
        tileL1L0Param.curGmN = asc::te::get<IDX_N_TILEIDX>(singleShape);
        if constexpr (CONCAT_N) {
            // The host keeps each branch tile 32-aligned, including the N tail.
            tileL1L0Param.curN = tileL1L0Param.curGmN * SWIGLU_BRANCH_COUNT;
        } else {
            tileL1L0Param.curN = tileL1L0Param.curGmN;
        }
        if constexpr (CAN_USE_DN2NZ_A || CAN_USE_DN2NZ_B) {
            SelectDn2NzOperands(tileL1L0Param, gmA.layout(), gmB.layout());
        }
        constexpr uint64_t halfL0cSize = AscendC::TOTAL_L0C_SIZE >> 1;
        const uint64_t l0cOffset = (l0cPingPong_ & 1) * halfL0cSize;
        auto layoutL0C = asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_L0C>>{}(
            tileL1L0Param.curM, tileL1L0Param.curN);
        auto tensorL0C = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(l0cOffset),
                                              layoutL0C);
        const bool isFirstSplitK = splitKIdx == 0;
        const bool isLastSplitK = splitKIdx == splitKNum_ - 1;
        DispatchMmadByL1Layout(gmA, gmB, gmScaleA, gmScaleB, gmBias, tensorL0C, tileL1L0Param, isFirstSplitK,
                               isLastSplitK);
        if (isLastSplitK) {
            CopyL0CToOut(tensorOut, tensorL0C, tileL1L0Param);
            if (enableL0cPingPong_) {
                l0cPingPong_++;
            }
        }
    }

private:
    static constexpr bool CAN_USE_DN2NZ_A = Blaze::Gemm::Tile::MxDn2NzTrait::SUPPORTED && !IsFp4<AType>() && TRANS_A;
    static constexpr bool CAN_USE_DN2NZ_B = Blaze::Gemm::Tile::MxDn2NzTrait::SUPPORTED && !IsFp4<BType>() && !TRANS_B &&
                                            !CONCAT_N && !WEIGHT_NZ;

    template <bool Dn2NzMTE2TransA>
    using MakeLayoutAL1 = AscendC::Std::conditional_t<
        TRANS_A && !Dn2NzMTE2TransA,
        asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<asc::te::c0_element<AType>>>>;
    template <bool Dn2NzMTE2TransB>
    using MakeLayoutBL1 = AscendC::Std::conditional_t<
        TRANS_B || Dn2NzMTE2TransB,
        asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<asc::te::c0_element<BType>>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<asc::te::c0_element<BType>>>>;

    struct TileL1L0Param {
        uint64_t curM = 0;
        uint64_t curN = 0;
        uint64_t curGmN = 0; // Valid GM columns: one branch for concat-N, full width otherwise.
        uint64_t curGmKL1 = 0;
        uint64_t curPadKL1 = 0; // Current L1 K aligned to K_ALIGN.
    };

    template <typename TensorScaleA, typename TensorScaleB>
    struct ScalePair {
        TensorScaleA scaleA;
        TensorScaleB scaleB;
    };

    __aicore__ inline uint64_t AlignC0(uint64_t value)
    {
        return CeilAlign(value, static_cast<uint64_t>(asc::te::c0_element<AType>));
    }

    template <typename OperandType>
    __aicore__ inline uint64_t ScaleL1OneBufferBytes(uint64_t rows, uint64_t k) const
    {
        return rows * MxScaleKLen<OperandType>(k) * sizeof(MxScaleType<OperandType>);
    }

    __aicore__ inline uint64_t GetL1BufferId(uint64_t loopCnt)
    {
        // Three-buffer mode is not power-of-two, so bitmask wrapping would skip buffer 1.
        return l1BufNum_ == TRIPLE_BUFFER_COUNT ? loopCnt % TRIPLE_BUFFER_COUNT : (loopCnt & (l1BufNum_ - 1));
    }

    __aicore__ inline void InitNoneFullLoadL1BufferOffsets(uint64_t baseM, uint64_t l1HalfBufNum, uint64_t bL1OneBuffer,
                                                           uint64_t scaleBL1OneBuffer, uint64_t biasL1OneBuffer)
    {
        constexpr uint64_t sizeShift = IsFp4<AType>() ? 1 : 0;
        constexpr uint64_t halfL1Size = AscendC::TOTAL_L1_SIZE >> 1;
        uint64_t aL1OneBuffer = (baseM * Align64(kL1_)) >> sizeShift;
        uint64_t scaleAL1OneBuffer = ScaleL1OneBufferBytes<AType>(baseM, scaleKL1_);
        if (l1BufNum_ == TRIPLE_BUFFER_COUNT) {
            // Triple-buffer: keep buffers 0/2 in the front half and buffer 1 in the back half.
            // L1 space: A0|A2|B0|B2|AScale0|BScale0|bias0|...|A1|B1|AScale1|BScale1|bias1
            l1BufferAOffset_[0] = 0UL;
            l1BufferAOffset_[THIRD_BUFFER_ID] = l1BufferAOffset_[0] + aL1OneBuffer;
            l1BufferBOffset_[0] = l1BufferAOffset_[THIRD_BUFFER_ID] + aL1OneBuffer;
            l1BufferBOffset_[THIRD_BUFFER_ID] = l1BufferBOffset_[0] + bL1OneBuffer;
            l1BufferScaleAOffset_[0] = l1BufferBOffset_[THIRD_BUFFER_ID] + bL1OneBuffer;
            l1BufferScaleBOffset_[0] = l1BufferScaleAOffset_[0] + scaleAL1OneBuffer;
            l1BufferBiasOffset_[0] = l1BufferScaleBOffset_[0] + scaleBL1OneBuffer;
            l1BufferAOffset_[1] = Max(halfL1Size, l1BufferBiasOffset_[0] + biasL1OneBuffer);
            l1BufferBOffset_[1] = l1BufferAOffset_[1] + aL1OneBuffer;
            l1BufferScaleAOffset_[1] = l1BufferBOffset_[1] + bL1OneBuffer;
            l1BufferScaleBOffset_[1] = l1BufferScaleAOffset_[1] + scaleAL1OneBuffer;
            l1BufferBiasOffset_[1] = l1BufferScaleBOffset_[1] + scaleBL1OneBuffer;
        } else {
            for (int32_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
                // 2 buffer: L1 space is : A0|B0|AScale0|BScale0|bias0|...|A1|B1|AScale1|BScale1|bias1|...
                // 4 buffer: L1 space is : A0A2|B0B2|AScale0|BScale0|bias0|...|A1A3|B1B3|AScale1|BScale1|bias1|...
                uint64_t l1Offset = halfL1Size * (bufferId & 1);
                l1BufferAOffset_[bufferId] = l1Offset + aL1OneBuffer * (bufferId >> 1);
                l1BufferBOffset_[bufferId] = l1Offset + aL1OneBuffer * l1HalfBufNum + bL1OneBuffer * (bufferId >> 1);
            }
            uint64_t scaleABaseOffset = bL1OneBuffer * l1HalfBufNum;
#pragma unroll
            for (int32_t bufferId = 0; bufferId < DOUBLE_BUFFER_COUNT; bufferId++) {
                l1BufferScaleAOffset_[bufferId] = l1BufferBOffset_[bufferId] + scaleABaseOffset;
                l1BufferScaleBOffset_[bufferId] = l1BufferScaleAOffset_[bufferId] + scaleAL1OneBuffer;
                l1BufferBiasOffset_[bufferId] = l1BufferScaleBOffset_[bufferId] + scaleBL1OneBuffer;
            }
        }
    }

    __aicore__ inline void InitAFullLoadL1BufferOffsets(uint64_t baseM, uint64_t l1HalfBufNum, uint64_t bL1OneBuffer,
                                                        uint64_t scaleBL1OneBuffer, uint64_t biasL1OneBuffer)
    {
        constexpr uint64_t sizeShift = IsFp4<AType>() ? 1 : 0;
        constexpr uint64_t halfL1Size = AscendC::TOTAL_L1_SIZE >> 1;
        uint64_t mAlign = 0;
        if constexpr (TRANS_A) {
            mAlign = AlignC0(baseM);
        } else {
            mAlign = Align16(baseM);
        }
        uint64_t kAlign = Align64(k_);
        uint64_t aL1OneBuffer = (mAlign * kAlign) >> sizeShift;
        uint64_t scaleAL1OneBuffer = ScaleL1OneBufferBytes<AType>(baseM, k_);
        if (l1BufNum_ == TRIPLE_BUFFER_COUNT) {
            // Triple-buffer full-load: B0|B2|BScale0|bias0|A|AScale|...|B1|BScale1|bias1
            l1BufferBOffset_[0] = 0UL;
            l1BufferBOffset_[THIRD_BUFFER_ID] = l1BufferBOffset_[0] + bL1OneBuffer;
            l1BufferScaleBOffset_[0] = l1BufferBOffset_[THIRD_BUFFER_ID] + bL1OneBuffer;
            l1BufferBiasOffset_[0] = l1BufferScaleBOffset_[0] + scaleBL1OneBuffer;
            l1BufferAOffset_[0] = l1BufferBiasOffset_[0] + biasL1OneBuffer;
            l1BufferScaleAOffset_[0] = l1BufferAOffset_[0] + aL1OneBuffer;
            l1BufferBOffset_[1] = Max(halfL1Size, l1BufferScaleAOffset_[0] + scaleAL1OneBuffer);
            l1BufferScaleBOffset_[1] = l1BufferBOffset_[1] + bL1OneBuffer;
            l1BufferBiasOffset_[1] = l1BufferScaleBOffset_[1] + scaleBL1OneBuffer;
        } else {
            // 2 buffer: L1 space is : B0|BScale0|bias0|A|AScale|...|B1|BScale1|bias1|
            // 4 buffer: L1 space is : B0B2|BScale0|bias0|A|AScale|...|B1B3|BScale1|bias1|...
            l1BufferAOffset_[0] = bL1OneBuffer * l1HalfBufNum + scaleBL1OneBuffer + biasL1OneBuffer;
            l1BufferScaleAOffset_[0] = l1BufferAOffset_[0] + aL1OneBuffer;
            uint64_t b1Offset = l1BufferScaleAOffset_[0] + scaleAL1OneBuffer >= halfL1Size ?
                                    l1BufferScaleAOffset_[0] + scaleAL1OneBuffer :
                                    halfL1Size;
            for (int32_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
                l1BufferBOffset_[bufferId] = b1Offset * (bufferId & 1) + bL1OneBuffer * (bufferId >> 1);
            }
            uint64_t scaleBBaseOffset = bL1OneBuffer * l1HalfBufNum;
#pragma unroll
            for (int32_t bufferId = 0; bufferId < DOUBLE_BUFFER_COUNT; bufferId++) {
                l1BufferScaleBOffset_[bufferId] = l1BufferBOffset_[bufferId] + scaleBBaseOffset;
                l1BufferBiasOffset_[bufferId] = l1BufferScaleBOffset_[bufferId] + scaleBL1OneBuffer;
            }
        }
    }

    template <uint64_t KAxis, typename Layout>
    __aicore__ inline static bool CanPackDn2NzB8(uint64_t width, const Layout& layout)
    {
        // Reuse the Ascend 960DT B8 packing threshold for the GM source stride along K.
        // The 128-byte limit applies to the distance between span starts, even when the spans overlap.
        constexpr uint64_t MAX_PACK_STRIDE_BYTES = 128UL;
        using Pattern = asc::te::get_layout_pattern<Layout>;
        uint64_t loop1SrcStrideBytes = 0;
        if constexpr (AscendC::Std::is_one_of_v<Pattern, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>) {
            loop1SrcStrideBytes = asc::te::get<KAxis, 1>(layout.stride());
        } else if constexpr (AscendC::Std::is_one_of_v<Pattern, asc::te::dn_layout_ptn, asc::te::nd_layout_ptn>) {
            loop1SrcStrideBytes = asc::te::get<KAxis>(layout.stride());
        }
        // B8 uses one byte per element. Adjacent source spans must touch or overlap.
        return loop1SrcStrideBytes > 0 && width >= loop1SrcStrideBytes && loop1SrcStrideBytes <= MAX_PACK_STRIDE_BYTES;
    }

    template <typename GmLayoutA, typename GmLayoutB>
    __aicore__ inline void SelectDn2NzOperands(const TileL1L0Param& tileL1L0Param, const GmLayoutA& layoutA,
                                               const GmLayoutB& layoutB)
    {
        // With K as the outer axis, the original L1 layout splits the MTE1 copy along K
        // when M for A or N for B rounds up to an odd number of 16-element blocks.
        // Count splits in the original layouts even when an operand cannot use DN2NZ.
        const bool splitA = TRANS_A && ((Blaze::Gemm::CeilDiv(tileL1L0Param.curM, BLOCK_CUBE) & 1UL) != 0UL);
        const bool splitB = !TRANS_B && !CONCAT_N && !WEIGHT_NZ &&
                            ((Blaze::Gemm::CeilDiv(tileL1L0Param.curN, BLOCK_CUBE) & 1UL) != 0UL);
        const bool isCandidateA = CAN_USE_DN2NZ_A && splitA && sizeof(AType) == 1;
        const bool isCandidateB = CAN_USE_DN2NZ_B && splitB && sizeof(BType) == 1;

        // The DN2NZ cost model budgets 32 MTE1 issues per configured KL1 window, including synchronization.
        // With two L0 K tiles this leaves the previous budget of 28 copies. Other tile counts scale the reserve.
        // Each L0 K tile has two scale copies. Its matrix copy takes one command
        // per operand, or ceil(baseK / C0) for a split copy.
        constexpr uint64_t MTE1_ISSUE_LIMIT = 32UL;
        // MTE1 issues WaitFlag<M_MTE1> and SetFlag<MTE1_M> for each L0 K tile.
        constexpr uint64_t SYNC_ISSUES_PER_L0_TILE = 2UL;
        const uint64_t l0Tiles = CeilDiv(kL1_, baseK_);
        const uint64_t syncIssues = SYNC_ISSUES_PER_L0_TILE * l0Tiles;
        const uint64_t MTE1_ISSUE_BUDGET_PER_KL1 = MTE1_ISSUE_LIMIT - Min(MTE1_ISSUE_LIMIT, syncIssues);
        constexpr uint64_t c0SizeA = static_cast<uint64_t>(asc::te::c0_element<AType>);
        constexpr uint64_t c0SizeB = static_cast<uint64_t>(asc::te::c0_element<BType>);
        const uint64_t splitACopies = CeilDiv(baseK_, c0SizeA) * l0Tiles;
        const uint64_t splitBCopies = CeilDiv(baseK_, c0SizeB) * l0Tiles;
        const uint64_t scaleCopies = 2UL * l0Tiles;
        const uint64_t aCopies = splitA ? splitACopies : l0Tiles;
        const uint64_t bCopies = splitB ? splitBCopies : l0Tiles;
        const uint64_t originalCopies = scaleCopies + aCopies + bCopies;
        // CopyAToL1 writes a full-load A only during the first output tile. Later N tiles must read
        // that same layout even if their B copy count changes the budget decision.
        const bool loadA = DispatchPolicy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE || abL1LoopCnt_ == 0;
        if (originalCopies <= MTE1_ISSUE_BUDGET_PER_KL1) {
            if (loadA) {
                dn2NzMTE2TransA_ = false;
            }
            dn2NzMTE2TransB_ = false;
        } else {
            if (loadA) {
                dn2NzMTE2TransA_ = isCandidateA && CanPackDn2NzB8<1>(tileL1L0Param.curM, layoutA);
            }
            dn2NzMTE2TransB_ = isCandidateB && CanPackDn2NzB8<0>(tileL1L0Param.curN, layoutB);
            if (loadA && dn2NzMTE2TransA_ && dn2NzMTE2TransB_) {
                if (tileL1L0Param.curM > tileL1L0Param.curN &&
                    scaleCopies + l0Tiles + splitACopies <= MTE1_ISSUE_BUDGET_PER_KL1) {
                    // M > N makes B the smaller operand for this K tile. Convert only B:
                    // A still splits, but B takes one command per L0 K tile and the total fits.
                    dn2NzMTE2TransA_ = false;
                    dn2NzMTE2TransB_ = true;
                } else if (scaleCopies + l0Tiles + splitBCopies <= MTE1_ISSUE_BUDGET_PER_KL1) {
                    // Convert only A. A takes one command per L0 K tile, and its commands
                    // plus B's split commands and the scale commands stay within the limit.
                    dn2NzMTE2TransA_ = true;
                    dn2NzMTE2TransB_ = false;
                } else {
                    // The checks above leave no single-operand choice. Convert both so
                    // A and B each take one MTE1 command per L0 K tile.
                    dn2NzMTE2TransA_ = true;
                    dn2NzMTE2TransB_ = true;
                }
            }
        }
    }

    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorBias,
              typename TensorL0C>
    __aicore__ inline void DispatchMmadByL1Layout(TensorA const& gmA, TensorB const& gmB, TensorScaleA const& gmScaleA,
                                                  TensorScaleB const& gmScaleB, TensorBias const& gmBias,
                                                  TensorL0C& tensorL0C, TileL1L0Param& tileL1L0Param,
                                                  bool isFirstSplitK, bool isLastSplitK)
    {
        if constexpr (CAN_USE_DN2NZ_A) {
            if (dn2NzMTE2TransA_) {
                if constexpr (CAN_USE_DN2NZ_B) {
                    if (dn2NzMTE2TransB_) {
                        IterateKL1<true, true>(gmA, gmB, gmScaleA, gmScaleB, gmBias, tensorL0C, tileL1L0Param,
                                               isFirstSplitK, isLastSplitK);
                        return;
                    }
                }
                IterateKL1<true, false>(gmA, gmB, gmScaleA, gmScaleB, gmBias, tensorL0C, tileL1L0Param, isFirstSplitK,
                                        isLastSplitK);
                return;
            }
        }
        if constexpr (CAN_USE_DN2NZ_B) {
            if (dn2NzMTE2TransB_) {
                IterateKL1<false, true>(gmA, gmB, gmScaleA, gmScaleB, gmBias, tensorL0C, tileL1L0Param, isFirstSplitK,
                                        isLastSplitK);
                return;
            }
        }
        IterateKL1<false, false>(gmA, gmB, gmScaleA, gmScaleB, gmBias, tensorL0C, tileL1L0Param, isFirstSplitK,
                                 isLastSplitK);
    }

    template <bool Dn2NzMTE2TransA, bool Dn2NzMTE2TransB, typename TensorA, typename TensorB, typename TensorScaleA,
              typename TensorScaleB, typename TensorBias, typename TensorL0C>
    __aicore__ inline void IterateKL1(TensorA const& gmA, TensorB const& gmB, TensorScaleA const& gmScaleA,
                                      TensorScaleB const& gmScaleB, TensorBias const& gmBias, TensorL0C& tensorL0C,
                                      TileL1L0Param& tileL1L0Param, bool isFirstSplitK, bool isLastSplitK)
    {
        const uint64_t scaleKIter = CeilDiv(scaleKL1_, kL1_);
        uint64_t scaleKIterIdx = 0;
        const uint64_t scaleAKOffsetStride = MxScaleKLen<AType>(kL1_);
        const uint64_t scaleBKOffsetStride = MxScaleKLen<BType>(kL1_);
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            ProcessL1Iteration<Dn2NzMTE2TransA, Dn2NzMTE2TransB>(
                gmA, gmB, gmScaleA, gmScaleB, gmBias, tensorL0C, tileL1L0Param, iter0, scaleAKOffsetStride,
                scaleBKOffsetStride, scaleKIter, scaleKIterIdx, isFirstSplitK, isLastSplitK);
        }
    }

    template <bool Dn2NzMTE2TransA, bool Dn2NzMTE2TransB, typename TensorA, typename TensorB, typename TensorScaleA,
              typename TensorScaleB, typename TensorBias, typename TensorL0C>
    __aicore__ inline void ProcessL1Iteration(TensorA const& gmA, TensorB const& gmB, TensorScaleA const& gmScaleA,
                                              TensorScaleB const& gmScaleB, TensorBias const& gmBias,
                                              TensorL0C& tensorL0C, TileL1L0Param& tileL1L0Param, uint64_t iter0,
                                              uint64_t scaleAKOffsetStride, uint64_t scaleBKOffsetStride,
                                              uint64_t scaleKIter, uint64_t& scaleKIterIdx, bool isFirstSplitK,
                                              bool isLastSplitK)
    {
        const uint64_t l1BufId = GetL1BufferId(abL1LoopCnt_);
        const uint64_t scaleL1BufId = scaleLoopCnt_ & 1;
        const uint64_t kL1Offset = iter0 * kL1_;
        const uint64_t scaleAGmOffset = iter0 * scaleAKOffsetStride;
        const uint64_t scaleBGmOffset = iter0 * scaleBKOffsetStride;
        auto scalePair = CopyScalesToL1(gmScaleA, gmScaleB, tileL1L0Param, scaleL1BufId, kL1Offset, scaleAGmOffset,
                                        scaleBGmOffset, scaleKIterIdx == 0);
        auto& tensorScaleAL1 = scalePair.scaleA;
        auto& tensorScaleBL1 = scalePair.scaleB;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
        tileL1L0Param.curGmKL1 = (iter0 + 1 == kL1Iter_) ? (k_ - kL1Offset) : kL1_;
        tileL1L0Param.curPadKL1 = CeilAlign(tileL1L0Param.curGmKL1, K_ALIGN);
        auto tensorAL1 = CopyAToL1<Dn2NzMTE2TransA>(gmA, tileL1L0Param, l1BufId, kL1Offset);
        auto tensorBiasL1 = CopyBiasToL1(gmBias, tileL1L0Param, scaleL1BufId, iter0, isFirstSplitK);
        auto tensorBL1 = CopyBToL1<Dn2NzMTE2TransB>(gmB, tileL1L0Param, l1BufId, kL1Offset);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
        const uint64_t scaleBKOffset = scaleKIterIdx * scaleBKOffsetStride;
        uint64_t scaleAKOffset = scaleKIterIdx * scaleAKOffsetStride;
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == A_FULL_LOAD_MODE) {
            scaleAKOffset = scaleAGmOffset;
        }
        const uint64_t biasBtOffset = baseN_ * scaleL1BufId * sizeof(float);
        Iterate(tileL1L0Param, iter0, scaleAKOffsetStride, scaleBKOffsetStride, scaleAKOffset, scaleBKOffset,
                biasBtOffset, isFirstSplitK, isLastSplitK, tensorScaleAL1, tensorScaleBL1, tensorAL1, tensorBL1,
                tensorBiasL1, tensorL0C);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
        if (scaleKIterIdx + 1 == scaleKIter || iter0 + 1 == kL1Iter_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + scaleL1BufId);
            scaleLoopCnt_++;
            scaleKIterIdx = 0;
        } else {
            scaleKIterIdx++;
        }
        abL1LoopCnt_++;
    }

    template <typename TensorScaleA, typename TensorScaleB>
    __aicore__ inline auto CopyScalesToL1(TensorScaleA const& gmScaleA, TensorScaleB const& gmScaleB,
                                          const TileL1L0Param& tileL1L0Param, uint64_t scaleL1BufId, uint64_t kL1Offset,
                                          uint64_t scaleAGmOffset, uint64_t scaleBGmOffset, bool needCopyScale)
    {
        const uint64_t scaleKL1Len = MxScaleKLen<BType>(scaleKL1_);
        const uint64_t scaleBL1Offset = l1BufferScaleBOffset_[scaleL1BufId];
        auto layoutScaleBL1 = asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleBLayoutC0Trait>(
            scaleKL1Len, tileL1L0Param.curN);
        auto tensorScaleBL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleBType>(scaleBL1Offset), layoutScaleBL1);
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE) {
            return CopyPartialScalesToL1(gmScaleA, gmScaleB, tensorScaleBL1, tileL1L0Param, scaleL1BufId, kL1Offset,
                                         scaleAGmOffset, scaleBGmOffset, needCopyScale);
        } else {
            return CopyFullLoadScalesToL1(gmScaleA, gmScaleB, tensorScaleBL1, tileL1L0Param, scaleL1BufId, kL1Offset,
                                          scaleBGmOffset, needCopyScale);
        }
    }

    template <typename TensorScaleA, typename TensorScaleB, typename TensorScaleBL1>
    __aicore__ inline auto CopyPartialScalesToL1(TensorScaleA const& gmScaleA, TensorScaleB const& gmScaleB,
                                                 TensorScaleBL1& tensorScaleBL1, const TileL1L0Param& tileL1L0Param,
                                                 uint64_t scaleL1BufId, uint64_t kL1Offset, uint64_t scaleAGmOffset,
                                                 uint64_t scaleBGmOffset, bool needCopyScale)
    {
        const uint64_t scaleAL1Offset = l1BufferScaleAOffset_[scaleL1BufId];
        const uint64_t scaleAKL1Len = MxScaleKLen<AType>(scaleKL1_);
        auto layoutScaleAL1 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleALayoutC0Trait>(
            tileL1L0Param.curM, scaleAKL1Len);
        auto tensorScaleAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(scaleAL1Offset), layoutScaleAL1);
        if (needCopyScale) {
            auto CopyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                     Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + scaleL1BufId);
            const uint64_t curScaleKL1 = Min(scaleKL1_, k_ - kL1Offset);
            const uint64_t curScaleAKLen = MxScaleKLen<AType>(curScaleKL1);
            const uint64_t curScaleBKLen = MxScaleKLen<BType>(curScaleKL1);
            auto gmBlockScaleA = gmScaleA.slice(asc::te::make_coord(0, scaleAGmOffset),
                                                asc::te::make_shape(tileL1L0Param.curM, curScaleAKLen));
            asc::te::copy(CopyScaleGM2L1, tensorScaleAL1, gmBlockScaleA);
            CopyScaleBToL1(gmScaleB, tensorScaleBL1, tileL1L0Param, scaleBGmOffset, curScaleBKLen);
        }
        return ScalePair<decltype(tensorScaleAL1), TensorScaleBL1>{tensorScaleAL1, tensorScaleBL1};
    }

    template <typename TensorScaleA, typename TensorScaleB, typename TensorScaleBL1>
    __aicore__ inline auto CopyFullLoadScalesToL1(TensorScaleA const& gmScaleA, TensorScaleB const& gmScaleB,
                                                  TensorScaleBL1& tensorScaleBL1, const TileL1L0Param& tileL1L0Param,
                                                  uint64_t scaleL1BufId, uint64_t kL1Offset, uint64_t scaleBGmOffset,
                                                  bool needCopyScale)
    {
        const uint64_t scaleAL1Offset = l1BufferScaleAOffset_[0];
        const uint64_t scaleKLen = MxScaleKLen<AType>(k_);
        auto layoutScaleAL1 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleALayoutC0Trait>(
            tileL1L0Param.curM, scaleKLen);
        auto tensorScaleAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleAType>(scaleAL1Offset), layoutScaleAL1);
        auto CopyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                 Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
        if (needCopyScale) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + scaleL1BufId);
            const uint64_t curScaleKL1 = Min(scaleKL1_, k_ - kL1Offset);
            const uint64_t curScaleBKLen = MxScaleKLen<BType>(curScaleKL1);
            CopyScaleBToL1(gmScaleB, tensorScaleBL1, tileL1L0Param, scaleBGmOffset, curScaleBKLen);
        }
        if (abL1LoopCnt_ == 0) {
            asc::te::copy(CopyScaleGM2L1, tensorScaleAL1, gmScaleA);
        }
        return ScalePair<decltype(tensorScaleAL1), TensorScaleBL1>{tensorScaleAL1, tensorScaleBL1};
    }

    template <typename TensorScaleB, typename TensorScaleBL1>
    __aicore__ inline void CopyScaleBToL1(TensorScaleB const& gmScaleB, TensorScaleBL1& tensorScaleBL1,
                                          const TileL1L0Param& tileL1L0Param, uint64_t scaleBGmOffset,
                                          uint64_t curScaleBKLen)
    {
        if constexpr (CONCAT_N) {
            auto gmBlockScaleB = gmScaleB.slice(asc::te::make_coord(scaleBGmOffset, 0),
                                                asc::te::make_shape(curScaleBKLen, tileL1L0Param.curGmN));
            auto copyConcat = asc::te::make_copy(Blaze::Gemm::Tile::CopyConcatGM2L1{});
            asc::te::copy(copyConcat.with(Blaze::Gemm::Tile::CopyConcatGM2L1Params{n_, k_}), tensorScaleBL1,
                          gmBlockScaleB);
        } else {
            auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
            auto gmBlockScaleB = gmScaleB.slice(asc::te::make_coord(scaleBGmOffset, 0),
                                                asc::te::make_shape(curScaleBKLen, tileL1L0Param.curGmN));
            asc::te::copy(copyGM2L1, tensorScaleBL1, gmBlockScaleB);
        }
    }

    template <bool Dn2NzMTE2TransA, typename TensorA>
    __aicore__ inline auto CopyAToL1(TensorA const& gmA, const TileL1L0Param& tileL1L0Param, uint64_t l1BufId,
                                     uint64_t kL1Offset)
    {
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{}, Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE) {
            const uint64_t aL1Offset = l1BufferAOffset_[l1BufId];
            auto layoutAL1 = MakeLayoutAL1<Dn2NzMTE2TransA>{}(tileL1L0Param.curM, tileL1L0Param.curPadKL1);
            auto gmBlockA = gmA.slice(asc::te::make_coord(0, kL1Offset),
                                      asc::te::make_shape(tileL1L0Param.curM, tileL1L0Param.curGmKL1));
            auto tensorAL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(aL1Offset),
                                                  layoutAL1);
            if constexpr (NEED_K_ZERO_PADDING) {
                Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
            }
            asc::te::copy(copyGM2L1, tensorAL1, gmBlockA);
            return tensorAL1;
        } else {
            const uint64_t aL1Offset = l1BufferAOffset_[0];
            auto layoutAL1 = MakeLayoutAL1<Dn2NzMTE2TransA>{}(tileL1L0Param.curM, Align64(k_));
            auto tensorTotalAL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(aL1Offset),
                                                       layoutAL1);
            auto tensorAL1 = tensorTotalAL1.slice(asc::te::make_coord(0, kL1Offset),
                                                  asc::te::make_shape(tileL1L0Param.curM, tileL1L0Param.curPadKL1));
            if (abL1LoopCnt_ < kL1Iter_) {
                auto gmBlockA = gmA.slice(asc::te::make_coord(0, kL1Offset),
                                          asc::te::make_shape(tileL1L0Param.curM, tileL1L0Param.curGmKL1));
                if constexpr (NEED_K_ZERO_PADDING) {
                    Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
                }
                asc::te::copy(copyGM2L1, tensorAL1, gmBlockA);
            }
            return tensorAL1;
        }
    }

    template <typename TensorBias>
    __aicore__ inline auto CopyBiasToL1(TensorBias const& gmBias, const TileL1L0Param& tileL1L0Param,
                                        uint64_t scaleL1BufId, uint64_t iter0, bool isFirstSplitK)
    {
        const uint64_t biasL1Offset = l1BufferBiasOffset_[scaleL1BufId];
        auto layoutBiasL1 = asc::te::frame_layout_format<asc::te::nd_ext_layout_ptn>{}(1UL,
                                                                                       Align16(tileL1L0Param.curN));
        auto tensorBiasL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, BiasType>(biasL1Offset),
                                                 layoutBiasL1);
        if (isBias_ && iter0 == 0 && isFirstSplitK) {
            auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
            if constexpr (CONCAT_N) {
#pragma unroll
                for (uint64_t branchIdx = 0; branchIdx < SWIGLU_BRANCH_COUNT; ++branchIdx) {
                    // Separate one-row copies preserve the GM stride between gate and linear.
                    auto src = gmBias.slice(asc::te::make_coord(branchIdx, 0UL),
                                            asc::te::make_shape(1UL, tileL1L0Param.curGmN));
                    auto dst = tensorBiasL1.slice(asc::te::make_coord(0UL, branchIdx * tileL1L0Param.curGmN),
                                                  asc::te::make_shape(1UL, tileL1L0Param.curGmN));
                    asc::te::copy(copyGM2L1, dst, src);
                }
            } else {
                asc::te::copy(copyGM2L1, tensorBiasL1, gmBias);
            }
        }
        return tensorBiasL1;
    }

    template <bool Dn2NzMTE2TransB, typename TensorB>
    __aicore__ inline auto CopyBToL1(TensorB const& gmB, const TileL1L0Param& tileL1L0Param, uint64_t l1BufId,
                                     uint64_t kL1Offset)
    {
        const uint64_t bL1Offset = l1BufferBOffset_[l1BufId];
        auto layoutBL1 = MakeLayoutBL1<Dn2NzMTE2TransB>{}(tileL1L0Param.curPadKL1, tileL1L0Param.curN);
        auto tensorBL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, BType>(bL1Offset),
                                              layoutBL1);
        auto gmBlockB = gmB.slice(asc::te::make_coord(kL1Offset, 0),
                                  asc::te::make_shape(tileL1L0Param.curGmKL1, tileL1L0Param.curGmN));
        if constexpr (NEED_K_ZERO_PADDING) {
            Blaze::Gemm::Tile::PadMxKBL1::PadZero(tensorBL1, gmBlockB);
        }
        if constexpr (CONCAT_N) {
            if constexpr (WEIGHT_NZ) {
                auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                    Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
#pragma unroll
                for (uint64_t branchIdx = 0; branchIdx < SWIGLU_BRANCH_COUNT; ++branchIdx) {
                    auto src = gmB.slice(asc::te::make_coord(kL1Offset, branchIdx * (n_ >> 1)),
                                         asc::te::make_shape(tileL1L0Param.curGmKL1, tileL1L0Param.curGmN));
                    auto dst = tensorBL1.slice(asc::te::make_coord(0UL, branchIdx * tileL1L0Param.curGmN),
                                               asc::te::make_shape(tileL1L0Param.curPadKL1, tileL1L0Param.curGmN));
                    asc::te::copy(copyGM2L1, dst, src);
                }
            } else {
                auto copyConcat = asc::te::make_copy(Blaze::Gemm::Tile::CopyConcatGM2L1{});
                asc::te::copy(copyConcat.with(Blaze::Gemm::Tile::CopyConcatGM2L1Params{n_, k_}), tensorBL1, gmBlockB);
            }
        } else {
            auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
            asc::te::copy(copyGM2L1, tensorBL1, gmBlockB);
        }
        return tensorBL1;
    }

    template <typename TensorScaleAL1, typename TensorScaleBL1, typename TensorAL1, typename TensorBL1,
              typename TensorBiasL1, typename TensorL0C>
    __aicore__ inline void Iterate(const TileL1L0Param& tileL1L0Param, uint64_t iter0, uint64_t scaleAKL1Len,
                                   uint64_t scaleBKL1Len, uint64_t scaleAKOffset, uint64_t scaleBKOffset,
                                   uint64_t biasBtOffset, bool isFirstSplitK, bool isLastSplitK,
                                   TensorScaleAL1& tensorScaleAL1, TensorScaleBL1& tensorScaleBL1, TensorAL1& tensorAL1,
                                   TensorBL1& tensorBL1, TensorBiasL1& tensorBiasL1, TensorL0C& tensorL0C)
    {
        auto tensorBlockScaleBL1 = tensorScaleBL1.slice(asc::te::make_coord(scaleBKOffset, 0),
                                                        asc::te::make_shape(scaleBKL1Len, tileL1L0Param.curN));
        auto tensorBlockScaleAL1 = tensorScaleAL1.slice(asc::te::make_coord(0, scaleAKOffset),
                                                        asc::te::make_shape(tileL1L0Param.curM, scaleAKL1Len));
        const uint64_t baseK = baseK_;
        const bool hasBias = isBias_;
        const uint64_t kL0Iter = Blaze::Gemm::CeilDiv(tileL1L0Param.curGmKL1, baseK);
        const uint64_t scaleAK0OffsetStride = MxScaleKLen<AType>(baseK);
        const uint64_t scaleBK0OffsetStride = MxScaleKLen<BType>(baseK);
        const bool needBiasInL1 = hasBias && iter0 == 0 && isFirstSplitK;
        auto layoutBt = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1UL, Align16(tileL1L0Param.curN));
        auto tensorBt = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::bias, float>(biasBtOffset),
                                             layoutBt);
        for (uint16_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
            ProcessL0Iteration(tileL1L0Param, iter0, iter1, kL0Iter, scaleAK0OffsetStride, scaleBK0OffsetStride,
                               isFirstSplitK, isLastSplitK, needBiasInL1, tensorBlockScaleAL1, tensorBlockScaleBL1,
                               tensorAL1, tensorBL1, tensorBiasL1, tensorL0C, tensorBt);
        }
    }

    template <typename TensorScaleAL1, typename TensorScaleBL1, typename TensorAL1, typename TensorBL1,
              typename TensorBiasL1, typename TensorL0C, typename TensorBT>
    __aicore__ inline void ProcessL0Iteration(const TileL1L0Param& tileL1L0Param, uint64_t iter0, uint16_t iter1,
                                              uint64_t kL0Iter, uint64_t scaleAK0OffsetStride,
                                              uint64_t scaleBK0OffsetStride, bool isFirstSplitK, bool isLastSplitK,
                                              bool needBiasInL1, TensorScaleAL1& tensorBlockScaleAL1,
                                              TensorScaleBL1& tensorBlockScaleBL1, TensorAL1& tensorAL1,
                                              TensorBL1& tensorBL1, TensorBiasL1& tensorBiasL1, TensorL0C& tensorL0C,
                                              TensorBT& tensorBt)
    {
        const uint64_t kL0Offset = iter1 * baseK_;
        const uint64_t curKL0 = Min(baseK_, tileL1L0Param.curPadKL1 - kL0Offset);
        const uint64_t scaleAKL0Len = MxScaleKLen<AType>(curKL0);
        const uint64_t scaleBKL0Len = MxScaleKLen<BType>(curKL0);
        const uint64_t scaleAK0Offset = iter1 * scaleAK0OffsetStride;
        const uint64_t scaleBK0Offset = iter1 * scaleBK0OffsetStride;
        const uint64_t l0PingPongId = l0PingPong_ & 1;
        constexpr uint64_t halfL0Size = AscendC::TOTAL_L0A_SIZE >> 1;
        const uint64_t l0Offset = halfL0Size * l0PingPongId;
        const uint16_t mte1WaitMFlag = static_cast<uint16_t>(l0PingPongId + M_MTE1_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);
        auto tensorAL0 = CopyAToL0(tensorAL1, tensorBlockScaleAL1, tileL1L0Param, kL0Offset, scaleAK0Offset, curKL0,
                                   scaleAKL0Len, l0Offset);
        const bool needBias = needBiasInL1 && iter1 == 0;
        if (needBias) {
            auto CopyL12BT = asc::te::make_copy(asc::te::copy_l1_to_biastable{});
            asc::te::copy(CopyL12BT, tensorBt, tensorBiasL1);
        }
        auto tensorBL0 = CopyBToL0(tensorBL1, tensorBlockScaleBL1, tileL1L0Param, kL0Offset, scaleBK0Offset, curKL0,
                                   scaleBKL0Len, l0Offset);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPongId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPongId);
        const bool isFinalAccumulation = (iter0 + 1 == kL1Iter_) && (iter1 + 1 == kL0Iter) && isLastSplitK;
        const bool initCMatrix = iter0 == 0 && iter1 == 0 && isFirstSplitK && !needBias;
        Mmad(tileL1L0Param, isFinalAccumulation, initCMatrix, needBias, curKL0, tensorL0C, tensorAL0, tensorBL0,
             tensorBt);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);
        l0PingPong_++;
    }

    template <typename TensorAL1, typename TensorScaleAL1>
    __aicore__ inline auto CopyAToL0(TensorAL1& tensorAL1, TensorScaleAL1& tensorScaleAL1,
                                     const TileL1L0Param& tileL1L0Param, uint64_t kL0Offset, uint64_t scaleK0Offset,
                                     uint64_t curKL0, uint64_t scaleKL0Len, uint64_t l0Offset)
    {
        auto layoutAL0 = asc::te::make_frame_layout<asc::te::nz_layout_ptn,
                                                    AscendC::Std::Int<asc::te::c0_element<AType>>>(tileL1L0Param.curM,
                                                                                                   curKL0);
        auto tensorAL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset),
                                              layoutAL0);
        auto tensorBlockAL1 = tensorAL1.slice(asc::te::make_coord(0, kL0Offset),
                                              asc::te::make_shape(tileL1L0Param.curM, curKL0));
        auto CopyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
        asc::te::copy(CopyL12L0A, tensorAL0, tensorBlockAL1);
        auto layoutScaleAL0 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleALayoutC0Trait>(
            tileL1L0Param.curM, scaleKL0Len);
        auto tensorScaleAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleAType>(l0Offset / GetScaleDivisor<AType>()),
            layoutScaleAL0);
        auto CopyL12L0ScaleA = asc::te::make_copy(asc::te::copy_l1_to_l0scalea{});
        asc::te::copy(CopyL12L0ScaleA, tensorScaleAL0,
                      tensorScaleAL1.slice(asc::te::make_coord(0, scaleK0Offset),
                                           asc::te::make_shape(tileL1L0Param.curM, scaleKL0Len)));
        return tensorAL0;
    }

    template <typename TensorBL1, typename TensorScaleBL1>
    __aicore__ inline auto CopyBToL0(TensorBL1& tensorBL1, TensorScaleBL1& tensorScaleBL1,
                                     const TileL1L0Param& tileL1L0Param, uint64_t kL0Offset, uint64_t scaleK0Offset,
                                     uint64_t curKL0, uint64_t scaleKL0Len, uint64_t l0Offset)
    {
        auto layoutBL0 = asc::te::make_frame_layout<asc::te::zn_layout_ptn,
                                                    AscendC::Std::Int<asc::te::c0_element<BType>>>(curKL0,
                                                                                                   tileL1L0Param.curN);
        auto tensorBL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0b, BType>(l0Offset),
                                              layoutBL0);
        auto tensorBlockBL1 = tensorBL1.slice(asc::te::make_coord(kL0Offset, 0),
                                              asc::te::make_shape(curKL0, tileL1L0Param.curN));
        auto CopyL12L0B = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        asc::te::copy(CopyL12L0B, tensorBL0, tensorBlockBL1);
        auto layoutScaleBL0 = asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleBLayoutC0Trait>(
            scaleKL0Len, tileL1L0Param.curN);
        auto tensorScaleBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleBType>(l0Offset / GetScaleDivisor<BType>()),
            layoutScaleBL0);
        auto CopyL12L0ScaleB = asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{});
        asc::te::copy(CopyL12L0ScaleB, tensorScaleBL0,
                      tensorScaleBL1.slice(asc::te::make_coord(scaleK0Offset, 0),
                                           asc::te::make_shape(scaleKL0Len, tileL1L0Param.curN)));
        return tensorBL0;
    }

    template <typename TensorL0C, typename TensorAL0, typename TensorBL0, typename TensorBT>
    __aicore__ inline void Mmad(const TileL1L0Param& tileL1L0Param, bool isFinalAccumulation, bool initCMatrix,
                                bool needBias, uint64_t curKL0, TensorL0C& tensorL0C, TensorAL0 const& tensorAL0,
                                TensorBL0 const& tensorBL0, TensorBT const& tensorBt)
    {
        asc::te::mmad_params params;
        params.m = static_cast<uint16_t>(tileL1L0Param.curM);
        params.k = static_cast<uint16_t>(curKL0);
        params.n = static_cast<uint16_t>(tileL1L0Param.curN);
        params.unit_flag = isFinalAccumulation ? asc::te::unit_flag_mode::enable_update :
                                                 asc::te::unit_flag_mode::enable_keep;
        params.init_with_zero = initCMatrix;
        if (needBias) {
            asc::te::mmad(
                asc::te::mmad_atom<asc::te::mmad_traits<asc::te::mmad_operation, Blaze::Gemm::Tile::MmadTraitMX>>{}
                    .with(params),
                tensorL0C, tensorAL0, tensorBL0, tensorBt);
        } else {
            asc::te::mmad(
                asc::te::mmad_atom<asc::te::mmad_traits<asc::te::mmad_operation, Blaze::Gemm::Tile::MmadTraitMX>>{}
                    .with(params),
                tensorL0C, tensorAL0, tensorBL0);
        }
    }

    template <typename TensorC, typename TensorL0C>
    __aicore__ inline void CopyL0CToOut(TensorC const& tensorOut, TensorL0C& tensorL0C,
                                        const TileL1L0Param& tileL1L0Param)
    {
        if constexpr (AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC>, asc::te::location::ub>) {
            if constexpr (DispatchPolicy::L0C2UB_MODE == L0C2UB_MODE_DUAL_DST_SPLIT_M) {
                auto CopyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{},
                                                     Blaze::Gemm::Tile::CopyL0C2UBTraitSplitM{});
                constexpr uint64_t ubAlignElements = asc::te::c0_element<CType>;
                // Align the transfer width to 32 bytes; tensorOut retains the epilogue's row stride.
                auto tensorL0CAligned = tensorL0C.slice(
                    asc::te::make_coord(0L, 0L),
                    asc::te::make_shape((tileL1L0Param.curM + 1) & ~1, CeilAlign(tileL1L0Param.curN, ubAlignElements)));
                asc::te::copy(CopyL0C2UB.with(asc::te::l0c_to_ub_params(asc::te::unit_flag_mode::enable_update)),
                              tensorOut, tensorL0CAligned);
            } else {
                auto CopyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{});
                asc::te::copy(CopyL0C2UB.with(asc::te::l0c_to_ub_params(asc::te::unit_flag_mode::enable_update)),
                              tensorOut, tensorL0C);
            }
        } else {
            auto CopyL0C2GM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
            asc::te::copy(CopyL0C2GM.with(asc::te::l0c_to_gm_params(asc::te::unit_flag_mode::enable_update)), tensorOut,
                          tensorL0C);
        }
    }

    uint64_t k_;
    uint64_t n_{0}; // Full GM N, used only by concat-N copies.
    uint64_t l1BufNum_{1};
    uint64_t kL1Iter_{0};
    uint64_t kL1_{1};
    uint64_t scaleKL1_{1};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    uint64_t abL1LoopCnt_{0};
    uint64_t scaleLoopCnt_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
    uint64_t splitKNum_{1};
    bool dn2NzMTE2TransA_{false};
    bool dn2NzMTE2TransB_{false};

    uint64_t l1BufferAOffset_[QUADRUPLE_BUFFER_COUNT] = {0UL};   // default 4 buffer
    uint64_t l1BufferBOffset_[QUADRUPLE_BUFFER_COUNT] = {0UL};   // default 4 buffer
    uint64_t l1BufferScaleAOffset_[DOUBLE_BUFFER_COUNT] = {0UL}; // default 2 buffer
    uint64_t l1BufferScaleBOffset_[DOUBLE_BUFFER_COUNT] = {0UL}; // default 2 buffer
    uint64_t l1BufferBiasOffset_[DOUBLE_BUFFER_COUNT] = {0UL};   // default 2 buffer
    bool enableL0cPingPong_{false};
    bool isBias_{false};
};
} // namespace Block
} // namespace Gemm
} // namespace Blaze
