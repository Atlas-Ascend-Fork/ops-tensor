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
 * \file block_mmad_qbmm_mx_l0c_pingpong.h
 * \brief Qbmm MX BlockMmad perf template with L0C ping-pong.
 *
 * Performs L1/L0 tiling with multi-buffer pipelining for A, B, scaleA, scaleB and bias.
 * Supports both NONE_FULL_LOAD_MODE (A streamed per K-iteration) and A_FULL_LOAD_MODE
 * (A fully loaded into L1 once and reused across K-iterations).
 * Copies operands from GM to L1, then L1 to L0A/L0B for MMAD accumulation in L0C.
 * Uses L0C double buffering to overlap MMAD accumulation and fixpipe output when enabled.
 * Handles FP4/FP8 data types and weight NZ layout; output via L0C->GM or L0C->UB (fixpipe).
 */

#pragma once
#include "kernel_basic_intf.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/block/block_mmad_decl.h"
#include "tensor_api/tensor.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/gemm/tile/tile_trait.h"

namespace Blaze {
namespace Gemm {
namespace Block {
template <uint64_t AFullLoadMode_, bool AtomicAdd_, class ScheduleType_, class AType_, class LayoutA_, class BType_,
          class LayoutB_, class CType_, class LayoutC_, class BiasType_, class LayoutBias_>
class BlockMmad<MatmulWithScaleMxL0CPingpong<AFullLoadMode_, AtomicAdd_, ScheduleType_>, AType_, LayoutA_, BType_,
                LayoutB_, CType_, LayoutC_, BiasType_, LayoutBias_> {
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
    using DispatchPolicy = MatmulWithScaleMxL0CPingpong<AFullLoadMode_, AtomicAdd_, ScheduleType_>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool WEIGHT_NZ = IsWeightNz<LayoutB>::value;
    static constexpr bool TRANS_A = IsTrans<LayoutA>::value;
    static constexpr bool TRANS_B = IsTrans<LayoutB>::value;
    // MX scale is fp8_e8m0_t (1 byte per 32 K elements); HiF4 scale is hif4_scale (4 bytes per 64 K
    // elements). A and B of one kernel share the scale type, so it follows AType.
    using ScaleType = MxScaleType<AType>;
    using ScaleLayoutC0Trait = AscendC::Std::conditional_t<IsHif4<AType>(), asc::te::c0_element_half,
                                                           AscendC::Std::Int<SCALE_C0>>;

    struct L1Params {
        uint64_t kL1;
        uint64_t scaleKL1;
        uint64_t l1BufNum;
    };

    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        GM_ADDR scaleAGmAddr{nullptr};
        GM_ADDR scaleBGmAddr{nullptr};
        // Optional compute M/N; zero keeps the legacy path.
        uint32_t mL0{0};
        uint32_t nL0{0};
        ProblemShape problemShape{};
        BlockShape l1TileShape{};
        L1Params l1Params{};
        bool isBias{false};
        bool dbL0C{false};
        uint64_t splitKNum{1};
        uint64_t kL0{0}; // A zero kL0 selects the legacy GemmUniversal entry.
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
        Params params{};
        params.problemShape = problemShape;
        params.l1TileShape = {asc::te::get<IDX_M_IDX>(l0TileShape), asc::te::get<IDX_N_IDX>(l0TileShape),
                              static_cast<int64_t>(l1Params.kL1), 0};
        params.kL0 = asc::te::get<IDX_K_IDX>(l0TileShape);
        params.l1Params = l1Params;
        params.isBias = isBias;
        params.dbL0C = dbL0C;
        params.splitKNum = splitKNum;
        Init(params);
    }

    __aicore__ inline void Init(const Params& params)
    {
        k_ = asc::te::get<IDX_K_IDX>(params.problemShape);
        kL1_ = asc::te::get<IDX_K_IDX>(params.l1TileShape);
        scaleKL1_ = params.l1Params.scaleKL1;
        splitKNum_ = params.splitKNum;
        abL1LoopCnt_ = 0UL;
        scaleLoopCnt_ = 0UL;
        l0PingPong_ = 0UL;
        l0cPingPong_ = 0UL;
        uint64_t baseM = asc::te::get<IDX_M_IDX>(params.l1TileShape);
        baseN_ = asc::te::get<IDX_N_IDX>(params.l1TileShape);
        baseK_ = params.kL0;
        explicitL0Plan_ = params.mL0 != 0 && params.nL0 != 0;
        mL0_ = params.mL0;
        nL0_ = params.nL0;
        constexpr uint64_t halfL0cSize = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT;
        needSplitN_ = !explicitL0Plan_ && baseM * baseN_ * sizeof(float) >= halfL0cSize;
        enableL0cPingPong_ = params.dbL0C && (explicitL0Plan_ ? mL0_ == baseM && nL0_ == baseN_ : !needSplitN_);
        isBias_ = params.isBias;
        l1BufNum_ = params.l1Params.l1BufNum;
        constexpr uint64_t sizeShift = IsFp4<AType>() ? 1 : 0;
        uint64_t l1HalfBufNum = l1BufNum_ >> 1;
        uint64_t bL1OneBuffer = (baseN_ * kL1_) >> sizeShift;
        uint64_t scaleBL1OneBuffer = baseN_ * MxScaleKLen<AType>(scaleKL1_) * sizeof(ScaleType);
        uint64_t biasL1OneBuffer = isBias_ ? baseN_ * sizeof(BiasType) : 0;
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE) {
            InitNoneFullLoadL1BufferOffsets(baseM, l1HalfBufNum, bL1OneBuffer, scaleBL1OneBuffer, biasL1OneBuffer);
        } else {
            InitAFullLoadL1BufferOffsets(baseM, l1HalfBufNum, bL1OneBuffer, scaleBL1OneBuffer, biasL1OneBuffer);
        }
        kL1Iter_ = CeilDiv(k_, kL1_);
    }

    template <typename TensorA_, typename TensorB_, typename TensorScaleA_, typename TensorScaleB_,
              typename TensorBias_, typename TensorC_>
    __aicore__ inline void operator()(TensorA_ const& gmA, TensorB_ const& gmB, TensorScaleA_ const& gmScaleA,
                                      TensorScaleB_ const& gmScaleB, TensorBias_ const& gmBias, TensorC_ const& gmC,
                                      BlockShape const& singleShape, uint64_t splitKIdx = 0)
    {
        TileL1L0Param tileL1L0Param;
        tileL1L0Param.curM = asc::te::get<IDX_M_TILEIDX>(singleShape);
        tileL1L0Param.curN = asc::te::get<IDX_N_TILEIDX>(singleShape);
        const bool isFirstSplitK = splitKIdx == 0;
        const bool isLastSplitK = splitKIdx == splitKNum_ - 1;
        const uint64_t scaleKIter = CeilDiv(scaleKL1_, kL1_);
        uint64_t scaleKIterIdx = 0;
        const uint64_t scaleKOffsetStride = MxScaleKLen<AType>(kL1_);
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            ProcessL1Iteration(gmA, gmB, gmScaleA, gmScaleB, gmBias, gmC, tileL1L0Param, iter0, scaleKOffsetStride,
                               scaleKIter, scaleKIterIdx, isFirstSplitK, isLastSplitK);
        }
        if (isLastSplitK && enableL0cPingPong_) {
            l0cPingPong_++;
        }
    }

private:
    static constexpr uint64_t C0_SIZE = IsFp4<AType>() ? C0_SIZE_B4 : C0_SIZE_B8;
    static constexpr uint64_t L0_PING_PONG_MASK = DOUBLE_BUFFER_COUNT - 1UL;
    using MakeLayoutAL1 = AscendC::Std::conditional_t<
        TRANS_A, asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE>>>;
    using MakeLayoutBL1 = AscendC::Std::conditional_t<
        TRANS_B, asc::te::frame_layout_format<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE>>>;

    struct TileL1L0Param {
        uint64_t curM = 0;
        uint64_t curN = 0;
        uint64_t curGmKL1 = 0;
        uint64_t curPadKL1 = 0; // pad to 64 align
    };

    template <typename TensorScaleA_, typename TensorScaleB_>
    struct ScalePair {
        TensorScaleA_ scaleA;
        TensorScaleB_ scaleB;
    };

    // Which operand is shared between M/N iterations: it stays in the L0 half sharedPingPongId instead
    // of taking the ping-pong half of this call. The sync flags always follow the other operand.
    enum class SharedOperand : uint8_t { NONE, B, A };

    // Indices of the L1 tensor list: scale A, scale B, A, B, bias.
    static constexpr uint64_t TENSOR_LIST_SCALE_A = 0UL;
    static constexpr uint64_t TENSOR_LIST_SCALE_B = 1UL;
    static constexpr uint64_t TENSOR_LIST_A = 2UL;
    static constexpr uint64_t TENSOR_LIST_B = 3UL;
    static constexpr uint64_t TENSOR_LIST_BIAS = 4UL;

    __aicore__ inline uint64_t AlignC0(uint64_t value)
    {
        if constexpr (IsFp4<AType>()) {
            return Align64(value);
        } else {
            return Align32(value);
        }
    }

    __aicore__ inline uint64_t GetAlignedSplitSize(uint64_t value)
    {
        uint64_t splitSize = CeilAlign(CeilDiv(value, DOUBLE_BUFFER_COUNT), C0_SIZE);
        return splitSize < value ? splitSize : value;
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
        uint64_t scaleAL1OneBuffer = baseM * MxScaleKLen<AType>(scaleKL1_) * sizeof(ScaleType);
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
        uint64_t scaleAL1OneBuffer = baseM * MxScaleKLen<AType>(k_) * sizeof(ScaleType);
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

    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorBias,
              typename TensorC>
    __aicore__ inline void ProcessL1Iteration(TensorA const& gmA, TensorB const& gmB, TensorScaleA const& gmScaleA,
                                              TensorScaleB const& gmScaleB, TensorBias const& gmBias,
                                              TensorC const& gmC, TileL1L0Param& tileL1L0Param, uint64_t iter0,
                                              uint64_t scaleKOffsetStride, uint64_t scaleKIter, uint64_t& scaleKIterIdx,
                                              bool isFirstSplitK, bool isLastSplitK)
    {
        const uint64_t l1BufId = GetL1BufferId(abL1LoopCnt_);
        const uint64_t scaleL1BufId = scaleLoopCnt_ & 1;
        const uint64_t kL1Offset = iter0 * kL1_;
        const uint64_t scaleGmOffset = iter0 * scaleKOffsetStride;
        auto scalePair = CopyScalesToL1(gmScaleA, gmScaleB, tileL1L0Param, scaleL1BufId, kL1Offset, scaleGmOffset,
                                        scaleKIterIdx == 0);
        auto& tensorScaleAL1 = scalePair.scaleA;
        auto& tensorScaleBL1 = scalePair.scaleB;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1BufId);
        tileL1L0Param.curGmKL1 = (iter0 + 1 == kL1Iter_) ? (k_ - kL1Offset) : kL1_;
        tileL1L0Param.curPadKL1 = Align64(tileL1L0Param.curGmKL1);
        auto tensorAL1 = CopyAToL1(gmA, tileL1L0Param, l1BufId, kL1Offset);
        auto tensorBiasL1 = CopyBiasToL1(gmBias, tileL1L0Param, scaleL1BufId, iter0, isFirstSplitK);
        auto tensorBL1 = CopyBToL1(gmB, tileL1L0Param, l1BufId, kL1Offset);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1BufId);
        const uint64_t scaleKOffset = scaleKIterIdx * scaleKOffsetStride;
        uint64_t scaleAKOffset = scaleKOffset;
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == A_FULL_LOAD_MODE) {
            scaleAKOffset = scaleGmOffset;
        }
        const uint64_t biasBtOffset = baseN_ * scaleL1BufId * sizeof(float);
        Iterate(tileL1L0Param, iter0, scaleKOffsetStride, scaleKOffset, scaleAKOffset, biasBtOffset, isFirstSplitK,
                isLastSplitK, tensorScaleAL1, tensorScaleBL1, tensorAL1, tensorBL1, tensorBiasL1, gmC);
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

    template <typename TensorScaleA_, typename TensorScaleB_>
    __aicore__ inline auto CopyScalesToL1(TensorScaleA_ const& gmScaleA, TensorScaleB_ const& gmScaleB,
                                          const TileL1L0Param& tileL1L0Param, uint64_t scaleL1BufId, uint64_t kL1Offset,
                                          uint64_t scaleGmOffset, bool needCopyScale)
    {
        const uint64_t scaleKL1Len = MxScaleKLen<AType>(scaleKL1_);
        const uint64_t scaleBL1Offset = l1BufferScaleBOffset_[scaleL1BufId];
        auto layoutScaleBL1 = asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleLayoutC0Trait>(
            scaleKL1Len, tileL1L0Param.curN);
        auto tensorScaleBL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleType>(scaleBL1Offset), layoutScaleBL1);
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE) {
            return CopyPartialScalesToL1(gmScaleA, gmScaleB, tensorScaleBL1, tileL1L0Param, scaleL1BufId, kL1Offset,
                                         scaleGmOffset, scaleKL1Len, needCopyScale);
        } else {
            return CopyFullLoadScalesToL1(gmScaleA, gmScaleB, tensorScaleBL1, tileL1L0Param, scaleL1BufId, kL1Offset,
                                          scaleGmOffset, needCopyScale);
        }
    }

    template <typename TensorScaleA, typename TensorScaleB, typename TensorScaleBL1>
    __aicore__ inline auto CopyPartialScalesToL1(TensorScaleA const& gmScaleA, TensorScaleB const& gmScaleB,
                                                 TensorScaleBL1& tensorScaleBL1, const TileL1L0Param& tileL1L0Param,
                                                 uint64_t scaleL1BufId, uint64_t kL1Offset, uint64_t scaleGmOffset,
                                                 uint64_t scaleKL1Len, bool needCopyScale)
    {
        const uint64_t scaleAL1Offset = l1BufferScaleAOffset_[scaleL1BufId];
        auto layoutScaleAL1 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleLayoutC0Trait>(tileL1L0Param.curM,
                                                                                                     scaleKL1Len);
        auto tensorScaleAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleType>(scaleAL1Offset), layoutScaleAL1);
        if (needCopyScale) {
            auto CopyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                     Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + scaleL1BufId);
            const uint64_t curScaleKL1 = Min(scaleKL1_, k_ - kL1Offset);
            const uint64_t curScaleKLen = MxScaleKLen<AType>(curScaleKL1);
            auto gmBlockScaleA = gmScaleA.slice(asc::te::make_coord(0, scaleGmOffset),
                                                asc::te::make_shape(tileL1L0Param.curM, curScaleKLen));
            asc::te::copy(CopyScaleGM2L1, tensorScaleAL1, gmBlockScaleA);
            auto gmBlockScaleB = gmScaleB.slice(asc::te::make_coord(scaleGmOffset, 0),
                                                asc::te::make_shape(curScaleKLen, tileL1L0Param.curN));
            asc::te::copy(CopyScaleGM2L1, tensorScaleBL1, gmBlockScaleB);
        }
        return ScalePair<decltype(tensorScaleAL1), TensorScaleBL1>{tensorScaleAL1, tensorScaleBL1};
    }

    template <typename TensorScaleA, typename TensorScaleB, typename TensorScaleBL1>
    __aicore__ inline auto CopyFullLoadScalesToL1(TensorScaleA const& gmScaleA, TensorScaleB const& gmScaleB,
                                                  TensorScaleBL1& tensorScaleBL1, const TileL1L0Param& tileL1L0Param,
                                                  uint64_t scaleL1BufId, uint64_t kL1Offset, uint64_t scaleGmOffset,
                                                  bool needCopyScale)
    {
        const uint64_t scaleAL1Offset = l1BufferScaleAOffset_[0];
        const uint64_t scaleKLen = MxScaleKLen<AType>(k_);
        auto layoutScaleAL1 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleLayoutC0Trait>(tileL1L0Param.curM,
                                                                                                     scaleKLen);
        auto tensorScaleAL1 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l1, ScaleType>(scaleAL1Offset), layoutScaleAL1);
        auto CopyScaleGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{},
                                                 Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
        if (needCopyScale) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(SCALE_BUFFER_FLAG_0 + scaleL1BufId);
            const uint64_t curScaleKL1 = Min(scaleKL1_, k_ - kL1Offset);
            const uint64_t curScaleKLen = MxScaleKLen<AType>(curScaleKL1);
            auto gmBlockScaleB = gmScaleB.slice(asc::te::make_coord(scaleGmOffset, 0),
                                                asc::te::make_shape(curScaleKLen, tileL1L0Param.curN));
            asc::te::copy(CopyScaleGM2L1, tensorScaleBL1, gmBlockScaleB);
        }
        if (abL1LoopCnt_ == 0) {
            asc::te::copy(CopyScaleGM2L1, tensorScaleAL1, gmScaleA);
        }
        return ScalePair<decltype(tensorScaleAL1), TensorScaleBL1>{tensorScaleAL1, tensorScaleBL1};
    }

    template <typename TensorA_>
    __aicore__ inline auto CopyAToL1(TensorA_ const& gmA, const TileL1L0Param& tileL1L0Param, uint64_t l1BufId,
                                     uint64_t kL1Offset)
    {
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{}, Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
        if constexpr (DispatchPolicy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE) {
            const uint64_t aL1Offset = l1BufferAOffset_[l1BufId];
            auto layoutAL1 = MakeLayoutAL1{}(tileL1L0Param.curM, tileL1L0Param.curPadKL1);
            auto gmBlockA = gmA.slice(asc::te::make_coord(0, kL1Offset),
                                      asc::te::make_shape(tileL1L0Param.curM, tileL1L0Param.curGmKL1));
            auto tensorAL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(aL1Offset),
                                                  layoutAL1);
            Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
            asc::te::copy(copyGM2L1, tensorAL1, gmBlockA);
            return tensorAL1;
        } else {
            const uint64_t aL1Offset = l1BufferAOffset_[0];
            auto layoutAL1 = MakeLayoutAL1{}(tileL1L0Param.curM, Align64(k_));
            auto tensorTotalAL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(aL1Offset),
                                                       layoutAL1);
            auto tensorAL1 = tensorTotalAL1.slice(asc::te::make_coord(0, kL1Offset),
                                                  asc::te::make_shape(tileL1L0Param.curM, tileL1L0Param.curPadKL1));
            if (abL1LoopCnt_ < kL1Iter_) {
                auto gmBlockA = gmA.slice(asc::te::make_coord(0, kL1Offset),
                                          asc::te::make_shape(tileL1L0Param.curM, tileL1L0Param.curGmKL1));
                Blaze::Gemm::Tile::PadMxKAL1::PadZero(tensorAL1, gmBlockA);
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
            asc::te::copy(copyGM2L1, tensorBiasL1, gmBias);
        }
        return tensorBiasL1;
    }

    template <typename TensorB>
    __aicore__ inline auto CopyBToL1(TensorB const& gmB, const TileL1L0Param& tileL1L0Param, uint64_t l1BufId,
                                     uint64_t kL1Offset)
    {
        const uint64_t bL1Offset = l1BufferBOffset_[l1BufId];
        auto layoutBL1 = MakeLayoutBL1{}(tileL1L0Param.curPadKL1, tileL1L0Param.curN);
        auto tensorBL1 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, BType>(bL1Offset),
                                              layoutBL1);
        auto gmBlockB = gmB.slice(asc::te::make_coord(kL1Offset, 0),
                                  asc::te::make_shape(tileL1L0Param.curGmKL1, tileL1L0Param.curN));
        Blaze::Gemm::Tile::PadMxKBL1::PadZero(tensorBL1, gmBlockB);
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{}, Blaze::Gemm::Tile::CopyGM2L1TraitPreAllocation{});
        asc::te::copy(copyGM2L1, tensorBL1, gmBlockB);
        return tensorBL1;
    }

    template <typename TensorScaleAL1_, typename TensorScaleBL1_, typename TensorAL1_, typename TensorBL1_,
              typename TensorBiasL1_, typename TensorC_>
    __aicore__ inline void Iterate(const TileL1L0Param& tileL1L0Param, uint64_t iter0, uint64_t scaleKL1Len,
                                   uint64_t scaleKOffset, uint64_t scaleAKOffset, uint64_t biasBtOffset,
                                   bool isFirstSplitK, bool isLastSplitK, TensorScaleAL1_& tensorScaleAL1,
                                   TensorScaleBL1_& tensorScaleBL1, TensorAL1_& tensorAL1, TensorBL1_& tensorBL1,
                                   TensorBiasL1_& tensorBiasL1, TensorC_ const& gmC)
    {
        // Slice scaleKL1 to current kL1 window.
        auto tensorBlockScaleBL1 = tensorScaleBL1.slice(asc::te::make_coord(scaleKOffset, 0),
                                                        asc::te::make_shape(scaleKL1Len, tileL1L0Param.curN));
        auto tensorBlockScaleAL1 = tensorScaleAL1.slice(asc::te::make_coord(0, scaleAKOffset),
                                                        asc::te::make_shape(tileL1L0Param.curM, scaleKL1Len));
        auto tensorListL1 = AscendC::Std::make_tuple(tensorBlockScaleAL1, tensorBlockScaleBL1, tensorAL1, tensorBL1,
                                                     tensorBiasL1);
        const uint64_t baseK = baseK_;
        const bool hasBias = isBias_;
        const uint64_t kL0Iter = Blaze::Gemm::CeilDiv(tileL1L0Param.curGmKL1, baseK);
        const uint64_t scaleK0OffsetStride = MxScaleKLen<AType>(baseK);
        const bool isLastL1Iter = (iter0 + 1 == kL1Iter_);
        const uint64_t tileM = tileL1L0Param.curM;
        const uint64_t tileN = tileL1L0Param.curN;
        const uint64_t stepM = explicitL0Plan_ ? mL0_ : tileM;
        const uint64_t legacyStepN = (needSplitN_ && isLastL1Iter) ? GetAlignedSplitSize(tileN) : tileN;
        const uint64_t stepN = explicitL0Plan_ ? nL0_ : legacyStepN;
        const bool canReuse = explicitL0Plan_ && kL1_ <= DOUBLE_BUFFER_COUNT * baseK;
        const bool needBiasInL1 = hasBias && iter0 == 0 && isFirstSplitK;
        constexpr uint64_t halfL0cSize = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9202)
        // 9202 large-K windows run the M/N loops inside each K round instead of the default
        // K-inside-M/N order below.
        const bool splitM = mL0_ < tileM;
        const bool splitN = nL0_ < tileN;
        if (explicitL0Plan_ && (splitM != splitN) && // single-dim split; the Host never emits a double split
            (kL1Iter_ > DOUBLE_BUFFER_COUNT || kL0Iter > DOUBLE_BUFFER_COUNT)) {
            IterateKLoopOuter(splitM, tileL1L0Param, iter0, scaleK0OffsetStride, biasBtOffset, isFirstSplitK,
                              isLastSplitK, tensorListL1, gmC);
            return;
        }
#endif
        uint64_t sliceId = 0;
        for (uint64_t m = 0; m < tileM; m += stepM) {
            const uint64_t curM = Min(stepM, tileM - m);
            for (uint64_t n = 0; n < tileN; n += stepN, ++sliceId) {
                const uint64_t curN = Min(stepN, tileN - n);
                // Explicit slices keep their compact C layout across K. Tail-only splits use the full tile stride.
                const auto
                    layout = asc::te::frame_layout_format<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE_L0C>>{}(
                        explicitL0Plan_ ? curM : tileM, explicitL0Plan_ ? curN : tileN);
                const uint64_t cSlot = enableL0cPingPong_ ? (l0cPingPong_ & 1) : (explicitL0Plan_ ? sliceId : 0);
                auto c = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, float>(cSlot * halfL0cSize),
                                              layout);
                auto cBlock = c.slice(asc::te::make_coord(0UL, explicitL0Plan_ ? 0UL : n),
                                      asc::te::make_shape(curM, curN));
                auto layoutBt = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1UL, Align16(curN));
                auto tensorBt = asc::te::make_tensor(
                    asc::te::make_mem_ptr<asc::te::location::bias, float>(biasBtOffset + n * sizeof(float)), layoutBt);
                // A subsequent slice reuses the same L0 slots even when the K tail has only one subtile.
                if (explicitL0Plan_) {
                    l0PingPong_ = 0;
                }
                for (uint16_t k = 0; k < kL0Iter; ++k) {
                    ProcessL0Iteration(iter0, k, kL0Iter, scaleK0OffsetStride, isFirstSplitK, isLastSplitK,
                                       needBiasInL1, m, n, curM, curN, tileL1L0Param.curPadKL1, !(canReuse && n > 0),
                                       !(canReuse && m > 0), tensorListL1, cBlock, tensorBt, gmC);
                    l0PingPong_++;
                }
            }
        }
    }

    // The K loop is the outer loop and the M/N loops run inside each K round (splitMode: true
    // splits M with B shared, false splits N with A shared). The shared operand is loaded once per
    // round into its own L0 half (ping-ponging per round); the split operand alternates L0 halves
    // per M/N iteration so the next iteration's copy overlaps the previous iteration's mmad. Each
    // M/N iteration accumulates into its own L0C half across all rounds and windows. The shared
    // half needs no flag: it is rewritten two rounds later, after the split-half wait has covered
    // both readers.
    template <typename TensorListL1_, typename TensorC_>
    __aicore__ inline void IterateKLoopOuter(bool splitMode, const TileL1L0Param& tileL1L0Param, uint64_t iter0,
                                             uint64_t scaleK0OffsetStride, uint64_t biasBtOffset, bool isFirstSplitK,
                                             bool isLastSplitK, TensorListL1_& tensorListL1, TensorC_ const& gmC)
    {
        const uint64_t tileM = tileL1L0Param.curM;
        const uint64_t tileN = tileL1L0Param.curN;
        const uint64_t stepM = mL0_;
        const uint64_t stepN = nL0_;
        const uint64_t kL0Iter = CeilDiv(tileL1L0Param.curGmKL1, baseK_);
        constexpr uint64_t halfL0cSize = AscendC::TOTAL_L0C_SIZE / DOUBLE_BUFFER_COUNT;
        const bool needBiasInL1 = isBias_ && iter0 == 0 && isFirstSplitK;
        for (uint16_t k = 0; k < kL0Iter; ++k) {
            uint64_t sliceId = 0;
            for (uint64_t m = 0; m < tileM; m += stepM) {
                const uint64_t curM = Min(stepM, tileM - m);
                for (uint64_t n = 0; n < tileN; n += stepN, ++sliceId) {
                    const uint64_t curN = Min(stepN, tileN - n);
                    const auto layout = asc::te::frame_layout_format<asc::te::nz_layout_ptn,
                                                                     AscendC::Std::Int<C0_SIZE_L0C>>{}(curM, curN);
                    auto c = asc::te::make_tensor(
                        asc::te::make_mem_ptr<asc::te::location::l0c, float>(sliceId * halfL0cSize), layout);
                    auto layoutBt = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1UL, Align16(curN));
                    auto tensorBt = asc::te::make_tensor(
                        asc::te::make_mem_ptr<asc::te::location::bias, float>(biasBtOffset + n * sizeof(float)),
                        layoutBt);
                    // The shared operand is copied by the first slice only; the second slice reuses its L0 half.
                    const bool copyShared = sliceId == 0;
                    // The K-outer path advances l0PingPong_ once per K round instead of once per slice.
                    ProcessL0Iteration(iter0, k, kL0Iter, scaleK0OffsetStride, isFirstSplitK, isLastSplitK,
                                       needBiasInL1, m, n, curM, curN, tileL1L0Param.curPadKL1, splitMode || copyShared,
                                       !splitMode || copyShared, tensorListL1, c, tensorBt, gmC,
                                       sliceId & L0_PING_PONG_MASK, splitMode ? SharedOperand::B : SharedOperand::A);
                }
            }
            l0PingPong_++;
        }
    }

    template <typename TensorListL1, typename TensorL0C, typename TensorBT, typename TensorC>
    __aicore__ inline void ProcessL0Iteration(uint64_t iter0, uint16_t iter1, uint64_t kL0Iter,
                                              uint64_t scaleK0OffsetStride, bool isFirstSplitK, bool isLastSplitK,
                                              bool needBiasInL1, uint64_t mOffset, uint64_t nOffset, uint64_t curMmadM,
                                              uint64_t curMmadN, uint64_t curPadKL1, bool copyA, bool copyB,
                                              TensorListL1& tensorListL1, TensorL0C& tensorL0C, TensorBT& tensorBt,
                                              TensorC const& gmC, uint64_t splitPingPongId = 0UL,
                                              SharedOperand shared = SharedOperand::NONE)
    {
        auto tensorBlockScaleAL1 = AscendC::Std::get<TENSOR_LIST_SCALE_A>(tensorListL1);
        auto tensorBlockScaleBL1 = AscendC::Std::get<TENSOR_LIST_SCALE_B>(tensorListL1);
        auto tensorAL1 = AscendC::Std::get<TENSOR_LIST_A>(tensorListL1);
        auto tensorBL1 = AscendC::Std::get<TENSOR_LIST_B>(tensorListL1);
        auto tensorBiasL1 = AscendC::Std::get<TENSOR_LIST_BIAS>(tensorListL1);
        const uint64_t kL0Offset = iter1 * baseK_;
        const uint64_t curKL0 = Min(baseK_, curPadKL1 - kL0Offset);
        const uint64_t scaleKL0Len = MxScaleKLen<AType>(curKL0);
        const uint64_t scaleK0Offset = iter1 * scaleK0OffsetStride;
        const bool needBias = needBiasInL1 && iter1 == 0;
        // The default path ping-pongs both operands per call; K-outer passes the split slice id explicitly.
        const uint64_t l0PingPongId = shared == SharedOperand::NONE ? (l0PingPong_ & L0_PING_PONG_MASK) :
                                                                      (splitPingPongId & L0_PING_PONG_MASK);
        const uint64_t sharedPingPongId = l0PingPong_ & L0_PING_PONG_MASK;
        constexpr uint64_t halfL0Size = AscendC::TOTAL_L0A_SIZE / DOUBLE_BUFFER_COUNT;
        // A shared operand stays in the half sharedPingPongId; the other operand takes the half of this call.
        const uint64_t aPingPongId = shared == SharedOperand::A ? sharedPingPongId : l0PingPongId;
        const uint64_t bPingPongId = shared == SharedOperand::B ? sharedPingPongId : l0PingPongId;
        const uint64_t l0Offset = halfL0Size * aPingPongId;
        const uint16_t mte1WaitMFlag = static_cast<uint16_t>(l0PingPongId + M_MTE1_FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);
        auto tensorAL0 = CopyAToL0(tensorAL1, tensorBlockScaleAL1, mOffset, curMmadM, kL0Offset, scaleK0Offset, curKL0,
                                   scaleKL0Len, l0Offset, copyA);

        if (needBias) {
            auto CopyL12BT = asc::te::make_copy(asc::te::copy_l1_to_biastable{});
            auto tensorBlockBiasL1 = tensorBiasL1.slice(asc::te::make_coord(0, nOffset),
                                                        asc::te::make_shape(1UL, curMmadN));
            asc::te::copy(CopyL12BT, tensorBt, tensorBlockBiasL1);
        }
        auto tensorBL0 = CopyBToL0(tensorBL1, tensorBlockScaleBL1, nOffset, curMmadN, kL0Offset, scaleK0Offset, curKL0,
                                   scaleKL0Len, (AscendC::TOTAL_L0B_SIZE / DOUBLE_BUFFER_COUNT) * bPingPongId, copyB);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0PingPongId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0PingPongId);
        const bool isFinalAccumulation = (iter0 + 1 == kL1Iter_) && (iter1 + 1 == kL0Iter) && isLastSplitK;
        const bool initCMatrix = iter0 == 0 && iter1 == 0 && isFirstSplitK && !needBias;
        Mmad(isFinalAccumulation, initCMatrix, needBias, curKL0, curMmadM, curMmadN, tensorL0C, tensorAL0, tensorBL0,
             tensorBt);
        if (isFinalAccumulation) {
            auto gmCBlock = gmC.slice(asc::te::make_coord(mOffset, nOffset), asc::te::make_shape(curMmadM, curMmadN));
            CopyL0CToOut(gmCBlock, tensorL0C, asc::te::unit_flag_mode::enable_update);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(mte1WaitMFlag);
    }

    template <typename TensorAL1, typename TensorScaleAL1>
    __aicore__ inline auto CopyAToL0(TensorAL1& tensorAL1, TensorScaleAL1& tensorScaleAL1, uint64_t mOffset,
                                     uint64_t curMmadM, uint64_t kL0Offset, uint64_t scaleK0Offset, uint64_t curKL0,
                                     uint64_t scaleKL0Len, uint64_t l0Offset, bool copyA)
    {
        // Data and scale share the same copy/reuse decision.
        auto layoutAL0 = asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<C0_SIZE>>(curMmadM,
                                                                                                        curKL0);
        auto tensorAL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset),
                                              layoutAL0);
        auto tensorBlockAL1 = tensorAL1.slice(asc::te::make_coord(mOffset, kL0Offset),
                                              asc::te::make_shape(curMmadM, curKL0));
        auto CopyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
        if (copyA) {
            asc::te::copy(CopyL12L0A, tensorAL0, tensorBlockAL1);
        }
        auto layoutScaleAL0 = asc::te::make_frame_layout<asc::te::zz_layout_ptn, ScaleLayoutC0Trait>(curMmadM,
                                                                                                     scaleKL0Len);
        auto tensorScaleAL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scalea, ScaleType>(l0Offset / GetScaleDivisor<AType>()),
            layoutScaleAL0);
        auto CopyL12L0ScaleA = asc::te::make_copy(asc::te::copy_l1_to_l0scalea{});
        if (copyA) {
            asc::te::copy(CopyL12L0ScaleA, tensorScaleAL0,
                          tensorScaleAL1.slice(asc::te::make_coord(mOffset, scaleK0Offset),
                                               asc::te::make_shape(curMmadM, scaleKL0Len)));
        }
        return tensorAL0;
    }

    template <typename TensorBL1, typename TensorScaleBL1>
    __aicore__ inline auto CopyBToL0(TensorBL1& tensorBL1, TensorScaleBL1& tensorScaleBL1, uint64_t nOffset,
                                     uint64_t curMmadN, uint64_t kL0Offset, uint64_t scaleK0Offset, uint64_t curKL0,
                                     uint64_t scaleKL0Len, uint64_t l0Offset, bool copyB = true)
    {
        auto layoutBL0 = asc::te::make_frame_layout<asc::te::zn_layout_ptn, AscendC::Std::Int<C0_SIZE>>(curKL0,
                                                                                                        curMmadN);
        auto tensorBL0 = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0b, BType>(l0Offset),
                                              layoutBL0);
        auto tensorBlockBL1 = tensorBL1.slice(asc::te::make_coord(kL0Offset, nOffset),
                                              asc::te::make_shape(curKL0, curMmadN));
        auto CopyL12L0B = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        if (copyB) {
            asc::te::copy(CopyL12L0B, tensorBL0, tensorBlockBL1);
        }
        auto layoutScaleBL0 = asc::te::make_frame_layout<asc::te::nn_layout_ptn, ScaleLayoutC0Trait>(scaleKL0Len,
                                                                                                     curMmadN);
        auto tensorScaleBL0 = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::l0scaleb, ScaleType>(l0Offset / GetScaleDivisor<AType>()),
            layoutScaleBL0);
        auto CopyL12L0ScaleB = asc::te::make_copy(asc::te::copy_l1_to_l0scaleb{});
        if (copyB) {
            asc::te::copy(CopyL12L0ScaleB, tensorScaleBL0,
                          tensorScaleBL1.slice(asc::te::make_coord(scaleK0Offset, nOffset),
                                               asc::te::make_shape(scaleKL0Len, curMmadN)));
        }
        return tensorBL0;
    }

    template <typename TensorL0C_, typename TensorAL0_, typename TensorBL0_, typename TensorBT_>
    __aicore__ inline void Mmad(bool isFinalAccumulation, bool initCMatrix, bool needBias, uint64_t curKL0,
                                uint64_t curMmadM, uint64_t curMmadN, TensorL0C_& tensorL0C,
                                TensorAL0_ const& tensorAL0, TensorBL0_ const& tensorBL0, TensorBT_ const& tensorBt)
    {
        asc::te::mmad_params params;
        params.m = static_cast<uint16_t>(curMmadM);
        params.k = static_cast<uint16_t>(Align64(curKL0));
        params.n = static_cast<uint16_t>(curMmadN);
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

    template <typename TensorC_, typename TensorL0CType_>
    __aicore__ inline void CopyL0CToOut(TensorC_ const& gmC, TensorL0CType_& tensorL0C,
                                        asc::te::unit_flag_mode unitFlag)
    {
        if constexpr (AscendC::Std::is_same_v<asc::te::get_mem_location<TensorC_>, asc::te::location::ub>) {
            auto CopyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{});
            asc::te::copy(CopyL0C2UB.with(asc::te::l0c_to_ub_params(unitFlag)), gmC, tensorL0C);
        } else {
            auto CopyL0C2GM = asc::te::make_copy(asc::te::copy_l0c_to_gm{});
            asc::te::copy(CopyL0C2GM.with(asc::te::l0c_to_gm_params(unitFlag)), gmC, tensorL0C);
        }
    }

    uint64_t mL0_{0};
    uint64_t nL0_{0};
    bool explicitL0Plan_{false};
    uint64_t k_{0};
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

    uint64_t l1BufferAOffset_[QUADRUPLE_BUFFER_COUNT] = {0UL};   // default 4 buffer
    uint64_t l1BufferBOffset_[QUADRUPLE_BUFFER_COUNT] = {0UL};   // default 4 buffer
    uint64_t l1BufferScaleAOffset_[DOUBLE_BUFFER_COUNT] = {0UL}; // default 2 buffer
    uint64_t l1BufferScaleBOffset_[DOUBLE_BUFFER_COUNT] = {0UL}; // default 2 buffer
    uint64_t l1BufferBiasOffset_[DOUBLE_BUFFER_COUNT] = {0UL};   // default 2 buffer
    bool needSplitN_{true};
    bool enableL0cPingPong_{false};
    bool isBias_{false};
};
} // namespace Block
} // namespace Gemm
} // namespace Blaze
