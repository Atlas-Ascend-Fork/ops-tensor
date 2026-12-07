/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it under the terms of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_epilogue_matmul_elemwise.h
 * \brief AIC+AIV basic epilogue for FusedMatMul elementwise add/mul: out = acc + x3 or out = acc * x3.
 *
 * The accumulator (AccType, produced by the AIC fixpipe into UB) is combined elementwise with
 * x3 (ElementType, read from GM) and stored to GM as ElementType. The add/mul kind is taken from
 * DispatchPolicy::FUSED_OP_TYPE (OP_TYPE_ADD / OP_TYPE_MUL).
 * Fusion domain (mirrors the legacy Cmct::Gemm::Block::BlockEpilogueElementwise + FusionAdd/FusionMul
 * pair and the BlockEpilogueMatmulStreamK FusionSameDomain contract):
 *  - AccType != ElementType && !FusionSameDomain (inner_precise = high precision): x3 is upcast to
 *    AccType, the fusion runs in the FP32 domain and the result is cast back with round-to-nearest-even.
 *  - AccType == ElementType (inner_precise = high performance, OTF): the fusion runs in the element
 *    domain (the accumulator is already B16).
 * The fp32-acc + non-fp32-out case runs through the flat fp32-domain three-pass fusion; the
 * one-row staging budget is a tiling contract and a violation fails closed with no output.
 *
 * This class serves the basic (non-streamK) kernels only and is fully self-contained; the streamK
 * path uses BlockEpilogueMatmulStreamK directly (its operator() dispatches on FUSED_OP_TYPE).
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

template <class DispatchPolicy_, class ElementType_, class AccType_,
          bool FusionSameDomain_ = AscendC::IsSameType<AccType_, ElementType_>::value>
class BlockEpilogueMatmulElemwise {
public:
    using DispatchPolicy = DispatchPolicy_;
    using ElementType = ElementType_;
    using AccType = AccType_;
    static constexpr bool FUSION_SAME_DOMAIN = FusionSameDomain_;
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    static_assert(AscendC::IsSameType<ElementType, half>::value ||
                      AscendC::IsSameType<ElementType, bfloat16_t>::value ||
                      AscendC::IsSameType<ElementType, float>::value,
                  "BlockEpilogueMatmulElemwise only supports half/bfloat16_t/float element type");
    static_assert(AscendC::IsSameType<AccType, ElementType>::value || AscendC::IsSameType<AccType, float>::value,
                  "Mixed domain fusion requires a float accumulator");
    static_assert(DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_ADD ||
                      DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_MUL,
                  "BlockEpilogueMatmulElemwise requires FUSED_OP_TYPE to be OP_TYPE_ADD or OP_TYPE_MUL");

    struct Params {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR x3GmAddr{nullptr};
        bool x3BatchBroadcast{false};
        int64_t x3M{0};
        ProblemShape problemShape{};
    };

    using AccumulatorTensorParams = Blaze::Epilogue::Block::AccumulatorTensorParams;

    __aicore__ inline BlockEpilogueMatmulElemwise();
    __aicore__ inline ~BlockEpilogueMatmulElemwise();
    __aicore__ inline void Init(const Params& params);
    __aicore__ inline auto GetAccumulatorTensor(const AccumulatorTensorParams& params) const;
    __aicore__ inline void operator()(const BlockShape& blockShape, int64_t dstOffset, bool splitM, int64_t baseM,
                                      int64_t baseN, uint64_t ubDB = 1);

private:
    static constexpr int64_t SPLIT_M_ALIGN = 2;
    static constexpr uint32_t DATA_BLOCK = 32;
    static constexpr uint32_t ACC_ALIGN = DATA_BLOCK / sizeof(AccType);
    static constexpr uint32_t ELEMENT_ALIGN = DATA_BLOCK / sizeof(ElementType);
    // UB row-pitch granularity for the acc staging: unified to the element granularity for the
    // fp32-acc + non-fp32-out add/mul flow, 0 otherwise (pitch by AccType's natural
    // alignment). The mmad fixpipe write side derives the same value from its own types,
    // keeping accPitch == elemPitch for every tileN.
    static constexpr uint32_t UB_PITCH_GRAN = (AscendC::IsSameType<AccType, float>::value &&
                                               !AscendC::IsSameType<ElementType, float>::value &&
                                               (DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_ADD ||
                                                DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_MUL)) ?
                                                  static_cast<uint32_t>(asc::te::c0_element<ElementType>) :
                                                  0U;
    static constexpr uint64_t AIC_SYNC_AIV_MODE_4 = 4;
    static constexpr uint16_t AIV_SYNC_AIC_FLAG = 4;
    static constexpr uint16_t AIC_SYNC_AIV_FLAG = 6;
    // UB event ids used by the staging pipeline (per-HardEvent-pair scoped).
    static constexpr uint16_t X3_EVENT = 0;
    static constexpr uint16_t OUTPUT_EVENT = 1;
    static constexpr uint16_t BUFFER_REUSE_EVENT = 2;

    __aicore__ inline uint32_t AccPitch(uint32_t tileN) const;
    __aicore__ inline void ProcessTile(__ubuf__ AccType* ubBase, int64_t localRows, int64_t accumulatorRows,
                                       int64_t tileN, int64_t tileGmOffset);
    __aicore__ inline void CopyX3Stage(uint64_t accumulatorBytes, int64_t rowsThisStage, int64_t tileN,
                                       uint32_t elemPitch, int64_t gmElemOffset);
    __aicore__ inline void CopyOutStage(uint64_t accumulatorBytes, int64_t rowsThisStage, int64_t tileN,
                                        uint32_t elemPitch, int64_t gmElemOffset);

    GM_ADDR cGmAddr_{nullptr};
    GM_ADDR x3GmAddr_{nullptr};
    int64_t n_{0};
    int64_t x3M_{0};
    bool x3BatchBroadcast_{false};
};

#define BLAZE_ELEMWISE_CLASS_TEMPLATE \
    template <class DispatchPolicy_, class ElementType_, class AccType_, bool FusionSameDomain_>
#define BLAZE_ELEMWISE_CLASS BlockEpilogueMatmulElemwise<DispatchPolicy_, ElementType_, AccType_, FusionSameDomain_>

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline BLAZE_ELEMWISE_CLASS::BlockEpilogueMatmulElemwise()
{
    if ASCEND_IS_AIV {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(BUFFER_REUSE_EVENT);
    }
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline BLAZE_ELEMWISE_CLASS::~BlockEpilogueMatmulElemwise()
{
    if ASCEND_IS_AIV {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(BUFFER_REUSE_EVENT);
    }
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline void BLAZE_ELEMWISE_CLASS::Init(const Params& params)
{
    if ASCEND_IS_AIV {
        x3GmAddr_ = params.x3GmAddr;
        x3BatchBroadcast_ = params.x3BatchBroadcast && params.x3M > 0;
        x3M_ = params.x3M;
        cGmAddr_ = params.cGmAddr;
        n_ = asc::te::get<Blaze::Gemm::MNK_N>(params.problemShape);
    }
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline auto BLAZE_ELEMWISE_CLASS::GetAccumulatorTensor(const AccumulatorTensorParams& params) const
{
    return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, AccType>(0),
                                asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(params.rows, params.cols));
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline void BLAZE_ELEMWISE_CLASS::operator()(const BlockShape& blockShape, int64_t dstOffset, bool splitM,
                                                        int64_t baseM, int64_t baseN, uint64_t ubDB)
{
    (void)ubDB;
    const int64_t totalM = asc::te::get<Blaze::Gemm::MNK_M>(blockShape);
    const int64_t nL1 = asc::te::get<Blaze::Gemm::MNK_N>(blockShape);
    const int64_t curBaseN = baseN != 0 ? Blaze::Gemm::Min(nL1, baseN) : nL1;
    const int64_t nL1Iter = Blaze::Gemm::CeilDiv(nL1, curBaseN);
    const int64_t mL1Iter = baseM > 0 ? Blaze::Gemm::CeilDiv(totalM, baseM) : 1;
    auto ubInternal = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, AccType>(0),
                                           asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(1, 1));
    __ubuf__ AccType* ubBase = reinterpret_cast<__ubuf__ AccType*>(ubInternal.data().get());

    if (mL1Iter > 1) {
        for (int64_t mIdx = 0; mIdx < mL1Iter; ++mIdx) {
            const int64_t tileM = mIdx + 1 == mL1Iter ? totalM - baseM * mIdx : baseM;
            const int64_t halfM = Blaze::Gemm::CeilDiv(tileM, static_cast<int64_t>(AscendC::GetTaskRation()));
            int64_t localRows = tileM;
            int64_t localRowOffset = 0;
            if (splitM) {
                const int64_t subBlockIdx = static_cast<int64_t>(AscendC::GetSubBlockIdx());
                localRows = (static_cast<uint64_t>(tileM) & 1UL) > 0UL ? halfM - subBlockIdx : halfM;
                localRowOffset = subBlockIdx * halfM;
            }
            const int64_t accumulatorRows = splitM ? halfM : Blaze::Gemm::CeilAlign(tileM, SPLIT_M_ALIGN);
            if (localRows <= 0) {
                Gemm::Sync::WaitForCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG);
                Gemm::Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);
                continue;
            }
            Gemm::Sync::WaitForCube<AIC_SYNC_AIV_MODE_4, PIPE_V>(AIC_SYNC_AIV_FLAG);
            for (int64_t nIdx = 0; nIdx < nL1Iter; ++nIdx) {
                const int64_t tileN = nIdx + 1 == nL1Iter ? nL1 - curBaseN * nIdx : curBaseN;
                ProcessTile(ubBase, localRows, accumulatorRows, tileN,
                            dstOffset + mIdx * baseM * n_ + nIdx * curBaseN + localRowOffset * n_);
            }
            Gemm::Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);
        }
        return;
    }

    int64_t curM = totalM;
    if (baseM != 0) {
        curM = Blaze::Gemm::Min(curM, baseM);
    }
    const int64_t halfM = Blaze::Gemm::CeilDiv(curM, static_cast<int64_t>(AscendC::GetTaskRation()));
    int64_t localRows = curM;
    int64_t localRowOffset = 0;
    if (splitM) {
        const int64_t subBlockIdx = static_cast<int64_t>(AscendC::GetSubBlockIdx());
        localRows = (static_cast<uint64_t>(curM) & 1UL) > 0UL ? halfM - subBlockIdx : halfM;
        localRowOffset = subBlockIdx * halfM;
    }
    const int64_t accumulatorRows = splitM ? halfM : Blaze::Gemm::CeilAlign(curM, SPLIT_M_ALIGN);
    for (int64_t nIdx = 0; nIdx < nL1Iter; ++nIdx) {
        const int64_t tileN = nIdx + 1 == nL1Iter ? nL1 - curBaseN * nIdx : curBaseN;
        if (localRows <= 0) {
            Gemm::Sync::WaitForCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG);
            Gemm::Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);
            continue;
        }
        Gemm::Sync::WaitForCube<AIC_SYNC_AIV_MODE_4, PIPE_V>(AIC_SYNC_AIV_FLAG);
        ProcessTile(ubBase, localRows, accumulatorRows, tileN, dstOffset + nIdx * curBaseN + localRowOffset * n_);
        Gemm::Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);
    }
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline uint32_t BLAZE_ELEMWISE_CLASS::AccPitch(uint32_t tileN) const
{
    // 0 = acc pitch by AccType's natural alignment (ACC_ALIGN); the unified granularity
    // matches the mmad fixpipe write side and unifies accPitch with elemPitch.
    const uint32_t pitchGran = UB_PITCH_GRAN == 0 ? ACC_ALIGN : UB_PITCH_GRAN;
    return static_cast<uint32_t>(
        Blaze::Gemm::CeilAlign(static_cast<uint64_t>(tileN), static_cast<uint64_t>(pitchGran)));
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline void BLAZE_ELEMWISE_CLASS::ProcessTile(__ubuf__ AccType* ubBase, int64_t localRows,
                                                         int64_t accumulatorRows, int64_t tileN, int64_t tileGmOffset)
{
    if (localRows <= 0 || tileN <= 0) {
        return;
    }
    const uint32_t accPitch = AccPitch(static_cast<uint32_t>(tileN));
    const uint32_t elemPitch = static_cast<uint32_t>(
        Blaze::Gemm::CeilAlign(static_cast<uint64_t>(tileN), static_cast<uint64_t>(ELEMENT_ALIGN)));
    const uint64_t accumulatorBytes = Blaze::Gemm::CeilAlign(
        static_cast<uint64_t>(accumulatorRows) * accPitch * sizeof(AccType), static_cast<uint64_t>(DATA_BLOCK));
    if (accumulatorBytes >= AscendC::TOTAL_UB_SIZE) {
        return;
    }
    const uint64_t x3OutputBufferBytes = AscendC::TOTAL_UB_SIZE - accumulatorBytes;
    // Staging row bytes: the mixed-dtype fusion (fp32 acc + non-fp32 out) keeps an extra FP32
    // x3 unpack block next to the OutType x3/out block per staging row; other flows stage the
    // x3/out block only. A budget that cannot fit one row fails closed at the stageRows check.
    const uint64_t stageRowBytes = AscendC::IsSameType<AccType, float>::value &&
                                           !AscendC::IsSameType<ElementType, float>::value ?
                                       static_cast<uint64_t>(elemPitch) * (sizeof(ElementType) + sizeof(float)) :
                                       static_cast<uint64_t>(elemPitch) * sizeof(ElementType);
    const int64_t stageRows = static_cast<int64_t>(
        Blaze::Gemm::Min(static_cast<uint64_t>(localRows), x3OutputBufferBytes / stageRowBytes));
    if (stageRows <= 0) {
        return;
    }
    // Mixed-dtype staging geometry, prepared once before the stage loop (loop invariants):
    // the x3 block occupies [accumulatorBytes, accumulatorBytes + x3StageBytes) and the FP32
    // unpack block follows it. Both stay at fixed positions across stages; only the acc view
    // walks with stageOffset.
    const uint64_t x3StageBytes = static_cast<uint64_t>(stageRows) * elemPitch * sizeof(ElementType);
    const int64_t x3f32Off = static_cast<int64_t>((accumulatorBytes + x3StageBytes) / sizeof(float));

    for (int64_t stageOffset = 0; stageOffset < localRows; stageOffset += stageRows) {
        const int64_t rowsThisStage = Blaze::Gemm::Min(stageRows, localRows - stageOffset);
        const int64_t gmElemOffset = tileGmOffset + stageOffset * n_;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(BUFFER_REUSE_EVENT);
        CopyX3Stage(accumulatorBytes, rowsThisStage, tileN, elemPitch, gmElemOffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(X3_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(X3_EVENT);
        if constexpr (!AscendC::IsSameType<AccType, float>::value || AscendC::IsSameType<ElementType, float>::value) {
            // Branch 1: one flat mul/add overwrites x3 in place (the x3 block doubles as out).
            AscendC::LocalTensor<ElementType> ubAll{AscendC::TPosition::VECIN, 0,
                                                    AscendC::TOTAL_UB_SIZE / sizeof(ElementType)};
            const int64_t accOff = stageOffset * accPitch;
            const int64_t x3Off = static_cast<int64_t>(accumulatorBytes / sizeof(ElementType));
            const int64_t fuseCount = rowsThisStage * elemPitch;
            if constexpr (DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_MUL) {
                AscendC::Mul(ubAll[x3Off], ubAll[x3Off], ubAll[accOff], fuseCount);
            } else {
                AscendC::Add(ubAll[x3Off], ubAll[x3Off], ubAll[accOff], fuseCount);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT);
        } else {
            // Branch 2: flat fp32-domain fusion, three tensor-level flat passes -- Cast-unpack
            // x3 to the FP32 staging block (CAST_NONE, lossless), one flat FP32 mul/add with
            // the acc stage view, Cast-pack with a single CAST_RINT rounding. Padding lanes
            // carry garbage through all passes and are never copied out.
            AscendC::LocalTensor<float> ubF32{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(float)};
            auto x3Stage = ubF32[accumulatorBytes / sizeof(float)].template ReinterpretCast<ElementType>();
            auto x3F32Stage = ubF32[x3f32Off];
            auto accStage = ubF32[stageOffset * static_cast<int64_t>(accPitch)];
            const int64_t fuseCount = rowsThisStage * static_cast<int64_t>(elemPitch);
            AscendC::Cast(x3F32Stage, x3Stage, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(fuseCount));
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_MUL) {
                AscendC::Mul(x3F32Stage, x3F32Stage, accStage, fuseCount);
            } else {
                AscendC::Add(x3F32Stage, x3F32Stage, accStage, fuseCount);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(x3Stage, x3F32Stage, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(fuseCount));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(OUTPUT_EVENT);
        }
        CopyOutStage(accumulatorBytes, rowsThisStage, tileN, elemPitch, gmElemOffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(BUFFER_REUSE_EVENT);
    }
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline void BLAZE_ELEMWISE_CLASS::CopyX3Stage(uint64_t accumulatorBytes, int64_t rowsThisStage,
                                                         int64_t tileN, uint32_t elemPitch, int64_t gmElemOffset)
{
    const auto origin = asc::te::make_coord(0L, 0L);
    const auto validShape = asc::te::make_shape(rowsThisStage, tileN);
    auto x3UbStorage = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, ElementType>(accumulatorBytes),
        asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rowsThisStage, static_cast<int64_t>(elemPitch)));
    auto x3Ub = x3UbStorage.slice(origin, validShape);
    auto copyGmToUb = asc::te::make_copy(asc::te::copy_gm_to_ub{});
    if (!x3BatchBroadcast_) {
        auto x3GmStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ ElementType*>(x3GmAddr_) +
                                                         gmElemOffset),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rowsThisStage, n_));
        auto x3Gm = x3GmStorage.slice(origin, validShape);
        asc::te::copy(copyGmToUb, x3Ub, x3Gm);
        return;
    }
    const int64_t firstRow = gmElemOffset / n_;
    const int64_t colOffset = gmElemOffset % n_;
    int64_t row = 0;
    while (row < rowsThisStage) {
        const int64_t x3Row = (firstRow + row) % x3M_;
        const int64_t segRows = Blaze::Gemm::Min(rowsThisStage - row, x3M_ - x3Row);
        auto segUbStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub, ElementType>(
                accumulatorBytes + static_cast<uint64_t>(row) * elemPitch * sizeof(ElementType)),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(segRows, static_cast<int64_t>(elemPitch)));
        auto segUb = segUbStorage.slice(origin, asc::te::make_shape(segRows, tileN));
        auto segGmStorage = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ ElementType*>(x3GmAddr_) + x3Row * n_ +
                                                         colOffset),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(segRows, n_));
        auto segGm = segGmStorage.slice(origin, asc::te::make_shape(segRows, tileN));
        asc::te::copy(copyGmToUb, segUb, segGm);
        row += segRows;
    }
}

BLAZE_ELEMWISE_CLASS_TEMPLATE
__aicore__ inline void BLAZE_ELEMWISE_CLASS::CopyOutStage(uint64_t accumulatorBytes, int64_t rowsThisStage,
                                                          int64_t tileN, uint32_t elemPitch, int64_t gmElemOffset)
{
    const auto origin = asc::te::make_coord(0L, 0L);
    const auto validShape = asc::te::make_shape(rowsThisStage, tileN);
    auto outUbStorage = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, ElementType>(accumulatorBytes),
        asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rowsThisStage, static_cast<int64_t>(elemPitch)));
    auto outUb = outUbStorage.slice(origin, validShape);
    auto outGmStorage = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ ElementType*>(cGmAddr_) + gmElemOffset),
        asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rowsThisStage, n_));
    auto outGm = outGmStorage.slice(origin, validShape);
    auto copyUbToGm = asc::te::make_copy(asc::te::copy_ub_to_gm{});
    asc::te::copy(copyUbToGm, outGm, outUb);
}

#undef BLAZE_ELEMWISE_CLASS_TEMPLATE
#undef BLAZE_ELEMWISE_CLASS

} // namespace Block
} // namespace Epilogue
} // namespace Blaze
