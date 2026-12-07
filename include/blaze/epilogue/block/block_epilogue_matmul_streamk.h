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
 * \file block_epilogue_matmul_streamk.h
 * \brief
 */

#pragma once
#include "kernel_basic_intf.h"
#include "blaze/epilogue/fusion/default_fusion_op.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Epilogue {
namespace Block {

// FusionSameDomain_: true = fuse in OutType domain (opType=add/mul, acc cast first);
// false = fuse in FP32 domain. Tail default keeps existing three-arg instantiations.
template <class WorkspaceType_, class OutType_, class DispatchPolicy_, bool FusionSameDomain_ = true>
class BlockEpilogueMatmulStreamK {
public:
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = asc::te::coord<int64_t, int64_t, int64_t, int64_t>;

    struct Params {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR workspaceGmAddr{nullptr};
        uint64_t windowLen = 4; // ASW滑窗长度，0视为未下发回退默认4
        // Elementwise fusion input (effective when FUSED_OP_TYPE is OP_TYPE_ADD/OP_TYPE_MUL);
        // tail-appended so the existing aggregate initializations stay unchanged.
        GM_ADDR x3GmAddr{nullptr};
        bool x3BatchBroadcast{false};
        int64_t x3M{0};
    };

    using WorkspaceType = WorkspaceType_;
    using OutType = OutType_;
    using DispatchPolicy = DispatchPolicy_;

    __aicore__ inline BlockEpilogueMatmulStreamK();
    __aicore__ inline ~BlockEpilogueMatmulStreamK();
    __aicore__ inline void Init(Params const& params, BlockShape blockShapeInAiv, BlockShape tileL1ShapeInAiv,
                                BlockCoord coordInAiv, uint64_t usedCoreNum, bool checkIsSkScene,
                                BlockShape tileL0Shape);

    // Compatibility interfaces and data members retained for existing callers.
    __aicore__ inline void Run();
    __aicore__ inline void operator()();
    __aicore__ inline void UpdateAivBasicIndex();
    __aicore__ inline void UpdateAivBasicBlock();
    __aicore__ inline void UpdateAivParams(uint64_t index);

    AscendC::GlobalTensor<OutType> cGlobal_;
    AscendC::GlobalTensor<WorkspaceType> workspaceGlobal_;
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t mL1_ = 0;
    uint64_t nL1_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t kCnt_ = 0;
    uint64_t bCnt_ = 0;
    uint64_t round_ = 1;
    uint64_t usedCoreNum_ = 0;
    uint64_t aivMte2Num_ = 0;

    struct AivParams {
        uint64_t indexParams = 0;
        uint64_t mCntIndex = 0;
        uint64_t nCntIndex = 0;
        uint64_t kCntIndex = 0;
        uint64_t bCntIndex = 0;
        uint64_t curML1InAiv = 0;
        uint64_t curNL1InAiv = 0;
        uint64_t curAlignedNInAiv = 0;
    };
    AivParams aivParams_;
    uint64_t mBurstBase_ = 0;

    struct CopyGm2UbParams {
        uint64_t offsetWorkspaceGM = 0;
        uint64_t kCnt = 0;
        uint64_t mBurstOri = 0;
        uint64_t mBurst = 0;
        uint64_t burstLen = 0;
        uint64_t srcGap = 0;
    };
    CopyGm2UbParams copyGm2UbParams_;

    struct CopyUb2GmParams {
        uint64_t offsetCGm = 0;
        uint64_t mLength = 0;
        uint64_t burstLen = 0;
        uint64_t dstGap = 0;
        uint64_t srcGap = 0;
    };
    CopyUb2GmParams copyUb2GmParams_;

private:
    // ---- Elementwise add/mul fusion support (FUSED_OP_TYPE == OP_TYPE_ADD/OP_TYPE_MUL) ----
    // StreamK path only: the basic-path epilogue (BlockEpilogueMatmulElemwise, block_epilogue_matmul_elemwise.h)
    // is fully self-contained and does not inherit or reuse these members.
    static constexpr uint32_t FUSION_DATA_BLOCK = 32;
    // UB event ids used by the fusion staging. Flag ids are scoped per HardEvent pair, so they do
    // not clash with ZERO_FLAG used by the non-fused Run() path.
    static constexpr uint16_t FUSION_X3_EVENT = 0;
    static constexpr uint16_t FUSION_OUTPUT_EVENT = 1;
    static constexpr uint16_t FUSION_BUFFER_REUSE_EVENT = 2;
    static constexpr bool FUSION_IS_MUL = DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_MUL;

    __aicore__ inline void FuseAndOut();
    __aicore__ inline void CopyX3Stage(uint64_t accBytes, int64_t rows, int64_t nValid, uint64_t elemPitch,
                                       int64_t gmElemOffset);
    __aicore__ inline void CopyOutStage(uint64_t accBytes, int64_t rows, int64_t nValid, uint64_t elemPitch,
                                        int64_t gmElemOffset);

    // Elementwise fusion (ADD/MUL) fields: raw addresses used by the x3 staging copies.
    GM_ADDR cGmAddr_{nullptr};
    GM_ADDR x3GmAddr_{nullptr};
    int64_t x3M_{0};
    bool x3BatchBroadcast_{false};

    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t alignBaseN_ = 0;
    uint64_t windowLen_ = 4;
    static constexpr uint64_t NUM_TWO = 2UL;
    static constexpr uint64_t UB2GM_SRCGAP_UNIT = 32UL;
};

#define BLAZE_STREAMK_CLASS_TEMPLATE \
    template <class WorkspaceType_, class OutType_, class DispatchPolicy_, bool FusionSameDomain_>
#define BLAZE_STREAMK_CLASS BlockEpilogueMatmulStreamK<WorkspaceType_, OutType_, DispatchPolicy_, FusionSameDomain_>

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline BLAZE_STREAMK_CLASS::BlockEpilogueMatmulStreamK()
{
    if ASCEND_IS_AIV {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(FUSION_BUFFER_REUSE_EVENT);
    }
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline BLAZE_STREAMK_CLASS::~BlockEpilogueMatmulStreamK()
{
    if ASCEND_IS_AIV {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(FUSION_BUFFER_REUSE_EVENT);
    }
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::Init(Params const& params, BlockShape blockShapeInAiv,
                                                 BlockShape tileL1ShapeInAiv, BlockCoord coordInAiv,
                                                 uint64_t usedCoreNum, bool checkIsSkScene, BlockShape tileL0Shape)
{
    m_ = asc::te::get<Blaze::Gemm::MNK_M>(blockShapeInAiv);
    n_ = asc::te::get<Blaze::Gemm::MNK_N>(blockShapeInAiv);
    mL1_ = asc::te::get<Blaze::Gemm::MNK_M>(tileL1ShapeInAiv);
    nL1_ = asc::te::get<Blaze::Gemm::MNK_N>(tileL1ShapeInAiv);
    mCnt_ = asc::te::get<Blaze::Gemm::MNK_M>(coordInAiv);
    nCnt_ = asc::te::get<Blaze::Gemm::MNK_N>(coordInAiv);
    kCnt_ = asc::te::get<Blaze::Gemm::MNK_K>(coordInAiv);
    bCnt_ = asc::te::get<Blaze::Gemm::MNK_B>(coordInAiv);
    baseM_ = asc::te::get<Blaze::Gemm::MNK_M>(tileL0Shape);
    baseN_ = asc::te::get<Blaze::Gemm::MNK_N>(tileL0Shape);
    alignBaseN_ = Blaze::Gemm::CeilAlign(baseN_, Blaze::Gemm::BLOCK_BYTE_SIZE);
    windowLen_ = params.windowLen == 0 ? 4 : params.windowLen;
    usedCoreNum_ = usedCoreNum;
    aivMte2Num_ = checkIsSkScene ? AscendC::GetTaskRation() : AscendC::BLOCK_CUBE;
    cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.cGmAddr));
    workspaceGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ WorkspaceType*>(params.workspaceGmAddr));
    AscendC::ICachePreLoad(Blaze::Gemm::ICACHE_PRELOAD_LEN);
    if (!checkIsSkScene) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(Blaze::Gemm::ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(Blaze::Gemm::ZERO_FLAG);
    }
    cGmAddr_ = params.cGmAddr;
    x3GmAddr_ = params.x3GmAddr;
    x3BatchBroadcast_ = params.x3BatchBroadcast && params.x3M > 0;
    x3M_ = params.x3M;
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::Run()
{
    UpdateAivBasicIndex();
    UpdateAivBasicBlock();
    for (uint64_t index = 0; index < aivMte2Num_; ++index) {
        UpdateAivParams(index);
        if (copyGm2UbParams_.mBurst == 0) {
            return;
        }
        if constexpr (DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_ADD ||
                      DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_MUL) {
            FuseAndOut();
            continue;
        }
        AscendC::LocalTensor<float> ubAddTensor{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(float)};
        AscendC::DataCopyExtParams dataCopyExtParams{static_cast<uint16_t>(copyGm2UbParams_.kCnt),
                                                     static_cast<uint32_t>(copyGm2UbParams_.burstLen * sizeof(float)),
                                                     static_cast<uint32_t>(copyGm2UbParams_.srcGap * sizeof(float)), 0,
                                                     0};
        AscendC::DataCopyPad<float>(ubAddTensor, workspaceGlobal_[copyGm2UbParams_.offsetWorkspaceGM],
                                    dataCopyExtParams, {false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Blaze::Gemm::ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Blaze::Gemm::ZERO_FLAG);
        for (uint64_t i = 1; i < copyGm2UbParams_.kCnt; ++i) {
            AscendC::Add(ubAddTensor, ubAddTensor, ubAddTensor[i * copyGm2UbParams_.burstLen],
                         copyGm2UbParams_.burstLen);
        }
        AscendC::DataCopyExtParams ub2gmExtParams{
            static_cast<uint16_t>(copyUb2GmParams_.mLength),
            static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)),
            static_cast<uint32_t>(copyUb2GmParams_.srcGap * sizeof(OutType) / UB2GM_SRCGAP_UNIT),
            static_cast<uint32_t>(copyUb2GmParams_.dstGap * sizeof(OutType)), 0};
        if constexpr (DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_RELU &&
                      (sizeof(OutType) != sizeof(half) || AscendC::IsSameType<OutType, bfloat16_t>::value)) {
            AscendC::Relu(ubAddTensor, ubAddTensor, copyGm2UbParams_.burstLen);
        }
        if constexpr (sizeof(OutType) == sizeof(half)) {
            AscendC::LocalTensor<OutType> ubCastDst{AscendC::TPosition::VECIN, 0,
                                                    AscendC::TOTAL_UB_SIZE / sizeof(OutType)};
            AscendC::Cast(ubCastDst, ubAddTensor, AscendC::RoundMode::CAST_RINT, copyGm2UbParams_.burstLen);
            if constexpr (DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_RELU &&
                          !AscendC::IsSameType<OutType, bfloat16_t>::value) {
                AscendC::Relu(ubCastDst, ubCastDst, copyGm2UbParams_.burstLen);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Blaze::Gemm::ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Blaze::Gemm::ZERO_FLAG);
            AscendC::DataCopyPad<OutType, (DispatchPolicy::FIXP_OPTI == Blaze::Gemm::MatMulL0C2Out::ND_FIXPIPE_1_2) ?
                                              AscendC::PaddingMode::Normal :
                                              AscendC::PaddingMode::Compact>(cGlobal_[copyUb2GmParams_.offsetCGm],
                                                                             ubCastDst, ub2gmExtParams);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(Blaze::Gemm::ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(Blaze::Gemm::ZERO_FLAG);
            AscendC::DataCopyPad<OutType, (DispatchPolicy::FIXP_OPTI == Blaze::Gemm::MatMulL0C2Out::ND_FIXPIPE_1_2) ?
                                              AscendC::PaddingMode::Normal :
                                              AscendC::PaddingMode::Compact>(cGlobal_[copyUb2GmParams_.offsetCGm],
                                                                             ubAddTensor, ub2gmExtParams);
        }
    }
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::UpdateAivBasicIndex()
{
    uint64_t newBlockIdx = AscendC::GetBlockIdx() / (AscendC::GetTaskRation() * kCnt_);
    aivParams_.kCntIndex = AscendC::GetBlockIdx() % (AscendC::GetTaskRation() * kCnt_);
    aivParams_.bCntIndex = newBlockIdx / (mCnt_ * nCnt_);
    aivParams_.indexParams = newBlockIdx;
    uint64_t cGmIndex = (aivParams_.indexParams + (bCnt_ * mCnt_ * nCnt_ - bCnt_ * mCnt_ * nCnt_ % usedCoreNum_)) %
                        (mCnt_ * nCnt_);
    uint64_t mainWindow = AscendC::Std::min(windowLen_, mCnt_);
    uint64_t mainRow = mCnt_ / mainWindow - 1UL;
    uint64_t tailWindow = mCnt_ - mainRow * mainWindow;
    uint64_t rowIdx = cGmIndex / nCnt_ / mainWindow;
    if (rowIdx < mainRow) {
        aivParams_.mCntIndex = rowIdx * mainWindow + cGmIndex % mainWindow;
        aivParams_.nCntIndex = (cGmIndex / mainWindow) % nCnt_;
    } else {
        rowIdx = mainRow;
        uint64_t tailIndex = cGmIndex - mainRow * mainWindow * nCnt_;
        aivParams_.mCntIndex = mainRow * mainWindow + tailIndex % tailWindow;
        aivParams_.nCntIndex = (tailIndex / tailWindow) % nCnt_;
    }
    if (rowIdx % NUM_TWO != 0UL) {
        aivParams_.nCntIndex = nCnt_ - 1UL - aivParams_.nCntIndex;
    }
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::UpdateAivBasicBlock()
{
    if (round_ < NUM_TWO) {
        aivParams_.curML1InAiv = aivParams_.mCntIndex != (mCnt_ - 1) ? mL1_ : (m_ - (mCnt_ - 1) * mL1_);
        aivParams_.curNL1InAiv = aivParams_.nCntIndex != (nCnt_ - 1) ? nL1_ : (n_ - (nCnt_ - 1) * nL1_);
        if constexpr (DispatchPolicy::FIXP_OPTI == Blaze::Gemm::MatMulL0C2Out::ND_FIXPIPE_1_2) {
            aivParams_.curAlignedNInAiv = Blaze::Gemm::CeilAlign(aivParams_.curNL1InAiv,
                                                                 static_cast<uint64_t>(AscendC::ONE_BLK_SIZE));
        } else {
            aivParams_.curAlignedNInAiv = aivParams_.curNL1InAiv;
        }
    }
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::UpdateAivParams(uint64_t index)
{
    mBurstBase_ = Blaze::Gemm::CeilAlign(Blaze::Gemm::CeilDiv(aivParams_.curML1InAiv, kCnt_ * AscendC::GetTaskRation()),
                                         Blaze::Gemm::CeilDiv(UB2GM_SRCGAP_UNIT, aivParams_.curAlignedNInAiv));
    uint64_t mBurstCnt = Blaze::Gemm::CeilDiv(aivParams_.curML1InAiv, mBurstBase_);
    uint64_t mBurstTail = aivParams_.curML1InAiv - (mBurstCnt - 1) * mBurstBase_;
    if (aivParams_.kCntIndex >= mBurstCnt) {
        copyGm2UbParams_.mBurstOri = 0;
    } else {
        copyGm2UbParams_.mBurstOri = (aivParams_.kCntIndex == mBurstCnt - 1) ? mBurstTail : mBurstBase_;
    }
    copyGm2UbParams_.kCnt = kCnt_;
    copyGm2UbParams_.mBurst = Blaze::Gemm::CeilDiv(copyGm2UbParams_.mBurstOri, aivMte2Num_);
    copyGm2UbParams_.offsetWorkspaceGM = (aivParams_.indexParams) * kCnt_ * baseM_ * alignBaseN_ +
                                         (aivParams_.kCntIndex * mBurstBase_ + copyGm2UbParams_.mBurst * index) *
                                             aivParams_.curAlignedNInAiv;
    copyUb2GmParams_.offsetCGm = aivParams_.nCntIndex * nL1_ + aivParams_.mCntIndex * mL1_ * n_ +
                                 (aivParams_.kCntIndex * mBurstBase_ + copyGm2UbParams_.mBurst * index) * n_ +
                                 aivParams_.bCntIndex * m_ * n_;
    uint64_t singleCnt = 1;
    if (index == singleCnt - 1) {
        copyGm2UbParams_.mBurst = copyGm2UbParams_.mBurstOri - (singleCnt - 1) * copyGm2UbParams_.mBurst;
    } else if (index >= singleCnt) {
        copyGm2UbParams_.mBurst = 0;
    }
    copyGm2UbParams_.burstLen = Blaze::Gemm::CeilAlign(copyGm2UbParams_.mBurst * aivParams_.curAlignedNInAiv,
                                                       Blaze::Gemm::BLOCK_BYTE_SIZE);
    copyGm2UbParams_.srcGap = baseM_ * alignBaseN_ - copyGm2UbParams_.burstLen;
    copyUb2GmParams_.mLength = copyGm2UbParams_.mBurst;
    copyUb2GmParams_.burstLen = aivParams_.curNL1InAiv;
    copyUb2GmParams_.dstGap = n_ - aivParams_.curNL1InAiv;
    copyUb2GmParams_.srcGap = aivParams_.curAlignedNInAiv - aivParams_.curNL1InAiv;
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::operator()() { Run(); }

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::FuseAndOut()
{
    const uint64_t rows = copyGm2UbParams_.mBurst;
    const uint64_t nValid = aivParams_.curNL1InAiv;
    const uint64_t kCnt = copyGm2UbParams_.kCnt;
    if (rows == 0 || nValid == 0) {
        return;
    }
    const uint64_t alignedPitch = Blaze::Gemm::CeilAlign(aivParams_.curAlignedNInAiv,
                                                         static_cast<uint64_t>(FUSION_DATA_BLOCK / sizeof(OutType)));
    const uint64_t accBytes = kCnt * rows * alignedPitch * sizeof(float);
    const uint64_t elemAlign = alignedPitch;
    // Mixed-dtype fusion (B16 output, FP32 compute domain): each staging row gains an extra
    // FP32 x3 unpack block next to the OutType x3/out block.
    constexpr bool K_MIXED_DTYPE = !FusionSameDomain_ && !AscendC::IsSameType<OutType, float>::value;
    const uint64_t stageRowBytes = elemAlign * (sizeof(OutType) + (K_MIXED_DTYPE ? sizeof(float) : 0UL));
    if (accBytes >= AscendC::TOTAL_UB_SIZE || stageRowBytes > AscendC::TOTAL_UB_SIZE - accBytes) {
        return;
    }
    const int64_t stageRows = static_cast<int64_t>(Blaze::Gemm::Max(
        static_cast<uint64_t>(1), Blaze::Gemm::Min(rows, (AscendC::TOTAL_UB_SIZE - accBytes) / stageRowBytes)));
    AscendC::LocalTensor<float> ubAcc{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(float)};
    // One 2D DataCopyPad per image: source rows are pitched curAlignedNInAiv*4B (ws layout,
    // srcGap in bytes); destination rows land at the alignedPitch*4B acc staging pitch
    // (dstGap in 32B blocks), so each image forms one flat FP32 region for the K-reduction.
    const uint32_t wsBlockBytes = static_cast<uint32_t>(nValid * sizeof(float));
    const uint32_t wsSrcGapBytes = static_cast<uint32_t>((aivParams_.curAlignedNInAiv - nValid) * sizeof(float));
    const uint32_t wsDstGapBlocks = static_cast<uint32_t>(
        (alignedPitch * sizeof(float) -
         Blaze::Gemm::CeilAlign(static_cast<uint64_t>(wsBlockBytes), static_cast<uint64_t>(FUSION_DATA_BLOCK))) /
        FUSION_DATA_BLOCK);
    for (uint64_t img = 0; img < kCnt; ++img) {
        AscendC::DataCopyExtParams wsImgParams{static_cast<uint16_t>(rows), wsBlockBytes, wsSrcGapBytes, wsDstGapBlocks,
                                               0};
        AscendC::DataCopyPad<float>(ubAcc[img * rows * alignedPitch],
                                    workspaceGlobal_[copyGm2UbParams_.offsetWorkspaceGM + img * baseM_ * alignBaseN_],
                                    wsImgParams, {false, 0, 0, 0});
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(Blaze::Gemm::ZERO_FLAG);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(Blaze::Gemm::ZERO_FLAG);
    // One flat add per image. Padding lanes fold garbage into garbage and are never copied out,
    // so no lane masking or zeroing is needed here.
    for (uint64_t img = 1; img < kCnt; ++img) {
        AscendC::Add(ubAcc[0], ubAcc[0], ubAcc[img * rows * alignedPitch], rows * alignedPitch);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    if constexpr (FusionSameDomain_ && !AscendC::IsSameType<OutType, float>::value) {
        // Same-domain mode: cast the reduced accumulator to OutType in place so the stage loop
        // below fuses with single flat B16 ops. In-place narrowing is safe: each vector
        // instruction fully reads its vl*4B source before writing the vl*2B result.
        AscendC::LocalTensor<OutType> ubOut{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(OutType)};
        AscendC::Cast(ubOut, ubAcc, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(rows * alignedPitch));
        AscendC::PipeBarrier<PIPE_V>();
    }
    // Mixed-dtype staging geometry, prepared once before the stage loop (loop invariants):
    // the x3 block occupies [accBytes, accBytes + x3StageBytes) and the FP32 unpack block
    // follows it. Both stay at fixed positions across stages; only the acc view walks with
    // stageOffset.
    const uint64_t x3StageBytes = stageRows * elemAlign * sizeof(OutType);
    const uint64_t x3f32Off = (accBytes + x3StageBytes) / sizeof(float);
    for (int64_t stageOffset = 0; stageOffset < static_cast<int64_t>(rows); stageOffset += stageRows) {
        const int64_t rowsThisStage = Blaze::Gemm::Min(stageRows, static_cast<int64_t>(rows) - stageOffset);
        const int64_t gmElemOffset = copyUb2GmParams_.offsetCGm + stageOffset * n_;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(FUSION_BUFFER_REUSE_EVENT);
        CopyX3Stage(accBytes, rowsThisStage, nValid, elemAlign, gmElemOffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FUSION_X3_EVENT);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FUSION_X3_EVENT);
        // Fusion segment, two variants. Staging views are always taken at the staging base
        // WITHOUT stageOffset: every stage overwrites the same position, only the acc view walks.
        if constexpr (AscendC::IsSameType<OutType, float>::value || FusionSameDomain_) {
            // Fusion in the OutType domain: one flat mul/add overwrites x3 in place (the x3
            // block doubles as out). The acc is already in the OutType domain here -- natively
            // for FP32 output, or via the in-place pre-cast above for same-domain B16.
            AscendC::LocalTensor<OutType> ubOut{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(OutType)};
            const int64_t accOff = stageOffset * static_cast<int64_t>(alignedPitch);
            const int64_t x3Off = static_cast<int64_t>(accBytes / sizeof(OutType));
            const int64_t fuseCount = rowsThisStage * static_cast<int64_t>(elemAlign);
            if constexpr (FUSION_IS_MUL) {
                AscendC::Mul(ubOut[x3Off], ubOut[x3Off], ubOut[accOff], fuseCount);
            } else {
                AscendC::Add(ubOut[x3Off], ubOut[x3Off], ubOut[accOff], fuseCount);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FUSION_OUTPUT_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FUSION_OUTPUT_EVENT);
        } else {
            // Mixed dtype (FP32 compute domain, B16 output): three tensor-level flat passes --
            // Cast-unpack x3 to the FP32 staging block (CAST_NONE, lossless), one flat FP32
            // mul/add with the acc stage view, Cast-pack with a single CAST_RINT rounding.
            // Padding lanes carry garbage through all passes and are never copied out.
            auto x3Stage = ubAcc[accBytes / sizeof(float)].template ReinterpretCast<OutType>();
            auto x3F32Stage = ubAcc[x3f32Off];
            auto accStage = ubAcc[static_cast<uint64_t>(stageOffset) * alignedPitch];
            const uint64_t fuseCount = static_cast<uint64_t>(rowsThisStage) * alignedPitch;
            AscendC::Cast(x3F32Stage, x3Stage, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(fuseCount));
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (FUSION_IS_MUL) {
                AscendC::Mul(x3F32Stage, x3F32Stage, accStage, fuseCount);
            } else {
                AscendC::Add(x3F32Stage, x3F32Stage, accStage, fuseCount);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(x3Stage, x3F32Stage, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(fuseCount));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FUSION_OUTPUT_EVENT);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FUSION_OUTPUT_EVENT);
        }
        CopyOutStage(accBytes, rowsThisStage, nValid, elemAlign, gmElemOffset);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(FUSION_BUFFER_REUSE_EVENT);
    }
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::CopyX3Stage(uint64_t accBytes, int64_t rows, int64_t nValid,
                                                        uint64_t elemPitch, int64_t gmElemOffset)
{
    const auto origin = asc::te::make_coord(0L, 0L);
    const auto validShape = asc::te::make_shape(rows, nValid);
    auto x3Ub = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, OutType>(accBytes),
        asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rows, static_cast<int64_t>(elemPitch)));
    auto x3UbTile = x3Ub.slice(origin, validShape);
    auto copyGmToUb = asc::te::make_copy(asc::te::copy_gm_to_ub{});
    if (!x3BatchBroadcast_) {
        auto x3Gm = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ OutType*>(x3GmAddr_) + gmElemOffset),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rows, n_));
        auto x3GmTile = x3Gm.slice(origin, validShape);
        asc::te::copy(copyGmToUb, x3UbTile, x3GmTile);
        return;
    }
    const int64_t firstRow = gmElemOffset / n_;
    const int64_t colOffset = gmElemOffset % n_;
    int64_t row = 0;
    while (row < rows) {
        const int64_t x3Row = (firstRow + row) % x3M_;
        const int64_t segRows = Blaze::Gemm::Min(rows - row, x3M_ - x3Row);
        auto segUb = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub, OutType>(accBytes + static_cast<uint64_t>(row) * elemPitch *
                                                                                 sizeof(OutType)),
            asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(segRows, static_cast<int64_t>(elemPitch)));
        auto segGm = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
                                              reinterpret_cast<__gm__ OutType*>(x3GmAddr_) + x3Row * n_ + colOffset),
                                          asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(segRows, n_));
        auto segUbTile = segUb.slice(origin, asc::te::make_shape(segRows, nValid));
        auto segGmTile = segGm.slice(origin, asc::te::make_shape(segRows, nValid));
        asc::te::copy(copyGmToUb, segUbTile, segGmTile);
        row += segRows;
    }
}

BLAZE_STREAMK_CLASS_TEMPLATE
__aicore__ inline void BLAZE_STREAMK_CLASS::CopyOutStage(uint64_t accBytes, int64_t rows, int64_t nValid,
                                                         uint64_t elemPitch, int64_t gmElemOffset)
{
    const auto origin = asc::te::make_coord(0L, 0L);
    const auto validShape = asc::te::make_shape(rows, nValid);
    auto outUb = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::ub, OutType>(accBytes),
        asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rows, static_cast<int64_t>(elemPitch)));
    auto outUbTile = outUb.slice(origin, validShape);
    auto outGm = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ OutType*>(cGmAddr_) + gmElemOffset),
        asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(rows, n_));
    auto outGmTile = outGm.slice(origin, validShape);
    auto copyUbToGm = asc::te::make_copy(asc::te::copy_ub_to_gm{});
    asc::te::copy(copyUbToGm, outGmTile, outUbTile);
}

#undef BLAZE_STREAMK_CLASS_TEMPLATE
#undef BLAZE_STREAMK_CLASS
} // namespace Block
} // namespace Epilogue

namespace Gemm::Block {
using Epilogue::Block::BlockEpilogueMatmulStreamK;
}

} // namespace Blaze
