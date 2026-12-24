/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License. You may obtain a copy
 * of the License at
 *
 * https://www.hiascend.com/software/ascend-cann-license
 *
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied. See the License for the specific language governing
 * permissions and limitations under the License.
 */

/**
 * \file grouped_matmul_add_kernel_ut.h
 * \brief Split-M UB inplace-add kernel-UT wrapper (mirrors the shipped arch35 adapter shape).
 *        useUbAdd=true routes to INPLACE_ADD_UB + BlockEpilogueInplaceAdd (split-M fixpipe to UB,
 *        AIV accumulate back to GM); useUbAdd=false routes to the GM atomic-add path.
 */
#pragma once

#include <cstdint>

#include "blaze_kernel_stub.h"
#include "kernel_operator.h"
#include "tensor_api/tensor.h"

#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/epilogue/block/block_epilogue_inplace_add.h"
#include "blaze/gemm/block/block_mmad_matmul_basic.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/gemm/kernel/kernel_grouped_matmul.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/policy/dispatch_policy.h"

namespace GmmAddUT {
#pragma pack(push, 8)
struct GmmAddTilingData {
    // gmmAddParams
    uint32_t groupNum;
    uint32_t groupListType;
    uint64_t mTailCnt;
    uint64_t nTailCnt;
    uint32_t weightNoL2Cache;
    uint32_t addChunkRows;
    // mmTilingData
    int64_t M;
    int64_t N;
    int64_t Ka;
    int64_t mL1;
    int64_t nL1;
    int64_t kL1;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t stepKa;
    uint32_t stepKb;
    uint16_t dbL0C;
    // epilogueParams (UB path only): buffer is exposed directly so cases can pin the
    // result-slot rotation depth; production derives it from mL1 / baseM.
    uint64_t buffer;
    int64_t ubPanelM;
};
#pragma pack(pop)

template <typename AType, typename BType, typename CType, typename BiasType, bool useUbAdd,
          typename LayoutA = AscendC::Te::DNExtLayoutPtn, typename LayoutB = AscendC::Te::NDExtLayoutPtn>
__aicore__ inline void RunGmmAdd(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y, GM_ADDR tilingAddr)
{
    const auto& t = *reinterpret_cast<const GmmAddTilingData*>(tilingAddr);
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<0, 0, Blaze::Gemm::KernelGroupedMmadNoQuant, 0,
                                                              useUbAdd ? Blaze::Gemm::MatmulOutputMode::INPLACE_ADD_UB :
                                                                         Blaze::Gemm::MatmulOutputMode::INPLACE_ADD>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    BiasType, LayoutBias>;
    using BlockEpilogue = AscendC::Std::conditional_t<useUbAdd, Blaze::Epilogue::Block::BlockEpilogueInplaceAdd,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename Kernel::Params;
    using GMMTiling = typename Kernel::GMMTiling;
    using BlockSchedulerParams = typename BlockScheduler::Params;

    GMMTiling gmmParams{t.groupNum,
                        2, // groupType: SPLIT_K, groups carve the K range
                        t.groupListType,
                        1UL, // singleX
                        1UL, // singleWeight
                        1UL, // singleY
                        0U,  // hasBias
                        t.weightNoL2Cache};
    constexpr uint32_t nTailAlign = BlockMmad::WEIGHT_NZ_FORMAT ?
                                        static_cast<uint32_t>(AscendC::Te::C0_ELEMENT<BType>) :
                                        1U;
    constexpr uint32_t ubTailAlign = 16U; // cube granularity, keeps sub-blocks aligned
    BlockSchedulerParams schedulerParams{static_cast<int32_t>(t.mL1),
                                         static_cast<int32_t>(t.nL1),
                                         t.mTailCnt,
                                         t.nTailCnt,
                                         useUbAdd ? ubTailAlign : 1U,
                                         useUbAdd ? ubTailAlign : nTailAlign,
                                         2, // groupType: SPLIT_K
                                         t.groupNum,
                                         t.M,
                                         true,
                                         true,
                                         true,
                                         BlockMmad::TRANS_B,
                                         BlockMmad::WEIGHT_NZ_FORMAT,
                                         static_cast<uint32_t>(sizeof(BType)),
                                         t.groupListType,
                                         BlockScheduler::MatrixView::Matrix,
                                         false};

    typename BlockMmad::Params mmParams{x,
                                        weight,
                                        y,
                                        nullptr, // biasGmAddr
                                        groupList,
                                        nullptr, // workspaceGmAddr
                                        static_cast<uint64_t>(t.mL1),
                                        static_cast<uint64_t>(t.nL1),
                                        static_cast<uint64_t>(t.kL1),
                                        t.baseM,
                                        t.baseN,
                                        t.baseK,
                                        2U, // l1Stages
                                        t.dbL0C,
                                        nullptr}; // scaleGmAddr

    typename BlockEpilogue::Params epilogueParams{};
    if constexpr (useUbAdd) {
        epilogueParams.baseM = t.baseM;
        epilogueParams.baseN = t.baseN;
        epilogueParams.buffer = t.buffer != 0 ? t.buffer : 1UL;
        epilogueParams.ubPanelM = t.ubPanelM;
        epilogueParams.addChunkRows = t.addChunkRows;
    }

    ProblemShape problemShape{t.M, t.N, t.Ka, static_cast<int64_t>(1)};
    Params params{problemShape, mmParams, epilogueParams, schedulerParams, gmmParams};
    Kernel kernel;
    kernel(params);
}
} // namespace GmmAddUT

template <typename AType, typename BType, typename CType, typename BiasType, bool useUbAdd,
          typename LayoutA = AscendC::Te::DNExtLayoutPtn, typename LayoutB = AscendC::Te::NDExtLayoutPtn>
__global__ __aicore__ void gmm_add_kernel_entry(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(Blaze::Gemm::MIX_CV_RATIO == 1U ? KERNEL_TYPE_MIX_AIC_1_1 : KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::InitSocState();
    GmmAddUT::RunGmmAdd<AType, BType, CType, BiasType, useUbAdd, LayoutA, LayoutB>(x, weight, groupList, y, tiling);
}
