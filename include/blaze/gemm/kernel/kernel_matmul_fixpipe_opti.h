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
 * \file kernel_matmul_fixpipe_opti.h
 * \brief
 */

#pragma once

#include "kernel_basic_intf.h"

#include "blaze/epilogue/block/block_epilogue_compat.h"
#include "blaze/epilogue/block/block_epilogue_fixpipe.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_mmad_matmul_bl1_full_load.h"
#include "blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h"
#include "blaze/gemm/kernel/kernel_universal_decl.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Kernel {

template <class ProblemShape_, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class GemmUniversal<ProblemShape_, BlockMmad_, BlockEpilogue_, BlockScheduler_,
                    AscendC::Std::enable_if_t<AscendC::Std::is_same_v<
                        KernelMmadMultiBlockFixpipeOpti, typename BlockMmad_::DispatchPolicy::ScheduleType>>> {
public:
    __aicore__ inline GemmUniversal()
    {
        if ASCEND_IS_AIV {
            Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);     // ping
            Sync::NotifyCube<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + 1); // pong
        }
    }
    __aicore__ inline ~GemmUniversal()
    {
        if ASCEND_IS_AIC {
            Sync::WaitForVector<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG, true);     // ping
            Sync::WaitForVector<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + 1, true); // pong
        }
    }

    using BlockMmad = BlockMmad_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;
    // mmad
    using BlockMmadParams = typename BlockMmad::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using BlockSchedulerParams = typename BlockScheduler::Params;
    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using BiasType = typename BlockMmad::BiasType;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutB = typename BlockMmad::LayoutB;
    using LayoutC = typename BlockMmad::LayoutC;
    using LayoutBias = typename BlockMmad::LayoutBias;
    using TupleShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using MakeLayoutA = asc::te::frame_layout_format<LayoutA>;
    using MakeLayoutB = asc::te::frame_layout_format<LayoutB, AscendC::Std::Int<asc::te::c0_element<BType>>>;
    using MakeLayoutC = asc::te::frame_layout_format<LayoutC, AscendC::Std::Int<asc::te::c0_element<CType>>>;
    using MakeLayoutBias = asc::te::frame_layout_format<LayoutBias, AscendC::Std::Int<asc::te::c0_element<BiasType>>>;
    static constexpr bool TRANS_B = BlockMmad::TRANS_B;
    static constexpr bool HAS_ELEMWISE = BlockMmad::DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_ADD ||
                                         BlockMmad::DispatchPolicy::FUSED_OP_TYPE == Blaze::Gemm::OP_TYPE_MUL;
    using MakeLayoutBL1 = AscendC::Std::conditional_t<
        TRANS_B, asc::te::frame_layout_format<asc::te::zn_layout_ptn, asc::te::layout_trait_default<BType>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::layout_trait_default<BType>>>;

    static_assert(
        AscendC::Std::is_one_of_v<
            AscendC::Std::tuple<AType, BType, CType, BiasType>, AscendC::Std::tuple<half, half, half, half>,
            AscendC::Std::tuple<half, half, half, float>, AscendC::Std::tuple<half, half, float, half>,
            AscendC::Std::tuple<half, half, float, float>,
            AscendC::Std::tuple<bfloat16_t, bfloat16_t, bfloat16_t, bfloat16_t>,
            AscendC::Std::tuple<bfloat16_t, bfloat16_t, bfloat16_t, float>,
            AscendC::Std::tuple<bfloat16_t, bfloat16_t, float, bfloat16_t>,
            AscendC::Std::tuple<bfloat16_t, bfloat16_t, float, float>, AscendC::Std::tuple<float, float, float, float>>,
        "Unsupported (AType, BType, CType, BiasType) combination");
    static_assert(!AscendC::Std::is_one_of_v<LayoutA, asc::te::nz_layout_ptn, asc::te::zn_layout_ptn> &&
                      !AscendC::Std::is_one_of_v<LayoutC, asc::te::nz_layout_ptn, asc::te::zn_layout_ptn>,
                  "LayoutA and LayoutC cannot be nz_layout_ptn or zn_layout_ptn");

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        Params() = default;
    };

    __aicore__ inline void operator()(Params const& params)
    {
        // 初始化epilogue和mmad
        BlockEpilogue epilogueOp;
        BlockMmad blockMmad;
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        Init(params);
        if ASCEND_IS_AIV {
            if (!params.mmadParams.splitM && AscendC::GetSubBlockIdx() > 0) {
                return;
            }
            curBlockIdx /= AscendC::GetTaskRation();
        }
        // 初始化blockScheduler
        BlockScheduler bs(params.problemShape, params.schParams);
        int64_t realCoreNums = bs.GetCoreNums();
        if (curBlockIdx >= realCoreNums) {
            return;
        }
        Blaze::Gemm::SetHF32(params.schParams.isHf32);
        auto epilogueParams = params.epilogueParams;
        if constexpr (HAS_ELEMWISE) {
            if constexpr (Blaze::Epilogue::Block::HasParamsOnlyInit<BlockEpilogue, decltype(epilogueParams)>::value) {
                epilogueParams.problemShape = params.problemShape;
            }
            epilogueOp.Init(epilogueParams);
        } else {
            if constexpr (Blaze::Epilogue::Block::HasParamsOnlyInit<BlockEpilogue, decltype(epilogueParams)>::value) {
                epilogueParams.problemShape = problemShape_;
                epilogueOp.Init(epilogueParams);
            } else {
                epilogueOp.Init(epilogueParams, problemShape_);
            }
        }
        if ASCEND_IS_AIC {
            blockMmad.Init(params.mmadParams);
        }
        MatmulProcess(params, epilogueOp, blockMmad, bs, curBlockIdx, AscendC::GetBlockNum(), bs.GetBlockNums());
        Blaze::Gemm::UnsetHF32(params.schParams.isHf32);
    }

private:
    __aicore__ inline auto MakeLayoutAGm(Params const& params)
    {
        // batch归一化到≥1
        const int64_t batch = AscendC::Std::max(asc::te::get<MNK_B>(params.problemShape), 1L);
        auto layoutA = MakeLayoutA{}(batch, m_, k_);
        if constexpr (!TRANS_A) {
            // 连续场景下rowStride表示k或1, 非连续场景下表示m轴的stride
            uint64_t rowStride = params.mmadParams.rowStride == 0 ? k_ : params.mmadParams.rowStride;
            // batch间距: m_*rowStride
            layoutA = asc::te::make_pattern_layout<LayoutA, asc::te::layout_trait_default<>>(
                asc::te::make_shape(batch, asc::te::make_shape(asc::te::make_shape(asc::te::_1{}, m_),
                                                               asc::te::make_shape(asc::te::_1{}, k_))),
                asc::te::make_stride(m_ * rowStride,
                                     asc::te::make_stride(asc::te::make_stride(asc::te::_0{}, rowStride),
                                                          asc::te::make_stride(asc::te::_0{}, asc::te::_1{}))));
        }
        return layoutA;
    }

    __aicore__ inline auto MakeLayoutGmA(Params const& params)
    {
        if constexpr (IS_SLICE_POLICY) {
            return MakeLayoutA3DForSlice(params);
        } else {
            return MakeLayoutAGm(params);
        }
    }

    // Block-A切片: 常规路径按coordB切batch维后取(m,k)块; slice policy无batch维, coordB不参与
    template <typename GmATensor>
    __aicore__ inline auto MakeBlockA(const GmATensor& gmA, Params const& params, int64_t coordB, int64_t coordM,
                                      int64_t shapeM, int64_t shapeK)
    {
        if constexpr (IS_SLICE_POLICY) {
            int64_t sliceM = static_cast<int64_t>(params.schParams.sliceM);
            return gmA.slice(asc::te::make_coord(coordM / sliceM, asc::te::make_coord(0L, 0L)),
                             asc::te::make_shape(shapeM / sliceM, asc::te::make_shape(sliceM, shapeK)));
        } else {
            auto gmABatch = asc::te::squeeze<0>(gmA.slice(asc::te::make_coord(coordB, asc::te::make_coord(0L, 0L)),
                                                          asc::te::make_shape(1L, asc::te::make_shape(m_, k_))));
            return gmABatch.slice(AscendC::MakeCoord(coordM, 0L), AscendC::MakeShape(shapeM, shapeK));
        }
    }

    __aicore__ inline void MatmulProcess(Params const& params, BlockEpilogue& epilogueOp, BlockMmad& blockMmad,
                                         BlockScheduler& bs, int64_t curBlockIdx, int64_t coreNums,
                                         int64_t totalBlockNums)
    {
        auto layoutA = MakeLayoutGmA(params);
        // B按[B,K,N]密排; batch归一化同MakeLayoutAGm
        const int64_t batch = AscendC::Std::max(asc::te::get<MNK_B>(params.problemShape), 1L);
        auto layoutB = MakeLayoutB{}(batch, k_, n_); // ND layout for B
        auto layoutC = MakeLayoutC{}(batch, m_, n_); // ND layout for C
        auto layoutBias = MakeLayoutBias{}(1L, n_);  // ND layout for Bias
        // A,B,C Gm Tensor
        auto gmA = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(aGmAddr_), layoutA);
        auto gmB = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(bGmAddr_), layoutB);
        auto gmC = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(cGmAddr_), layoutC);
        auto gmBias = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(biasGmAddr_), layoutBias);
        // B全载: B跨batch共享, 取首batch的2D视图
        auto gmcurB = asc::te::squeeze<0>(gmB.slice(asc::te::make_coord(0L, asc::te::make_coord(0L, 0L)),
                                                    asc::te::make_shape(1L, asc::te::make_shape(k_, n_))));
        if constexpr (IS_SLICE_POLICY) {
            SetL2Cache(gmA, gmB, params.schParams.l2CacheMode);
        }

        for (int64_t blockIdx = curBlockIdx; blockIdx < totalBlockNums; blockIdx += coreNums) {
            auto blockShape = bs.template GetBlockShape<TRANS_B, BType>(blockIdx);
            auto blockCoord = bs.GetBlockCoord(blockIdx); // (m_, n_, k_, b)
            auto coordM = asc::te::get<MNK_M>(blockCoord);
            auto coordN = asc::te::get<MNK_N>(blockCoord);
            auto coordB = asc::te::get<MNK_B>(blockCoord);
            auto shapeM = asc::te::get<MNK_M>(blockShape);
            auto shapeN = asc::te::get<MNK_N>(blockShape);
            auto shapeK = asc::te::get<MNK_K>(blockShape);
            shapeN = AscendC::Std::min(shapeN, static_cast<int64_t>(n_) - coordN);
            if (shapeM <= 0 || shapeN <= 0) {
                continue;
            }
            TupleShape validBlockShape{shapeM, shapeN, shapeK, asc::te::get<MNK_B>(blockShape)};

            // 按coordB切batch维取本batch的A/B块(零成本视图)
            auto gmBlockA = MakeBlockA(gmA, params, coordB, coordM, shapeM, shapeK);
            auto gmBlockB = asc::te::squeeze<0>(
                gmB.slice(asc::te::make_coord(coordB, asc::te::make_coord(0L, coordN)),
                          asc::te::make_shape(1L, asc::te::make_shape(shapeK, shapeN))));

            auto gmBlockBias = gmBias.slice(AscendC::MakeCoord(0L, coordN), AscendC::MakeShape(1L, shapeN));
            if ASCEND_IS_AIC {
                if constexpr (Blaze::Epilogue::Block::HasGetAccumulatorTensor<BlockEpilogue>::value) {
                    auto ubLocal = epilogueOp.GetAccumulatorTensor({shapeM, shapeN});
                    if constexpr (BlockMmad::DispatchPolicy::FULL_LOAD_MODE == B_FULL_LOAD_MODE) {
                        blockMmad(gmBlockA, gmcurB, gmBias, ubLocal, validBlockShape);
                    } else {
                        blockMmad(gmBlockA, gmBlockB, gmBlockBias, ubLocal, validBlockShape);
                    }
                } else {
                    auto layoutUB = MakeLayoutC{}(shapeM, shapeN);
                    auto ubLocal = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(0),
                                                        layoutUB);
                    if constexpr (BlockMmad::DispatchPolicy::FULL_LOAD_MODE == B_FULL_LOAD_MODE) {
                        blockMmad(gmBlockA, gmcurB, gmBias, ubLocal, validBlockShape);
                    } else {
                        blockMmad(gmBlockA, gmBlockB, gmBlockBias, ubLocal, validBlockShape);
                    }
                }
            }
            if ASCEND_IS_AIV {
                // offsetC carries the batch component (element units): C is [B, M, N] densely packed.
                int64_t offsetC = static_cast<int64_t>(coordB) * static_cast<int64_t>(m_) * static_cast<int64_t>(n_) +
                                  coordM * n_ + coordN;
                epilogueOp(validBlockShape, offsetC, params.mmadParams.splitM, params.schParams.baseM,
                           params.schParams.baseN, params.mmadParams.ubDB);
            }
        }
    }
    __aicore__ inline auto MakeLayoutA3DForSlice(Params const& params)
    {
        int64_t sliceM = static_cast<int64_t>(params.schParams.sliceM);
        int64_t sliceBatch = static_cast<int64_t>(m_) / sliceM;
        int64_t srcNdStride = static_cast<int64_t>(params.schParams.srcNdStride);

        return asc::te::make_pattern_layout<
            NDSliceLayoutPtn, asc::te::layout_trait<AType, AscendC::Std::Int<asc::te::c0_element<AType>>>>(
            asc::te::make_shape(sliceBatch, asc::te::make_shape(sliceM, k_)),
            asc::te::make_stride(srcNdStride, asc::te::make_stride(k_, 1L)));
    }

    __aicore__ inline void Init(Params const& params)
    {
        problemShape_ = params.problemShape;
        auto blockMmadParams = params.mmadParams;
        m_ = static_cast<uint64_t>(asc::te::get<MNK_M>(params.problemShape));
        n_ = static_cast<uint64_t>(asc::te::get<MNK_N>(params.problemShape));
        k_ = static_cast<uint64_t>(asc::te::get<MNK_K>(params.problemShape));
        aGmAddr_ = reinterpret_cast<__gm__ AType*>(blockMmadParams.aGmAddr);
        bGmAddr_ = reinterpret_cast<__gm__ BType*>(blockMmadParams.bGmAddr);
        cGmAddr_ = reinterpret_cast<__gm__ CType*>(blockMmadParams.cGmAddr);
        biasGmAddr_ = reinterpret_cast<__gm__ BiasType*>(blockMmadParams.biasGmAddr);
    }

    template <typename TensorA, typename TensorB>
    __aicore__ inline void SetL2Cache(TensorA& gmA, TensorB& gmB, uint32_t l2CacheMode)
    {
        if (l2CacheMode == ALL_L2_CACHE_DISABLE || l2CacheMode == B_L2_CACHE_DISABLE) {
            gmB.set_l2_cache_hint(asc::te::cache_mode::disable);
        }
        if (l2CacheMode == ALL_L2_CACHE_DISABLE || l2CacheMode == A_L2_CACHE_DISABLE) {
            gmA.set_l2_cache_hint(asc::te::cache_mode::disable);
        }
    }

private:
    static constexpr bool TRANS_A = BlockMmad::TRANS_A;
    static constexpr uint64_t NON_CONTIGUOUS_TYPE = BlockMmad::NON_CONTIGUOUS_TYPE;
    static constexpr bool IS_SLICE_POLICY = NON_CONTIGUOUS_TYPE ==
                                            static_cast<uint64_t>(NoContiguousType::NON_CONTIGUOUS_TYPE_SLICE);
    static constexpr uint64_t AIC_SYNC_AIV_MODE_4 = 4;
    static constexpr uint16_t AIV_SYNC_AIC_FLAG = 4;
    static constexpr uint16_t AIC_SYNC_AIV_FLAG = 6;
    static constexpr uint16_t FLAG_ID_MAX = 16;
    __gm__ AType* aGmAddr_;
    __gm__ BType* bGmAddr_;
    __gm__ CType* cGmAddr_;
    __gm__ BiasType* biasGmAddr_ = nullptr; // 可选输入，直接初始化

    TupleShape problemShape_{};
    uint64_t curBatchIdx_ = {0};
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
};

} // namespace Kernel
} // namespace Gemm
} // namespace Blaze
