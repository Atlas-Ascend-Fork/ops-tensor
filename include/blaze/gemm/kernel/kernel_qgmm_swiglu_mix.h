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
 * \file kernel_qgmm_swiglu_mix.h
 * \brief INT8 grouped SwiGLU with K-group weighting and complete-row dynamic quantization.
 */

#pragma once

#include "kernel_basic_intf.h"
#include "kernel_operator_list_tensor_intf.h"
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "blaze/gemm/kernel/kernel_universal_decl.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"
#include "c_api/spr/spr.h"
#include "tensor_api/tensor.h"

namespace Blaze {
namespace Gemm {
namespace Kernel {

/*!
 * \brief INT8 NZ grouped matmul with ordered K-group weighting and complete-row dynamic quantization.
 *
 * The caller supplies expanded INT8 NZ weights in expert order. The first epilogue writes FP32 SwiGLU
 * tiles to GM. The second epilogue reads complete rows from that workspace for per-token quantization.
 */
template <class ProblemShape_, class BlockMmad_, class BlockEpilogueTuple_, class BlockScheduler_>
class GemmUniversal<
    ProblemShape_, BlockMmad_, BlockEpilogueTuple_, BlockScheduler_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_same_v<KernelGmmSwiGluMix, typename BlockMmad_::DispatchPolicy::ScheduleType> &&
        AscendC::Std::tuple_size<BlockEpilogueTuple_>::value == 2>> {
    static constexpr uint32_t RAW_SLOT_COUNT = 2;
    static constexpr uint32_t BRANCH_COUNT = 2;
    static constexpr uint32_t ACT_BRANCH = 0;
    static constexpr uint32_t GATE_BRANCH = 1;
    static constexpr uint8_t CUMSUM_GROUP_LIST = 0;

public:
    using ProblemShape = ProblemShape_;
    using BlockMmad = BlockMmad_;
    using BlockScheduler = BlockScheduler_;
    using Epilogue1 = typename AscendC::Std::tuple_element<0, BlockEpilogueTuple_>::type;
    using Epilogue2 = typename AscendC::Std::tuple_element<1, BlockEpilogueTuple_>::type;
    using BlockShape = typename BlockMmad::BlockShape;
    using Policy = typename BlockMmad::DispatchPolicy;
    static_assert(AscendC::Std::is_same_v<typename BlockMmad::AType, int8_t> &&
                      AscendC::Std::is_same_v<typename BlockMmad::BType, int8_t> &&
                      AscendC::Std::is_same_v<typename BlockMmad::L0CType, int32_t>,
                  "Integer SwiGLU requires INT8 operands and INT32 accumulators.");
    static_assert(AscendC::Std::is_same_v<typename BlockMmad::LayoutA, asc::te::nd_ext_layout_ptn> &&
                      AscendC::Std::is_same_v<typename BlockMmad::LayoutB, asc::te::nz_layout_ptn>,
                  "Integer SwiGLU requires ND X and NZ W8.");
    static_assert(Policy::FULL_LOAD_MODE == NONE_FULL_LOAD_MODE,
                  "Integer SwiGLU requires loading A separately for each K-group slice.");

    struct Params {
        ProblemShape problemShape{};           //!< M, full N, full K, E.
        typename BlockMmad::Params mmParams{}; //!< Cube problem shape {M, H, groupK, 1}, where H is one branch's width.
        typename Epilogue1::Params epilogue1Params{};
        typename Epilogue2::Params epilogue2Params{};
        GM_ADDR groupListGmAddr{nullptr};
        GM_ADDR weightScaleGmAddr{nullptr};
        uint32_t groupNum{0};
        uint32_t scaleGroups{0};
        uint8_t groupListType{0};
        bool singleWeight{false}; //!< Selects contiguous expert scales (true) or a scale TensorList (false).
    };

    __aicore__ inline void operator()(const Params& params)
    {
        uint64_t coveredRows = 0;
        if ASCEND_IS_AIC {
            // BlockMmad manages the AIC's MTE/MMAD events over its lifetime.
            BlockMmad mm;
            mm.Init(params.mmParams);
            coveredRows = Run(params, &mm);
        }
        if ASCEND_IS_AIV {
            const asc_override_strategy saturationStrategy = asc_get_saturation_strategy();
            asc_set_saturation_strategy(asc_override_strategy::USE_API);
            coveredRows = Run(params, nullptr);

            // A row can span tiles written by different AIVs. Wait for all S writes before reading complete rows.
            AscendC::SyncAll<true>();
            const uint64_t task = AscendC::GetBlockIdx();
            const uint64_t tasks = static_cast<uint64_t>(AscendC::GetBlockNum()) * AscendC::GetTaskRation();
            const uint64_t base = coveredRows / tasks;
            const uint64_t remainder = coveredRows % tasks;
            const uint64_t begin = task * base + Min(task, remainder);
            const uint64_t end = begin + base + (task < remainder ? 1 : 0);

            Epilogue2 epilogue2;
            epilogue2.Init(params.epilogue2Params);
            epilogue2(begin, end);
            asc_set_saturation_strategy(saturationStrategy);
        }
    }

private:
    __aicore__ inline uint64_t Run(const Params& params, BlockMmad* mm)
    {
        const int64_t n = asc::te::get<MNK_N>(params.problemShape);
        const int64_t k = asc::te::get<MNK_K>(params.problemShape);
        const int64_t groupK = k / params.scaleGroups;
        const auto groupLayout = asc::te::make_layout(asc::te::make_shape(int64_t{params.groupNum}),
                                                      asc::te::make_stride(int64_t{1}));
        const auto groupList = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ int64_t*>(params.groupListGmAddr)),
            groupLayout);

        BlockScheduler scheduler(params.epilogue1Params.baseM, params.epilogue1Params.baseN,
                                 asc::te::get<MNK_K>(params.mmParams.l0TileShape));
        Epilogue1 epilogue1;
        epilogue1.Init(params.epilogue1Params);

        int64_t prefix = 0;
        // Keep the raw-slot sequence across tiles and experts, including the one-K-group per-channel path.
        uint64_t step = 0;
        for (uint32_t expert = 0; expert < params.groupNum; ++expert) {
            const int64_t value = groupList[expert];
            const int64_t rows = params.groupListType == CUMSUM_GROUP_LIST ? value - prefix : value;
            const uint64_t rowBegin = static_cast<uint64_t>(prefix);
            prefix = params.groupListType == CUMSUM_GROUP_LIST ? value : prefix + rows;
            if (rows == 0) {
                continue;
            }

            const int64_t mTiles = CeilDiv(rows, int64_t{params.epilogue1Params.baseM});
            // Spread the expert's rows over the original tile count while keeping the Cube row alignment.
            const uint32_t balancedBaseM = static_cast<uint32_t>(CeilAlign(CeilDiv(rows, mTiles), int64_t{BLOCK_CUBE}));
            scheduler.UpdateBaseM(balancedBaseM);
            scheduler.UpdateNextProblem(typename BlockScheduler::ProblemShape{rows, n / BRANCH_COUNT, groupK, 0});
            ProcessSingleGroup(params, scheduler, mm, epilogue1, expert, rows, rowBegin, &step);
        }

        if ASCEND_IS_AIC {
            const uint64_t drainStart = step > RAW_SLOT_COUNT ? step - RAW_SLOT_COUNT : 0;
            for (uint64_t s = drainStart; s < step; ++s) {
                Sync::WaitForVector(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + (s % RAW_SLOT_COUNT), true);
            }
        }
        return static_cast<uint64_t>(prefix);
    }

    __aicore__ inline void ProcessSingleGroup(const Params& params, BlockScheduler& scheduler, BlockMmad* mm,
                                              Epilogue1& epilogue1, uint32_t expert, int64_t rows, uint64_t rowBegin,
                                              uint64_t* step)
    {
        const int64_t n = asc::te::get<MNK_N>(params.problemShape);
        const int64_t k = asc::te::get<MNK_K>(params.problemShape);
        const int64_t h = n / BRANCH_COUNT;
        const int64_t groupK = k / params.scaleGroups;
        const auto gmA = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ int8_t*>(params.mmParams.aGmAddr) +
                                                         rowBegin * k),
            MakeNDExtLayout<int8_t>(rows, k, k));
        const auto gmB = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ int8_t*>(params.mmParams.bGmAddr) +
                                                         uint64_t{expert} * k * n),
            asc::te::make_frame_layout<asc::te::nz_layout_ptn, asc::te::layout_trait_default<int8_t>>(k, n));

        const int64_t expertScaleCount = params.scaleGroups * n;
        __gm__ uint64_t* expertScalePtr = nullptr;
        if ASCEND_IS_AIV {
            if (params.singleWeight) {
                expertScalePtr = reinterpret_cast<__gm__ uint64_t*>(params.weightScaleGmAddr) +
                                 expert * expertScaleCount;
            } else {
                AscendC::ListTensorDesc list(reinterpret_cast<__gm__ void*>(params.weightScaleGmAddr));
                expertScalePtr = list.GetDataPtr<uint64_t>(expert);
            }
        }
        const auto expertScales = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(expertScalePtr),
            asc::te::make_layout(asc::te::make_shape(expertScaleCount), asc::te::make_stride(int64_t{1})));

        typename BlockScheduler::BlockInfo tile{};
        while (scheduler.GetNextBlock(tile)) {
            const int64_t mOffset = asc::te::get<MNK_M>(tile.blockCoord);
            const int64_t hOffset = asc::te::get<MNK_N>(tile.blockCoord);
            const uint32_t curM = static_cast<uint32_t>(asc::te::get<MNK_M>(tile.blockShape));
            const uint32_t curN = static_cast<uint32_t>(asc::te::get<MNK_N>(tile.blockShape));

            for (uint32_t kGroupIdx = 0; kGroupIdx < params.scaleGroups; ++kGroupIdx) {
                const uint32_t slot = static_cast<uint32_t>(*step % RAW_SLOT_COUNT);
                const bool lastKGroup = kGroupIdx + 1 == params.scaleGroups;
                if ASCEND_IS_AIC {
                    if (*step >= RAW_SLOT_COUNT) {
                        Sync::WaitForVector(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot, true);
                    }

                    const auto blockA = gmA.slice(asc::te::make_coord(mOffset, int64_t{kGroupIdx} * groupK),
                                                  asc::te::make_shape(int64_t{curM}, groupK));
                    const auto actWeight = gmB.slice(asc::te::make_coord(int64_t{kGroupIdx} * groupK, hOffset),
                                                     asc::te::make_shape(groupK, int64_t{curN}));
                    const auto gateWeight = gmB.slice(asc::te::make_coord(int64_t{kGroupIdx} * groupK, hOffset + h),
                                                      asc::te::make_shape(groupK, int64_t{curN}));
                    auto rawAct = epilogue1.GetAccumulatorTensor({curM, curN, BRANCH_COUNT * slot + ACT_BRANCH});
                    auto rawGate = epilogue1.GetAccumulatorTensor({curM, curN, BRANCH_COUNT * slot + GATE_BRANCH});
                    const BlockShape shape{curM, curN, groupK, 1};
                    // In NONE_FULL_LOAD_MODE, the two MMAD calls load the same A tile from GM to L1 twice.
                    (*mm)(blockA, actWeight, rawAct, shape);
                    (*mm)(blockA, gateWeight, rawGate, shape);
                    Sync::NotifyVector(Sync::FIXPIPE_AIC_READY_FLAG_BASE + slot, true);
                }

                if ASCEND_IS_AIV {
                    Sync::WaitForCube(Sync::FIXPIPE_AIC_READY_FLAG_BASE + slot);
                    const int64_t actOffset = kGroupIdx * n + hOffset;
                    const auto scaleShape = asc::te::make_shape(int64_t{curN});
                    const auto actScale = expertScales.slice(asc::te::make_coord(actOffset), scaleShape);
                    const auto gateScale = expertScales.slice(asc::te::make_coord(actOffset + h), scaleShape);
                    epilogue1(actScale, gateScale, rowBegin + mOffset, hOffset, curM, curN, kGroupIdx == 0, lastKGroup,
                              slot);
                }
                ++(*step);
            }
        }
    }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Blaze
