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
 * \file kernel_grouped_matmul.h
 * \brief Non-quant grouped matmul kernel implemented with Tensor API.
 */

#pragma once

#include <cstdint>

#include "kernel_basic_intf.h"
#include "c_api/spr/spr.h"
#include "kernel_operator_list_tensor_intf.h"
#include "tensor_api/tensor.h"

#include "blaze/epilogue/block/block_epilogue_compat.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/gemm/kernel/kernel_universal_decl.h"
#include "blaze/gemm/tile/compute.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"

namespace Blaze {
namespace Gemm {
namespace Kernel {

template <class ProblemShape_, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class GemmUniversal<ProblemShape_, BlockMmad_, BlockEpilogue_, BlockScheduler_,
                    AscendC::Std::enable_if_t<AscendC::Std::is_same_v<
                        KernelGroupedMmadNoQuant, typename BlockMmad_::DispatchPolicy::ScheduleType>>> {
private:
    static constexpr bool ENABLE_SWIGLU = BlockMmad_::DispatchPolicy::FUSED_OP_TYPE == Gemm::OP_TYPE_SWIGLU;
    static constexpr int64_t N_BRANCHES = ENABLE_SWIGLU ? SWIGLU_BRANCH_COUNT : 1;
    // The vector pipe consumes the FP32 input. MTE3 reads a separate 16-bit output buffer.
    static constexpr pipe_t FIXPIPE_ACK_PIPE = ENABLE_SWIGLU ? PIPE_V : PIPE_MTE3;

public:
    using ProblemShape = ProblemShape_;
    using BlockMmad = BlockMmad_;
    using BlockEpilogue = BlockEpilogue_;
    using BlockScheduler = BlockScheduler_;
    using DispatchPolicy = typename BlockMmad::DispatchPolicy;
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
    using BlockShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using GroupCoord = typename BlockScheduler::GroupCoord;

    static constexpr bool TRANS_A = BlockMmad::TRANS_A;
    static constexpr bool TRANS_B = BlockMmad::TRANS_B;
    static constexpr bool WEIGHT_NZ = BlockMmad::WEIGHT_NZ_FORMAT;
    static constexpr bool ENABLE_INPLACE_ADD = DispatchPolicy::OUTPUT_MODE == MatmulOutputMode::INPLACE_ADD;
    static constexpr bool ENABLE_INPLACE_ADD_UB = DispatchPolicy::OUTPUT_MODE == MatmulOutputMode::INPLACE_ADD_UB;
    static constexpr bool ENABLE_GELU = DispatchPolicy::FUSED_OP_TYPE == Gemm::OP_TYPE_GELU;
    static constexpr bool ENABLE_QUANT = DispatchPolicy::FUSED_OP_TYPE == Gemm::OP_TYPE_QUANT;
    static constexpr bool ENABLE_RELU = DispatchPolicy::FUSED_OP_TYPE == Gemm::OP_TYPE_RELU;
    using EpilogueInputType = AscendC::Std::conditional_t<ENABLE_GELU || ENABLE_SWIGLU, float, CType>;
    static_assert(!((ENABLE_GELU || ENABLE_RELU) && (ENABLE_INPLACE_ADD || ENABLE_INPLACE_ADD_UB)),
                  "GMM GELU/RELU epilogues do not support the inplace-add output mode.");
    static_assert(!((ENABLE_QUANT || ENABLE_SWIGLU) &&
                    (ENABLE_GELU || ENABLE_RELU || ENABLE_INPLACE_ADD || ENABLE_INPLACE_ADD_UB)),
                  "Fixpipe-input epilogues cannot use the GELU, RELU or inplace-add protocol.");
    static_assert(!(ENABLE_QUANT || ENABLE_SWIGLU) ||
                      !AscendC::Std::is_same_v<BlockEpilogue, Blaze::Epilogue::Block::BlockEpilogueEmpty>,
                  "Fixpipe epilogue mode requires a non-empty block epilogue.");
    static_assert(!ENABLE_INPLACE_ADD_UB || Blaze::Epilogue::Block::HasGetAccumulatorTensor<BlockEpilogue>::value,
                  "INPLACE_ADD_UB requires a block epilogue providing GetAccumulatorTensor.");

    struct GMMTiling {
        uint32_t groupNum{0};
        int32_t groupType{0};
        uint32_t groupListType{0};
        uint64_t singleX{0};
        uint64_t singleWeight{0};
        uint64_t singleY{0};
        uint32_t hasBias{0};
        uint32_t weightNoL2Cache{0};
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schedulerParams;
        GMMTiling gmmParams;
    };

    __aicore__ inline void operator()(const Params& params)
    {
        if constexpr (ENABLE_INPLACE_ADD) {
            if ASCEND_IS_AIV {
                return;
            }
        }
        if (AscendC::GetBlockNum() == 0 || params.gmmParams.groupNum == 0 || !IsValidGroupParams(params)) {
            return;
        }
        if constexpr (ENABLE_QUANT) {
            if ASCEND_IS_AIV {
                if (!params.mmParams.splitM && AscendC::GetSubBlockIdx() != 0) {
                    return;
                }
            }
        }
        if constexpr (ENABLE_INPLACE_ADD_UB) {
            if ASCEND_IS_AIV {
                ASCENDC_ASSERT(
                    static_cast<int64_t>(AscendC::GetTaskRation()) == static_cast<int64_t>(Blaze::Gemm::MIX_CV_RATIO),
                    { KERNEL_LOG(KERNEL_ERROR, "INPLACE_ADD_UB launch topology mismatches MIX_CV_RATIO"); });
            }
        }

        asc_override_strategy saturationStrategy = asc_override_strategy::USE_API;
        {
            BlockEpilogue epilogue;
            Init(params, epilogue);
            // Sparse groupList is [E, 2]: each entry is [actualGroupIdx, groupSize], with non-zero
            // groups front-loaded. Flatten both columns into the linear GM layout.
            const auto groupListSize = static_cast<int64_t>(params.gmmParams.groupNum) *
                                       (params.gmmParams.groupListType == GROUP_LIST_TYPE_SPARSE ?
                                            SPARSE_GROUP_LIST_ITEM_STRIDE :
                                            static_cast<int64_t>(1));
            auto groupListLayout = asc::te::make_layout(asc::te::make_shape(groupListSize), asc::te::make_shape(1L));
            auto gmGroupList = asc::te::make_tensor(
                asc::te::make_mem_ptr<AscendC::Te::Location::GM>(
                    reinterpret_cast<__gm__ int64_t*>(params.mmParams.groupListGmAddr)),
                groupListLayout);
            BlockScheduler bs(params.schedulerParams);

            if constexpr (ENABLE_QUANT || ENABLE_SWIGLU) {
                if ASCEND_IS_AIV {
                    if constexpr (ENABLE_QUANT) {
                        saturationStrategy = asc_get_saturation_strategy();
                        asc_set_saturation_strategy(asc_override_strategy::USE_API);
                    }
                    epilogue.Init(params.epilogueParams);
                    // Every participating AIV supplies one initial credit per UB slot.
                    for (uint16_t slot = 0; slot < params.mmParams.ubDB; ++slot) {
                        Sync::NotifyCube<Sync::SYNC_MODE_INTRA, FIXPIPE_ACK_PIPE>(Sync::FIXPIPE_AIV_ACK_FLAG_BASE +
                                                                                  slot);
                    }
                }
            } else {
                if ASCEND_IS_AIV {
                    if constexpr (ENABLE_INPLACE_ADD_UB) {
                        ProcessUbAddGroups(params, bs, gmGroupList, epilogue);
                    } else if constexpr (ENABLE_GELU) {
                        ProcessGeluGroups(params, bs, gmGroupList, epilogue);
                    } else {
                        ProcessEmptyGroups(params, bs, gmGroupList);
                    }
                    return;
                }
            }

            // Keep the group-list cursor in original M rows, independent of the scheduling view.
            int64_t rowEnd = 0;
            for (uint32_t loopIdx = 0; loopIdx < params.gmmParams.groupNum; ++loopIdx) {
                uint32_t groupIdx = loopIdx;
                if (params.gmmParams.groupListType == GROUP_LIST_TYPE_SPARSE &&
                    params.gmmParams.groupType == GROUP_TYPE_SPLIT_M) {
                    groupIdx = static_cast<uint32_t>(
                        gmGroupList[static_cast<int64_t>(loopIdx) * SPARSE_GROUP_LIST_ITEM_STRIDE +
                                    SPARSE_GROUP_LIST_GROUP_IDX_OFFSET]);
                    bs.SetGroupIdx(groupIdx);
                }
                int64_t splitValue;
                if constexpr (ENABLE_QUANT || ENABLE_SWIGLU) {
                    const int64_t totalM = asc::te::get<MNK_M>(params.problemShape);
                    const bool cumulative = params.gmmParams.groupListType == GROUP_LIST_TYPE_OFFSET;
                    const int64_t value = gmGroupList[loopIdx];
                    // Check before cumulative subtraction; finish only the already-submitted prefix.
                    if (value < (cumulative ? rowEnd : 0) || value > (cumulative ? totalM : totalM - rowEnd)) {
                        break;
                    }
                    splitValue = cumulative ? value - rowEnd : value;
                    rowEnd += splitValue;
                } else {
                    splitValue = GetSplitValueFromGroupList(params, gmGroupList, loopIdx);
                }
                auto groupCoord = PrepareGroup(params, bs, groupIdx, splitValue);

                auto problemM = asc::te::get<MNK_M>(problemShape_);
                auto problemN = asc::te::get<MNK_N>(problemShape_);
                auto problemK = asc::te::get<MNK_K>(problemShape_);
                if (problemM <= 0 || problemN <= 0 || problemK <= 0) {
                    // Sparse groupList front-loads non-zero groups; the first empty group marks the end.
                    if (params.gmmParams.groupType == GROUP_TYPE_SPLIT_M &&
                        params.gmmParams.groupListType == GROUP_LIST_TYPE_SPARSE && problemM <= 0) {
                        break;
                    }
                    continue;
                }
                if constexpr (ENABLE_QUANT) {
                    ProcessFixpipeSingleGroup(params, bs, problemShape_, groupCoord, epilogue);
                } else {
                    bool useUbThisGroup = true;
                    if constexpr (ENABLE_INPLACE_ADD_UB) {
                        // UB-vs-GM admission: the K window here, the UB capacity
                        // at tiling time (SetUbAddMSplitTiling falls back to the
                        // atomic tiling when the layout does not fit).
                        useUbThisGroup = IsUbAddGroupK(problemK);
                    }
                    ProcessSingleGroup(params, bs, groupCoord, groupIdx, epilogue, useUbThisGroup);
                }
            }
        } // Finish all groups before epilogue destruction and Vector-mode restoration.
        if constexpr (ENABLE_QUANT || ENABLE_SWIGLU) {
            if constexpr (ENABLE_QUANT) {
                if ASCEND_IS_AIV {
                    asc_set_saturation_strategy(saturationStrategy);
                }
            }
            if ASCEND_IS_AIC {
                // Consume the final returned credit, or the initial credit of an unused slot.
                for (uint16_t slot = 0; slot < params.mmParams.ubDB; ++slot) {
                    Sync::WaitForVector<Sync::SYNC_MODE_INTRA, PIPE_FIX>(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot,
                                                                         params.mmParams.splitM != 0);
                }
            }
        } else if constexpr (ENABLE_GELU) {
            if ASCEND_IS_AIC {
                const uint16_t slotCount = params.mmParams.ubDB > 1 ? static_cast<uint16_t>(2U) :
                                                                      static_cast<uint16_t>(1U);
                for (uint16_t slot = 0; slot < slotCount; ++slot) {
                    Sync::WaitForVector<Sync::SYNC_MODE_INTRA, PIPE_FIX>(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot,
                                                                         params.mmParams.splitM != 0);
                }
            }
        }
    }

private:
    static constexpr int32_t GROUP_TYPE_NO_SPLIT = -1;
    static constexpr int32_t GROUP_TYPE_SPLIT_M = 0;
    static constexpr int32_t GROUP_TYPE_SPLIT_K = 2;
    static constexpr uint32_t GROUP_LIST_TYPE_OFFSET = 0;
    static constexpr uint32_t GROUP_LIST_TYPE_COUNT = 1;
    static constexpr uint32_t GROUP_LIST_TYPE_SPARSE = 2;
    static constexpr int64_t SPARSE_GROUP_LIST_ITEM_STRIDE = 2;
    static constexpr int64_t SPARSE_GROUP_LIST_GROUP_IDX_OFFSET = 0;
    static constexpr int64_t SPARSE_GROUP_LIST_SPLIT_VALUE_OFFSET = 1;
    static constexpr uint64_t DIM_NUM = 2;
    // for gmm_add k_g ∈ [MIN, MAX] support ub add
    static constexpr int64_t UB_GROUP_MIN_K = 2048;
    static constexpr int64_t UB_GROUP_MAX_K = 16384;

    static constexpr uint64_t NZ_DESC_DIM_NUM = 4;
    static constexpr uint64_t SHAPE_BUF_SIZE = 8;
    static constexpr uint64_t OUTER_BLOCK_SIZE = 16;
    static constexpr uint64_t A_C0_SIZE = asc::te::c0_element<AType>;
    static constexpr uint64_t B_C0_SIZE = asc::te::c0_element<BType>;
    static constexpr uint64_t OUTPUT_BLOCK_ELEMENTS = BLOCK_BYTE_SIZE / sizeof(CType);
    static constexpr uint8_t FILL_ZERO_EVENT_ID = 0;

    using MakeLayoutA = asc::te::frame_layout_format<LayoutA, AscendC::Std::Int<A_C0_SIZE>>;
    using MakeLayoutB = asc::te::frame_layout_format<LayoutB, AscendC::Std::Int<B_C0_SIZE>>;
    using MakeLayoutC = asc::te::frame_layout_format<LayoutC, AscendC::Std::Int<asc::te::c0_element<CType>>>;
    using MakeLayoutEpilogueInput = asc::te::frame_layout_format<
        LayoutC, AscendC::Std::Int<asc::te::c0_element<EpilogueInputType>>>;
    using MakeLayoutBias = asc::te::frame_layout_format<LayoutBias, AscendC::Std::Int<asc::te::c0_element<BiasType>>>;
    using MakeLinearLayout = asc::te::frame_layout_format<asc::te::nd_ext_layout_ptn,
                                                          asc::te::layout_trait_default<CType>>;

    // AIC/AIV 两侧共用的逐组准入谓词：双侧同源，避免阈值修改只改一侧导致 READY/ACK 失配。
    __aicore__ inline static bool IsUbAddGroupK(int64_t groupK)
    {
        return groupK >= UB_GROUP_MIN_K && groupK <= UB_GROUP_MAX_K;
    }

    __aicore__ inline void ProcessFixpipeSingleGroup(const Params& params, BlockScheduler& scheduler,
                                                     const ProblemShape& groupShape, const GroupCoord& offsets,
                                                     BlockEpilogue& epilogue)
    {
        const int64_t r = asc::te::get<MNK_K>(groupShape);
        const int64_t batchCount = asc::te::get<MNK_B>(groupShape);
        const int64_t viewM = scheduler.GetGroupViewM();
        auto layoutA = asc::te::make_pattern_layout<
            asc::te::nd_layout_ptn, asc::te::layout_trait<AType, AscendC::Std::Int<asc::te::c0_element<AType>>>>(
            asc::te::make_shape(batchCount, asc::te::make_shape(viewM, r)),
            asc::te::make_stride(r, asc::te::make_stride(batchCount * r, asc::te::_1{})));
        auto layoutB = MakeLayoutB{}(batchCount, r, r);
        auto gmA = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ AType*>(params.mmParams.aGmAddr) +
                                                         asc::te::get<MNK_M>(offsets)),
            layoutA);
        auto gmB = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ BType*>(params.mmParams.bGmAddr) +
                                                         asc::te::get<MNK_N>(offsets)),
            layoutB);
        auto gmBias = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(
                                               reinterpret_cast<__gm__ BiasType*>(params.mmParams.biasGmAddr)),
                                           MakeLayoutBias{}(1L, r));
        const int64_t core = static_cast<int64_t>(GetCurrentBlockIdx());
        const int64_t cores = AscendC::GetBlockNum();
        for (int64_t task = scheduler.GetFirstBlockIdx(core); task < scheduler.GetBlockNums(); task += cores) {
            auto shape = scheduler.template GetBlockShape<TRANS_B, BType>(task);
            const auto coord = scheduler.GetBlockCoord(task);
            const int64_t rows = asc::te::get<MNK_M>(shape);
            const auto columns = asc::te::get<MNK_N>(shape);
            const auto k = asc::te::get<MNK_K>(shape);
            const auto row = asc::te::get<MNK_M>(coord);
            const auto col = asc::te::get<MNK_N>(coord);
            const auto batch = asc::te::get<MNK_B>(coord);
            if (rows <= 0 || columns <= 0) {
                continue;
            }
            if ASCEND_IS_AIC {
                auto a = asc::te::squeeze<0>(gmA.slice(AscendC::MakeCoord(batch, AscendC::MakeCoord(row, 0L)),
                                                       AscendC::MakeShape(1L, AscendC::MakeShape(rows, k))));
                auto rotation = asc::te::squeeze<0>(gmB.slice(AscendC::MakeCoord(batch, AscendC::MakeCoord(0L, col)),
                                                              AscendC::MakeShape(1L, AscendC::MakeShape(k, columns))));
                auto bias = gmBias.slice(AscendC::MakeCoord(0L, col), AscendC::MakeShape(1L, columns));
                auto output = epilogue.GetAccumulatorTensor({rows, columns, 0});
                blockMmad_(a, rotation, bias, output, shape, ENABLE_QUANT);
            }
            if ASCEND_IS_AIV {
                epilogue(shape, scheduler.GetOutputBlockCoord(task));
            }
        }
    }

    __aicore__ inline void Init(const Params& params, BlockEpilogue& epilogue)
    {
        problemShape_ = params.problemShape;
        preOffset_ = 0;
        if ASCEND_IS_AIC {
            blockMmad_.Init(params.mmParams);
        }
        if constexpr (ENABLE_QUANT) {
            static_assert(AscendC::Std::is_same_v<typename BlockEpilogue::DataTypeIn, CType>,
                          "Fixpipe output type must match the epilogue input type.");
        }
        if constexpr (ENABLE_SWIGLU) {
            static_assert(AscendC::Std::is_same_v<typename BlockEpilogue::DataTypeScale, void>,
                          "Non-quantized grouped SwiGLU requires DataTypeScale = void.");
            static_assert(BlockEpilogue::DIRECT_OUTPUT &&
                              AscendC::Std::is_same_v<typename BlockEpilogue::DataTypeIn, EpilogueInputType> &&
                              AscendC::Std::is_same_v<typename BlockEpilogue::DataTypeOut, CType>,
                          "Grouped SwiGLU requires FP32 Fixpipe input and matching direct output without scales.");
        }
        if constexpr (ENABLE_GELU) {
            static_assert(AscendC::Std::is_same_v<typename BlockEpilogue::DataTypeIn, EpilogueInputType>,
                          "GMM GELU Fixpipe output type must match the epilogue input type.");
            static_assert(BlockEpilogue::UB_BUFFER_DEPTH == 1 || BlockEpilogue::UB_BUFFER_DEPTH == 2,
                          "GMM GELU requires one or two UB slots.");
            static_assert(BlockEpilogue::ROW_PITCH_GRANULARITY > 0 && BlockEpilogue::ROW_PITCH_GRANULARITY % 32U == 0,
                          "GMM GELU requires an Nz2ND-compatible UB row pitch.");
            baseN_ = static_cast<int64_t>(params.mmParams.nL0);
            if ASCEND_IS_AIV {
                BlockEpilogueParams epilogueParams;
                epilogueParams.splitM = params.mmParams.splitM;
                epilogue.Init(epilogueParams);
                const bool splitM = params.mmParams.splitM != 0;
                if (splitM || AscendC::GetSubBlockIdx() == 0) {
                    constexpr uint16_t slotCount = static_cast<uint16_t>(BlockEpilogue::UB_BUFFER_DEPTH);
                    for (uint16_t slot = 0; slot < slotCount; ++slot) {
                        Sync::NotifyCube<Sync::SYNC_MODE_INTRA, PIPE_MTE3>(Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot);
                    }
                }
            }
        }
        if constexpr (ENABLE_INPLACE_ADD_UB) {
            // Mirror the epilogue's slot-count clamp so both sides derive the same
            // modulus for the slot rotation and the READY/ACK flag ids.
            ubSlotCnt_ = Blaze::Gemm::Min(Blaze::Gemm::Max<uint64_t>(params.epilogueParams.buffer, 1UL),
                                          static_cast<uint64_t>(Gemm::Sync::FIXPIPE_MAX_SLOT_COUNT));
            epilogue.Init(params.epilogueParams);
        }
    }

    template <typename T>
    __aicore__ inline __gm__ T* GetTensorAddr(uint64_t tensorIdx, GM_ADDR tensorListAddr) const
    {
        AscendC::ListTensorDesc tensorList(reinterpret_cast<__gm__ void*>(tensorListAddr));
        return tensorList.GetDataPtr<T>(tensorIdx);
    }

    template <typename T>
    __aicore__ inline __gm__ T* ResolveTensorAddr(uint64_t tensorIdx, GM_ADDR tensorAddr) const
    {
        if constexpr (ENABLE_INPLACE_ADD || ENABLE_SWIGLU || ENABLE_INPLACE_ADD_UB) {
            return reinterpret_cast<__gm__ T*>(tensorAddr);
        } else {
            return GetTensorAddr<T>(tensorIdx, tensorAddr);
        }
    }

    __aicore__ inline void GetTensorShape(uint64_t tensorIdx, GM_ADDR tensorListAddr, uint64_t* shape, bool isWeight)
    {
        AscendC::ListTensorDesc tensorList(reinterpret_cast<__gm__ void*>(tensorListAddr));
        AscendC::TensorDesc<int32_t> desc;
        desc.SetShapeAddr(shapeBuf_);
        tensorList.GetDesc(desc, tensorIdx);
        auto dim = desc.GetDim();
        if (dim < DIM_NUM || dim > SHAPE_BUF_SIZE) {
            return;
        }

        if (isWeight && WEIGHT_NZ && dim >= NZ_DESC_DIM_NUM) {
            auto logicalK = TRANS_B ? desc.GetShape(dim - 4) * B_C0_SIZE : desc.GetShape(dim - 3) * OUTER_BLOCK_SIZE;
            auto logicalN = TRANS_B ? desc.GetShape(dim - 3) * OUTER_BLOCK_SIZE : desc.GetShape(dim - 4) * B_C0_SIZE;
            shape[0] = TRANS_B ? logicalN : logicalK;
            shape[1] = TRANS_B ? logicalK : logicalN;
            return;
        }
        for (uint64_t index = 0, count = 0; index < dim; ++index) {
            if (dim - index <= DIM_NUM) {
                shape[count++] = static_cast<uint64_t>(desc.GetShape(index));
            }
        }
    }

    __aicore__ inline bool IsSingleTensor(const GMMTiling& gmmParams) const
    {
        return gmmParams.singleX == 1 && gmmParams.singleWeight == 1 && gmmParams.singleY == 1;
    }

    __aicore__ inline bool IsValidGroupParams(const Params& params) const
    {
        auto validGroupListType = params.gmmParams.groupListType == GROUP_LIST_TYPE_OFFSET ||
                                  params.gmmParams.groupListType == GROUP_LIST_TYPE_COUNT;
        if constexpr (ENABLE_SWIGLU) {
            // Check the shared configuration before either side starts the UB handshake.
            constexpr bool SPLIT_M = DispatchPolicy::L0C2OUT_MODEL == ND_ALIG_1V2_FIXPIPE;
            const auto& mm = params.mmParams;
            // Each AIV waits once per scheduled tile. Both branches must fit in one Fixpipe iteration.
            const auto outputTileN = params.schedulerParams.baseN;
            if (outputTileN <= 0 || mm.nL0 != mm.nL1 ||
                mm.nL1 != static_cast<uint64_t>(outputTileN) * SWIGLU_BRANCH_COUNT) {
                return false;
            }
            // The single-AIV epilogue reserves UB for the full Fixpipe input, including both branches.
            const auto& ep = params.epilogueParams;
            const auto tileM = params.schedulerParams.baseM;
            if (tileM <= 0 || static_cast<uint64_t>(tileM) != mm.mL1 || ep.baseM != mm.mL1 || ep.baseN != mm.nL1) {
                return false;
            }
            const int64_t n = asc::te::get<MNK_N>(params.problemShape);
            const int64_t k = asc::te::get<MNK_K>(params.problemShape);
            if (mm.splitM != static_cast<uint64_t>(SPLIT_M) || mm.ubDB != 1 || !IsSingleTensor(params.gmmParams) ||
                params.gmmParams.hasBias != 0 || mm.biasGmAddr != nullptr || n <= 0 || n % SWIGLU_BRANCH_COUNT != 0 ||
                k <= 0 || params.gmmParams.groupNum > INT64_MAX / k / n) {
                return false;
            }
        }
        if constexpr (ENABLE_QUANT || ENABLE_SWIGLU) {
            return params.gmmParams.groupType == GROUP_TYPE_SPLIT_M && validGroupListType &&
                   params.mmParams.groupListGmAddr != nullptr && asc::te::get<MNK_K>(params.problemShape) > 0 &&
                   asc::te::get<MNK_B>(params.problemShape) > 0;
        }
        // inplace add only support split-k, split-k do not support groupList sparse
        if constexpr (ENABLE_INPLACE_ADD || ENABLE_INPLACE_ADD_UB) {
            return params.gmmParams.groupType == GROUP_TYPE_SPLIT_K && validGroupListType &&
                   IsSingleTensor(params.gmmParams) && params.gmmParams.hasBias == 0 &&
                   params.mmParams.groupListGmAddr != nullptr;
        }
        validGroupListType = validGroupListType || params.gmmParams.groupListType == GROUP_LIST_TYPE_SPARSE;
        auto validGroupType = params.gmmParams.groupType == GROUP_TYPE_NO_SPLIT ||
                              params.gmmParams.groupType == GROUP_TYPE_SPLIT_M ||
                              params.gmmParams.groupType == GROUP_TYPE_SPLIT_K;
        if constexpr (ENABLE_GELU) {
            validGroupType = validGroupType && params.gmmParams.groupType != GROUP_TYPE_SPLIT_K;
        }
        return validGroupType && validGroupListType &&
               (params.gmmParams.groupType == GROUP_TYPE_NO_SPLIT || params.mmParams.groupListGmAddr != nullptr);
    }

    __aicore__ inline void SetProblemShape(const Params& params, uint32_t groupIdx, int64_t splitValue)
    {
        if constexpr (ENABLE_QUANT || ENABLE_SWIGLU) {
            // Preserve the original group shape; folding and offsets belong to the scheduler.
            problemShape_ = ProblemShape{splitValue, asc::te::get<MNK_N>(params.problemShape),
                                         asc::te::get<MNK_K>(params.problemShape),
                                         asc::te::get<MNK_B>(params.problemShape)};
            return;
        }
        if constexpr (ENABLE_INPLACE_ADD || ENABLE_INPLACE_ADD_UB) {
            auto problemM = asc::te::get<MNK_M>(params.problemShape);
            auto problemN = asc::te::get<MNK_N>(params.problemShape);
            problemShape_ = ProblemShape{problemM, problemN, splitValue, 1};
            return;
        }

        // Preserve the shape resolved by previous groups. Mixed or multi tensors resolve it per group.
        const bool isSingleTensor = IsSingleTensor(params.gmmParams);
        auto problemM = asc::te::get<MNK_M>(problemShape_);
        auto problemN = asc::te::get<MNK_N>(problemShape_);
        auto problemK = asc::te::get<MNK_K>(problemShape_);
        if (!isSingleTensor) {
            uint64_t xShape[DIM_NUM] = {0, 0};
            uint64_t weightShape[DIM_NUM] = {0, 0};
            GetTensorShape(params.gmmParams.singleX == 0 ? groupIdx : 0, params.mmParams.aGmAddr, xShape, false);
            GetTensorShape(params.gmmParams.singleWeight == 0 ? groupIdx : 0, params.mmParams.bGmAddr, weightShape,
                           true);
            problemM = static_cast<int64_t>(TRANS_A ? xShape[1] : xShape[0]);
            problemK = static_cast<int64_t>(TRANS_B ? weightShape[1] : weightShape[0]);
            problemN = static_cast<int64_t>(TRANS_B ? weightShape[0] : weightShape[1]);
        } else if (params.gmmParams.groupType == GROUP_TYPE_SPLIT_K && groupIdx == 0U) {
            // For split-K single tensors, derive M from the X descriptor instead of trusting the tiling shape.
            uint64_t xShape[DIM_NUM] = {0, 0};
            GetTensorShape(0U, params.mmParams.aGmAddr, xShape, false);
            problemM = static_cast<int64_t>(TRANS_A ? xShape[1] : xShape[0]);
        }
        if (params.gmmParams.groupType == GROUP_TYPE_SPLIT_M) {
            problemM = splitValue;
        } else if (params.gmmParams.groupType == GROUP_TYPE_SPLIT_K) {
            problemK = splitValue;
        }
        problemShape_ = ProblemShape{problemM, problemN, problemK, 1};
    }

    template <typename GroupListTensor>
    __aicore__ inline int64_t GetSplitValueFromGroupList(const Params& params, const GroupListTensor& gmGroupList,
                                                         uint32_t groupIdx)
    {
        int64_t splitValue = 0;
        if (params.gmmParams.groupType == GROUP_TYPE_NO_SPLIT) {
            return splitValue;
        }
        if (params.gmmParams.groupListType == GROUP_LIST_TYPE_OFFSET) {
            const int64_t offset = gmGroupList[groupIdx];
            splitValue = offset - preOffset_;
            preOffset_ = offset;
        } else if (params.gmmParams.groupListType == GROUP_LIST_TYPE_COUNT) {
            splitValue = gmGroupList[groupIdx];
        } else if (params.gmmParams.groupListType == GROUP_LIST_TYPE_SPARSE) {
            const auto splitValueIdx = static_cast<int64_t>(groupIdx) * SPARSE_GROUP_LIST_ITEM_STRIDE +
                                       SPARSE_GROUP_LIST_SPLIT_VALUE_OFFSET;
            splitValue = gmGroupList[splitValueIdx];
        }
        return splitValue;
    }

    __aicore__ inline GroupCoord PrepareGroup(const Params& params, BlockScheduler& bs, uint32_t groupIdx,
                                              int64_t splitValue)
    {
        SetProblemShape(params, groupIdx, splitValue);
        if constexpr (ENABLE_SWIGLU) {
            return bs.UpdateNextGroup(ProblemShape{splitValue, asc::te::get<MNK_N>(problemShape_) / N_BRANCHES,
                                                   asc::te::get<MNK_K>(problemShape_), 1});
        }
        return bs.UpdateNextGroup(problemShape_);
    }

    // The kernel owns zero-template lifetime, pipeline synchronization and UB-to-GM orchestration.
    // The Tile layer fills the contiguous UB tensor with the requested value.
    template <typename ZeroUbTensor>
    __aicore__ inline void PrepareZeroUb(const ZeroUbTensor& zeroUb, uint32_t zeroTileElements, bool& zeroUbReady) const
    {
        if (zeroUbReady || zeroTileElements == 0) {
            return;
        }

        Blaze::Gemm::Tile::FillUb<CType>::FillWithValue(zeroUb, static_cast<CType>(0));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FILL_ZERO_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FILL_ZERO_EVENT_ID);
        zeroUbReady = true;
    }

    template <typename GmTensor, typename ZeroUbTensor>
    __aicore__ inline bool CopyZeroUbToGm(const GmTensor& gmDst, const ZeroUbTensor& zeroUb, uint32_t zeroTileElements,
                                          bool& zeroUbReady) const
    {
        using GmElementType = asc::te::get_attribute_element_type<typename GmTensor::element_type*>;
        using GmLayoutPattern = asc::te::get_layout_pattern<typename GmTensor::layout_type>;
        static_assert(AscendC::Std::is_same_v<GmElementType, CType>,
                      "CopyZeroUbToGm requires a GM tensor with the output scalar type");
        static_assert(AscendC::Std::is_same_v<GmLayoutPattern, asc::te::nd_ext_layout_ptn>,
                      "CopyZeroUbToGm requires a contiguous NDExt GM tensor");

        auto outputElements = static_cast<uint64_t>(asc::te::get_total_column_shape(gmDst.layout()));
        if (outputElements == 0 || zeroTileElements == 0) {
            return false;
        }

        PrepareZeroUb(zeroUb, zeroTileElements, zeroUbReady);
        auto copyUB2GM = asc::te::make_copy(asc::te::copy_ub_to_gm{});
        auto copiedElements = static_cast<uint64_t>(0);
        while (copiedElements < outputElements) {
            auto currentElements = static_cast<int64_t>(
                Min(static_cast<uint64_t>(zeroTileElements), outputElements - copiedElements));
            auto gmOutput = gmDst.slice(
                asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(copiedElements)),
                asc::te::make_shape(static_cast<int64_t>(1), currentElements));
            auto ubOutput = zeroUb.slice(asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(0)),
                                         asc::te::make_shape(static_cast<int64_t>(1), currentElements));
            asc::te::copy(copyUB2GM, gmOutput, ubOutput);
            copiedElements += static_cast<uint64_t>(currentElements);
        }
        return true;
    }

    __aicore__ inline void WaitZeroGmCopy(bool hasOutputCopy) const
    {
        if (!hasOutputCopy) {
            return;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(FILL_ZERO_EVENT_ID);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(FILL_ZERO_EVENT_ID);
    }

    template <typename GroupListTensor>
    __aicore__ inline void ProcessEmptyGroups(const Params& params, BlockScheduler& bs,
                                              const GroupListTensor& gmGroupList)
    {
        if (params.gmmParams.groupType != GROUP_TYPE_SPLIT_K || params.mmParams.groupListGmAddr == nullptr) {
            return;
        }

        auto taskRatio = AscendC::GetTaskRation();
        auto logicalCoreNum = static_cast<uint64_t>(AscendC::GetBlockNum());
        if (taskRatio == 0 || logicalCoreNum == 0) {
            return;
        }

        // In a MIX_AIC_1_2 launch, both AIV sub-blocks participate. Give each AIV a disjoint
        // contiguous element range so no two vector cores write the same GM address.
        auto logicalCoreIdx = static_cast<uint64_t>(AscendC::GetBlockIdx()) / taskRatio;
        auto workerIdx = logicalCoreIdx * taskRatio + AscendC::GetSubBlockIdx();
        auto workerNum = logicalCoreNum * taskRatio;
        if (workerIdx >= workerNum) {
            return;
        }

        constexpr int64_t emptyOutputUbElements = static_cast<int64_t>(AscendC::TOTAL_UB_SIZE / sizeof(CType));
        auto zeroUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, CType>(0),
                                           MakeLinearLayout{}(static_cast<int64_t>(1), emptyOutputUbElements));
        auto zeroTileElements = static_cast<uint32_t>(asc::te::get_total_column_shape(zeroUb.layout()));
        auto zeroUbReady = false;
        auto hasOutputCopy = false;

        for (uint32_t groupIdx = 0; groupIdx < params.gmmParams.groupNum; ++groupIdx) {
            // Empty output only needs group shape parsing and C offset progression;
            auto splitValue = GetSplitValueFromGroupList(params, gmGroupList, groupIdx);
            SetProblemShape(params, groupIdx, splitValue);

            auto m = asc::te::get<MNK_M>(problemShape_);
            auto n = asc::te::get<MNK_N>(problemShape_);
            auto k = asc::te::get<MNK_K>(problemShape_);
            auto currentCOffset = bs.UpdateNextOutputOffset(problemShape_);
            if (m <= 0 || n <= 0 || k != 0) {
                continue;
            }

            // [M, 0] * [0, N] is an M-by-N zero tensor. The output is contiguous, so split its
            // flattened element range rather than imposing an unnecessary row-alignment constraint.
            auto totalElements = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
            auto elementsPerWorker = CeilAlign(CeilDiv(totalElements, workerNum), OUTPUT_BLOCK_ELEMENTS);
            auto workerOffset = workerIdx * elementsPerWorker;
            if (workerOffset >= totalElements) {
                continue;
            }
            auto workerElements = Min(elementsPerWorker, totalElements - workerOffset);
            auto cPtr = GetTensorAddr<CType>(params.gmmParams.singleY == 0 ? groupIdx : 0, params.mmParams.cGmAddr) +
                        currentCOffset;
            auto gmGroupOutput = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>(cPtr),
                MakeLinearLayout{}(static_cast<int64_t>(1), static_cast<int64_t>(totalElements)));
            auto gmWorkerOutput = gmGroupOutput.slice(
                asc::te::make_coord(static_cast<int64_t>(0), static_cast<int64_t>(workerOffset)),
                asc::te::make_shape(static_cast<int64_t>(1), static_cast<int64_t>(workerElements)));
            if (CopyZeroUbToGm(gmWorkerOutput, zeroUb, zeroTileElements, zeroUbReady)) {
                hasOutputCopy = true;
            }
        }
        WaitZeroGmCopy(hasOutputCopy);
    }

    template <typename GroupListTensor>
    __aicore__ inline void ProcessGeluGroups(const Params& params, BlockScheduler& bs,
                                             const GroupListTensor& gmGroupList, BlockEpilogue& epilogue)
    {
        // MIX_AIC_1_2 still launches both AIV sub-blocks. In single-AIV mode AIV1 must not
        // mirror the scheduler or participate in READY/ACK, otherwise it races AIV0 on UB and GM.
        if (params.mmParams.splitM == 0 && AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        const uint64_t taskRatio = static_cast<uint64_t>(AscendC::GetTaskRation());
        if (taskRatio == 0) {
            return;
        }
        // Mirror the paired AIC's block sequence: same groups, same task interleaving, same skips.
        const auto aicIdx = static_cast<int64_t>(AscendC::GetBlockIdx()) / static_cast<int64_t>(taskRatio);
        for (uint32_t loopIdx = 0; loopIdx < params.gmmParams.groupNum; ++loopIdx) {
            uint32_t groupIdx = loopIdx;
            if (params.gmmParams.groupListType == GROUP_LIST_TYPE_SPARSE &&
                params.gmmParams.groupType == GROUP_TYPE_SPLIT_M) {
                groupIdx = static_cast<uint32_t>(
                    gmGroupList[static_cast<int64_t>(loopIdx) * SPARSE_GROUP_LIST_ITEM_STRIDE +
                                SPARSE_GROUP_LIST_GROUP_IDX_OFFSET]);
                bs.SetGroupIdx(groupIdx);
            }
            auto splitValue = GetSplitValueFromGroupList(params, gmGroupList, loopIdx);
            auto groupCoord = PrepareGroup(params, bs, groupIdx, splitValue);

            auto m = asc::te::get<MNK_M>(problemShape_);
            auto n = asc::te::get<MNK_N>(problemShape_);
            auto k = asc::te::get<MNK_K>(problemShape_);
            if (m <= 0 || n <= 0 || k <= 0) {
                // Sparse groupList front-loads non-zero groups; mirror the paired AIC's early exit.
                if (params.gmmParams.groupType == GROUP_TYPE_SPLIT_M &&
                    params.gmmParams.groupListType == GROUP_LIST_TYPE_SPARSE && m <= 0) {
                    break;
                }
                continue;
            }
            if (aicIdx >= bs.GetCoreNums()) {
                continue; // the paired AIC does not process this group either
            }
            const int64_t firstTaskIdx = bs.GetFirstBlockIdx(aicIdx);
            if (firstTaskIdx >= bs.GetBlockNums()) {
                continue;
            }
            auto cOffset = asc::te::get<MNK_B>(groupCoord);
            auto cPtr = ResolveTensorAddr<CType>(params.gmmParams.singleY == 0 ? groupIdx : 0,
                                                 params.mmParams.cGmAddr) +
                        cOffset;
            for (int64_t taskIdx = firstTaskIdx; taskIdx < bs.GetBlockNums(); taskIdx += AscendC::GetBlockNum()) {
                auto blockShape = bs.template GetBlockShape<TRANS_B, BType>(taskIdx);
                auto blockCoord = bs.GetBlockCoord(taskIdx);
                auto blockM = asc::te::get<MNK_M>(blockShape);
                auto blockN = asc::te::get<MNK_N>(blockShape);
                auto blockMOffset = asc::te::get<MNK_M>(blockCoord);
                auto blockNOffset = asc::te::get<MNK_N>(blockCoord);
                if (blockM <= 0 || blockN <= 0) {
                    continue; // skipped by the AIC as well, no signal was sent
                }
                epilogue(cPtr + blockMOffset * n + blockNOffset, blockM, blockN, n, baseN_);
            }
        }
    }

    template <typename TensorB>
    __aicore__ inline void SetWeightL2CacheHint(TensorB& gmB, const Params& params, int64_t problemM) const
    {
        if (params.gmmParams.weightNoL2Cache == 1 && static_cast<int64_t>(params.mmParams.mL1) > problemM) {
            gmB.set_l2_cache_hint(asc::te::cache_mode::disable);
        } else {
            gmB.set_l2_cache_hint(asc::te::cache_mode::normal);
        }
    }

    template <typename TensorB>
    __aicore__ inline auto GetWeightBlock(const TensorB& gmB, int64_t k, int64_t blockN, int64_t col,
                                          int64_t outputN) const
    {
        if constexpr (ENABLE_SWIGLU) {
            // Keep the full group view so adjacent gate and up columns can be loaded together.
            return AscendC::Std::make_tuple(gmB, col, outputN);
        } else {
            return gmB.slice(asc::te::make_coord(0L, col), asc::te::make_shape(k, blockN));
        }
    }

    template <typename Coord>
    __aicore__ inline auto GetOutputBlock(BlockEpilogue& epilogue, __gm__ CType* cPtr, const BlockShape& shape,
                                          const Coord& coord) const
    {
        const auto rows = asc::te::get<MNK_M>(shape);
        const auto cols = asc::te::get<MNK_N>(shape);
        if constexpr (ENABLE_SWIGLU ||
                      (ENABLE_GELU && Blaze::Epilogue::Block::HasGetAccumulatorTensor<BlockEpilogue>::value)) {
            // The epilogue expands the logical output width for concatenated inputs.
            return epilogue.GetAccumulatorTensor({rows, cols, 0});
        } else if constexpr (ENABLE_GELU) {
            return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, EpilogueInputType>(0),
                                        MakeLayoutEpilogueInput{}(rows, cols));
        } else {
            const auto layoutC = MakeLayoutC{}(asc::te::get<MNK_M>(problemShape_), asc::te::get<MNK_N>(problemShape_));
            auto gmC = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(cPtr), layoutC);
            if constexpr (ENABLE_INPLACE_ADD || ENABLE_INPLACE_ADD_UB) {
                gmC.set_l2_cache_hint(asc::te::cache_mode::disable);
            }
            return gmC.slice(asc::te::make_coord(asc::te::get<MNK_M>(coord), asc::te::get<MNK_N>(coord)),
                             asc::te::make_shape(rows, cols));
        }
    }

    __aicore__ inline void ProcessSingleGroup(const Params& params, BlockScheduler& bs, const GroupCoord& groupCoord,
                                              uint32_t groupIdx, BlockEpilogue& epilogue,
                                              const bool useUbThisGroup = true)
    {
        const auto blockIdx = static_cast<int64_t>(GetCurrentBlockIdx());
        if (blockIdx >= bs.GetCoreNums()) {
            return;
        }
        const auto m = asc::te::get<MNK_M>(problemShape_);
        const auto n = asc::te::get<MNK_N>(problemShape_);
        const auto k = asc::te::get<MNK_K>(problemShape_);
        const auto outputN = n / N_BRANCHES;
        auto aOffset = asc::te::get<MNK_M>(groupCoord);
        // SwiGLU schedules N/2 output columns, but each expert still occupies K*N weight elements.
        auto bOffset = ENABLE_SWIGLU ? static_cast<int64_t>(groupIdx) * k * n : asc::te::get<MNK_N>(groupCoord);
        auto biasOffset = asc::te::get<MNK_K>(groupCoord);
        auto cOffset = asc::te::get<MNK_B>(groupCoord);
        auto aPtr = ResolveTensorAddr<AType>(params.gmmParams.singleX == 0 ? groupIdx : 0, params.mmParams.aGmAddr) +
                    aOffset;
        auto bPtr = ResolveTensorAddr<BType>(params.gmmParams.singleWeight == 0 ? groupIdx : 0,
                                             params.mmParams.bGmAddr) +
                    bOffset;
        __gm__ CType* cPtr = nullptr;
        if constexpr (ENABLE_SWIGLU) {
            if ASCEND_IS_AIV {
                epilogue.UpdateNextProblem(typename BlockEpilogue::ProblemShape{m, outputN, k});
                epilogue.UpdateGlobalAddr({cOffset, 0});
            }
        } else if constexpr (!ENABLE_GELU) {
            cPtr = ResolveTensorAddr<CType>(params.gmmParams.singleY == 0 ? groupIdx : 0, params.mmParams.cGmAddr) +
                   cOffset;
        }

        __gm__ BiasType* biasPtr = nullptr;
        if (params.gmmParams.hasBias != 0) {
            biasPtr = ResolveTensorAddr<BiasType>(params.gmmParams.singleWeight == 0 ? groupIdx : 0,
                                                  params.mmParams.biasGmAddr) +
                      biasOffset;
        }

        auto layoutA = MakeLayoutA{}(m, k);
        auto layoutB = MakeLayoutB{}(k, n);
        auto layoutBias = MakeLayoutBias{}(static_cast<int64_t>(1), n);
        auto gmA = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(aPtr), layoutA);
        auto gmB = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(bPtr), layoutB);
        auto gmBias = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(biasPtr), layoutBias);
        if constexpr (!ENABLE_SWIGLU) {
            SetWeightL2CacheHint(gmB, params, m);
        }
        for (int64_t taskIdx = bs.GetFirstBlockIdx(blockIdx); taskIdx < bs.GetBlockNums();
             taskIdx += AscendC::GetBlockNum()) {
            auto blockShape = bs.template GetBlockShape<TRANS_B, BType>(taskIdx);
            auto blockCoord = bs.GetBlockCoord(taskIdx);
            auto blockM = asc::te::get<MNK_M>(blockShape);
            auto blockN = asc::te::get<MNK_N>(blockShape);
            auto blockMOffset = asc::te::get<MNK_M>(blockCoord);
            auto blockNOffset = asc::te::get<MNK_N>(blockCoord);
            if (blockM <= 0 || blockN <= 0) {
                continue;
            }
            if constexpr (ENABLE_SWIGLU) {
                if ASCEND_IS_AIV {
                    Sync::WaitForCube<Sync::SYNC_MODE_INTRA, PIPE_V>(Sync::FIXPIPE_AIC_READY_FLAG_BASE);
                    epilogue(blockShape, {blockMOffset * outputN + blockNOffset, 0});
                    Sync::NotifyCube<Sync::SYNC_MODE_INTRA, FIXPIPE_ACK_PIPE>(Sync::FIXPIPE_AIV_ACK_FLAG_BASE);
                    continue;
                }
            }
            auto gmBlockA = gmA.slice(asc::te::make_coord(blockMOffset, static_cast<int64_t>(0)),
                                      asc::te::make_shape(blockM, k));
            auto gmBlockB = GetWeightBlock(gmB, k, blockN, blockNOffset, outputN);
            auto gmBlockBias = gmBias.slice(asc::te::make_coord(0L, blockNOffset), asc::te::make_shape(1L, blockN));
            if constexpr (ENABLE_SWIGLU) {
                auto output = GetOutputBlock(epilogue, cPtr, blockShape, blockCoord);
                BlockShape cubeShape{blockM, N_BRANCHES * blockN, k, 1};
                blockMmad_(gmBlockA, gmBlockB, gmBias, output, cubeShape);
            } else if constexpr (ENABLE_INPLACE_ADD_UB) {
                if (useUbThisGroup) {
                    // UB Add：Cube split-M Fixpipe to UB，AIV Add return GM。
                    const uint16_t slot = static_cast<uint16_t>(ubPanelCnt_ % ubSlotCnt_);
                    Gemm::Sync::WaitForVector<Gemm::Sync::SYNC_MODE_INTRA, PIPE_FIX>(
                        Gemm::Sync::FIXPIPE_AIV_ACK_FLAG_BASE + slot, Blaze::Gemm::MIX_CV_RATIO != 1U);
                    auto ubBlockC = epilogue.GetAccumulatorTensor({blockM, blockN, slot});
                    blockMmad_(gmBlockA, gmBlockB, gmBlockBias, ubBlockC, blockShape);
                    Gemm::Sync::NotifyVector<Gemm::Sync::SYNC_MODE_INTRA, PIPE_FIX>(
                        Gemm::Sync::FIXPIPE_AIC_READY_FLAG_BASE + slot, Blaze::Gemm::MIX_CV_RATIO != 1U);
                    ++ubPanelCnt_;
                } else {
                    auto output = GetOutputBlock(epilogue, cPtr, blockShape, blockCoord);
                    blockMmad_(gmBlockA, gmBlockB, gmBlockBias, output, blockShape);
                }
            } else {
                auto output = GetOutputBlock(epilogue, cPtr, blockShape, blockCoord);
                blockMmad_(gmBlockA, gmBlockB, gmBlockBias, output, blockShape);
            }
        }
    }

    template <typename GroupListTensor>
    __aicore__ inline void ProcessUbAddGroups(const Params& params, BlockScheduler& bs,
                                              const GroupListTensor& gmGroupList, BlockEpilogue& epilogue)
    {
        const uint64_t taskRatio = static_cast<uint64_t>(AscendC::GetTaskRation());
        if (taskRatio == 0) {
            return;
        }
        const auto aicIdx = static_cast<int64_t>(AscendC::GetBlockIdx()) / static_cast<int64_t>(taskRatio);
        for (uint32_t loopIdx = 0; loopIdx < params.gmmParams.groupNum; ++loopIdx) {
            auto splitValue = GetSplitValueFromGroupList(params, gmGroupList, loopIdx);
            auto groupCoord = PrepareGroup(params, bs, loopIdx, splitValue);
            auto m = asc::te::get<MNK_M>(problemShape_);
            auto n = asc::te::get<MNK_N>(problemShape_);
            auto k = asc::te::get<MNK_K>(problemShape_);
            if (m <= 0 || n <= 0 || k <= 0) {
                continue;
            }
            if (aicIdx >= bs.GetCoreNums()) {
                continue;
            }
            // 镜像 AIC 的逐组 K 门控：双侧同源谓词，同一决策（UB 容量已在 tiling 侧准入）。
            if (!IsUbAddGroupK(k)) {
                continue;
            }
            const int64_t firstTaskIdx = bs.GetFirstBlockIdx(aicIdx);
            if (firstTaskIdx >= bs.GetBlockNums()) {
                continue;
            }

            auto cPtr = ResolveTensorAddr<CType>(params.gmmParams.singleY == 0 ? loopIdx : 0, params.mmParams.cGmAddr) +
                        asc::te::get<MNK_B>(groupCoord);
            const auto layoutC = MakeLayoutC{}(m, n);
            auto gmC = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(cPtr), layoutC);
            if constexpr (ENABLE_INPLACE_ADD_UB) {
                gmC.set_l2_cache_hint(asc::te::cache_mode::disable);
            }
            for (int64_t taskIdx = firstTaskIdx; taskIdx < bs.GetBlockNums(); taskIdx += AscendC::GetBlockNum()) {
                auto blockShape = bs.template GetBlockShape<TRANS_B, BType>(taskIdx);
                auto blockCoord = bs.GetBlockCoord(taskIdx);
                auto blockM = asc::te::get<MNK_M>(blockShape);
                auto blockN = asc::te::get<MNK_N>(blockShape);
                auto blockMOffset = asc::te::get<MNK_M>(blockCoord);
                auto blockNOffset = asc::te::get<MNK_N>(blockCoord);
                if (blockM <= 0 || blockN <= 0) {
                    continue;
                }
                auto gmBlockC = gmC.slice(asc::te::make_coord(blockMOffset, blockNOffset),
                                          asc::te::make_shape(blockM, blockN));
                // Mirror the AIC panel counter (same admission + same task
                // sequence) so both sides derive the same slot for each panel.
                const uint16_t slot = static_cast<uint16_t>(ubPanelCnt_ % ubSlotCnt_);
                auto ubResult = epilogue.GetAccumulatorTensor({blockM, blockN, slot});
                epilogue(ubResult, gmBlockC, blockM, blockN, ubPanelCnt_);
                ++ubPanelCnt_;
            }
        }
    }

    BlockMmad blockMmad_;
    ProblemShape problemShape_{};
    // Cumulative offset used to resolve per-group sizes from cumulative groupList entries.
    int64_t preOffset_{0};
    // Panel counter for the UB-add path; AIC and AIV mirror it through the same
    // admission predicate and task sequence, so both derive the same result slot.
    uint64_t ubPanelCnt_{0};
    // Result-slot rotation count for the UB-add path (the passed-in epilogue
    // buffer value, floored at one), resolved once at Init.
    uint64_t ubSlotCnt_{1};
    uint64_t shapeBuf_[SHAPE_BUF_SIZE] = {0};
    int64_t baseN_{0};
};

} // namespace Kernel
} // namespace Gemm
} // namespace Blaze
