/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License. You may obtain a copy of the
 * License at
 *
 * https://www.hiascend.com/software/ascend-cann-license
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the
 * License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
 * express or implied. See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * \file grouped_matmul_kernel_ut.h
 * \brief Non-quant grouped matmul kernel-UT wrapper (mirrors the shipped arch35 adapter shape).
 */
#pragma once

#include <cstdint>

#include "blaze_kernel_stub.h"
#include "kernel_operator.h"
#include "tensor_api/tensor.h"

#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/kernel/kernel_grouped_matmul.h"

#include "blaze/gemm/block/block_mmad_matmul_basic.h"
#include "blaze/gemm/block/block_mmad_matmul_fixpipe_opti.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"

// Include the GELU epilogue dependencies before redirecting its synchronization and copy calls.
#include "kernel_basic_intf.h"
#include "c_api/utils/sys_var.h"

#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/epilogue/tile/compute.h"
#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "blaze/gemm/utils/sync.h"

namespace GMMUT {
// Trace only GELU epilogue calls. The initial ACK and the final drain belong to GemmUniversal.
enum class GeluEvent : uint32_t { READY, V_NOTIFY, MTE3_WAIT, COPY, ACK, UNEXPECTED };

struct GeluTrace {
    static constexpr int32_t EXPECTED_V_MTE3_EVENT_ID = 1;
    static constexpr uint32_t TILE_COUNT = 2;
    static constexpr uint32_t EVENT_COUNT = TILE_COUNT * 5;
    GeluEvent events[EVENT_COUNT]{};
    uint32_t eventCount{};
    uint32_t copyCount{};
    struct Copy {
        uintptr_t ubOffset;
        uintptr_t gmAddr;
        int64_t rows;
        int64_t cols;
    } copies[TILE_COUNT]{};

    void Record(GeluEvent event)
    {
        if (eventCount < EVENT_COUNT) {
            events[eventCount] = event;
        }
        ++eventCount;
    }
};

inline thread_local GeluTrace* geluTrace = nullptr;
} // namespace GMMUT

namespace Blaze::Gemm::Sync {
template <uint16_t Mode, pipe_t Pipe>
inline void ObserveGeluReady(uint16_t id)
{
    if (GMMUT::geluTrace != nullptr) {
        const bool valid = Mode == SYNC_MODE_INTRA && Pipe == PIPE_V && id == FIXPIPE_AIC_READY_FLAG_BASE;
        GMMUT::geluTrace->Record(valid ? GMMUT::GeluEvent::READY : GMMUT::GeluEvent::UNEXPECTED);
    }
    WaitForCube<Mode, Pipe>(id);
}

template <uint16_t Mode, pipe_t Pipe>
inline void ObserveGeluAck(uint16_t id)
{
    if (GMMUT::geluTrace != nullptr) {
        const bool valid = Mode == SYNC_MODE_INTRA && Pipe == PIPE_MTE3 && id == FIXPIPE_AIV_ACK_FLAG_BASE;
        GMMUT::geluTrace->Record(valid ? GMMUT::GeluEvent::ACK : GMMUT::GeluEvent::UNEXPECTED);
    }
    NotifyCube<Mode, Pipe>(id);
}
} // namespace Blaze::Gemm::Sync

namespace AscendC {
template <HardEvent Event>
inline void ObserveGeluSetFlag(int32_t id)
{
    if (GMMUT::geluTrace != nullptr) {
        const bool valid = Event == HardEvent::V_MTE3 && id == GMMUT::GeluTrace::EXPECTED_V_MTE3_EVENT_ID;
        GMMUT::geluTrace->Record(valid ? GMMUT::GeluEvent::V_NOTIFY : GMMUT::GeluEvent::UNEXPECTED);
    }
    SetFlag<Event>(id);
}

template <HardEvent Event>
inline void ObserveGeluWaitFlag(int32_t id)
{
    if (GMMUT::geluTrace != nullptr) {
        const bool valid = Event == HardEvent::V_MTE3 && id == GMMUT::GeluTrace::EXPECTED_V_MTE3_EVENT_ID;
        GMMUT::geluTrace->Record(valid ? GMMUT::GeluEvent::MTE3_WAIT : GMMUT::GeluEvent::UNEXPECTED);
    }
    WaitFlag<Event>(id);
}
} // namespace AscendC

namespace asc::te {
template <typename Copy, typename Dst, typename Src>
inline void ObserveGeluCopy(Copy& op, Dst& dst, Src& src)
{
    if (auto* trace = GMMUT::geluTrace) {
        trace->Record(GMMUT::GeluEvent::COPY);
        if (trace->copyCount < GMMUT::GeluTrace::TILE_COUNT) {
            const auto base = make_mem_ptr<location::ub, half>(0);
            auto& entry = trace->copies[trace->copyCount];
            entry.ubOffset = reinterpret_cast<uintptr_t>(src.data().get()) - reinterpret_cast<uintptr_t>(base.get());
            entry.gmAddr = reinterpret_cast<uintptr_t>(dst.data().get());
            entry.rows = get_total_row_shape(src.layout());
            entry.cols = get_total_column_shape(src.layout());
        }
        ++trace->copyCount;
    }
    copy(op, dst, src);
}
} // namespace asc::te

// Redirect only this header, after its dependencies have been included. Each observer forwards the real call.
#define WaitForCube ObserveGeluReady
#define NotifyCube ObserveGeluAck
#define SetFlag ObserveGeluSetFlag
#define WaitFlag ObserveGeluWaitFlag
#define copy ObserveGeluCopy
#include "blaze/epilogue/block/block_epilogue_gelu_fixpipe.h"
#undef copy
#undef WaitFlag
#undef SetFlag
#undef NotifyCube
#undef WaitForCube

namespace GMMUT {
#pragma pack(push, 8)
struct GmmTilingData {
    uint32_t groupNum;
    int32_t groupType;
    uint32_t groupListType;
    uint64_t singleX;
    uint64_t singleWeight;
    uint64_t singleY;
    uint32_t hasBias;
    uint32_t weightNoL2Cache;
    uint64_t mTailCnt;
    uint64_t nTailCnt;
    int64_t m;
    int64_t n;
    int64_t k;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t stepKa;
    uint32_t stepKb;
    uint16_t dbL0C;
};
#pragma pack(pop)

template <typename AType, typename BType, typename CType, typename BiasType,
          typename LayoutA = AscendC::Te::NDExtLayoutPtn, typename LayoutB = AscendC::Te::NDExtLayoutPtn,
          Blaze::Gemm::MatmulOutputMode OutputMode = Blaze::Gemm::MatmulOutputMode::OVERWRITE>
__aicore__ inline void RunGmm(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR groupList, GM_ADDR c, GM_ADDR tilingAddr)
{
    const auto& t = *reinterpret_cast<const GmmTilingData*>(tilingAddr);
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<0, 0, Blaze::Gemm::KernelGroupedMmadNoQuant, 0,
                                                              OutputMode>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC,
                                                    BiasType, LayoutBias>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename Kernel::Params;

    const uint64_t baseM = static_cast<uint64_t>(t.baseM);
    const uint64_t baseN = static_cast<uint64_t>(t.baseN);
    const uint64_t baseK = static_cast<uint64_t>(t.baseK);
    const uint64_t sharedKStep = Blaze::Gemm::Min(static_cast<uint64_t>(t.stepKa), static_cast<uint64_t>(t.stepKb));
    const uint64_t kL1 = baseK * Blaze::Gemm::Max(sharedKStep, static_cast<uint64_t>(1));

    typename Kernel::GMMTiling gmmParams{t.groupNum,     t.groupType, t.groupListType, t.singleX,
                                         t.singleWeight, t.singleY,   t.hasBias,       t.weightNoL2Cache};
    constexpr uint32_t nTailAlign = BlockMmad::WEIGHT_NZ_FORMAT ?
                                        static_cast<uint32_t>(AscendC::Te::C0_ELEMENT<BType>) :
                                        1U;
    typename BlockScheduler::Params schedulerParams{static_cast<int32_t>(baseM),
                                                    static_cast<int32_t>(baseN),
                                                    t.mTailCnt,
                                                    t.nTailCnt,
                                                    1U, // mTailAlign
                                                    nTailAlign,
                                                    t.groupType,
                                                    t.groupNum,
                                                    t.m,
                                                    t.singleX == 1,
                                                    t.singleWeight == 1,
                                                    t.singleY == 1,
                                                    BlockMmad::TRANS_B,
                                                    BlockMmad::WEIGHT_NZ_FORMAT,
                                                    static_cast<uint32_t>(sizeof(BType)),
                                                    t.groupListType};
    typename BlockMmad::Params mmParams{a,         b,       c,   t.hasBias == 0 ? nullptr : bias,
                                        groupList,
                                        nullptr, // workspaceGmAddr
                                        baseM,     baseN,   kL1, t.baseM,
                                        t.baseN,   t.baseK,
                                        2U,                  // l1Stages
                                        t.dbL0C,   nullptr}; // scaleGmAddr
    ProblemShape problemShape{t.m, t.n, t.k, 1};
    Params params{problemShape, mmParams, {}, schedulerParams, gmmParams};
    Kernel kernel;
    kernel(params);
}
} // namespace GMMUT

template <typename AType, typename BType, typename CType, typename BiasType,
          typename LayoutA = AscendC::Te::NDExtLayoutPtn, typename LayoutB = AscendC::Te::NDExtLayoutPtn,
          Blaze::Gemm::MatmulOutputMode OutputMode = Blaze::Gemm::MatmulOutputMode::OVERWRITE>
__global__ __aicore__ void gmm_kernel_entry(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR groupList, GM_ADDR c,
                                            GM_ADDR tiling)
{
    GMMUT::RunGmm<AType, BType, CType, BiasType, LayoutA, LayoutB, OutputMode>(a, b, bias, groupList, c, tiling);
}

namespace GMMUT {
template <bool SplitM_>
__aicore__ inline void RunGelu(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y, const GmmTilingData& t,
                               int32_t taskN)
{
    using Layout = asc::te::nd_ext_layout_ptn;
    using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    constexpr auto MODEL = SplitM_ ? Blaze::Gemm::ND_ALIG_1V2_FIXPIPE : Blaze::Gemm::ND_ALIG_1V1_FIXPIPE;
    using Policy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<MODEL, Blaze::Gemm::OP_TYPE_GELU,
                                                            Blaze::Gemm::KernelGroupedMmadNoQuant>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, half, Layout, half, Layout, half, Layout, float, Layout>;
    using Epilogue = Blaze::Epilogue::Block::BlockEpilogueGeluFixpipe<half, float>;
    using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Mmad, Epilogue, Scheduler>;

    typename Kernel::GMMTiling groups{t.groupNum, t.groupType, t.groupListType, t.singleX, t.singleWeight, t.singleY};
    Scheduler::Params scheduler{static_cast<int32_t>(t.baseM),
                                taskN,
                                t.mTailCnt,
                                t.nTailCnt,
                                1U,
                                1U,
                                t.groupType,
                                t.groupNum,
                                t.m,
                                true,
                                true,
                                true,
                                false,
                                false,
                                sizeof(half),
                                t.groupListType};
    typename Mmad::Params mm{x,       weight,  y,       nullptr, groupList, nullptr, static_cast<uint64_t>(t.k),
                             t.baseM, t.baseN, t.baseK, t.baseM, t.baseN,   t.baseK};
    mm.l1Stages = 2U;
    mm.splitM = SplitM_;
    mm.ubDB = Epilogue::UB_BUFFER_DEPTH;
    mm.ubPitchGran = Epilogue::ROW_PITCH_GRANULARITY;
    Shape shape{static_cast<int64_t>(t.m), static_cast<int64_t>(t.n), static_cast<int64_t>(t.k), 1L};
    typename Kernel::Params params{shape, mm, {}, scheduler, groups};
    Kernel kernel;
    kernel(params);
}
} // namespace GMMUT

template <bool SplitM_>
__global__ __aicore__ void GmmGeluKernelEntry(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y, GM_ADDR tiling)
{
    const auto& t = *reinterpret_cast<const __gm__ GMMUT::GmmTilingData*>(tiling);
    GMMUT::RunGelu<SplitM_>(x, weight, groupList, y, t, static_cast<int32_t>(t.baseN));
}

__global__ __aicore__ inline void GmmGeluTraceKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR groupList, GM_ADDR y,
                                                     GM_ADDR tiling, GM_ADDR trace)
{
    GMMUT::GeluTrace local{};
    if ASCEND_IS_AIV {
        GMMUT::geluTrace = &local;
    }
    // One scheduler task spans both Fixpipe tiles so the same epilogue call must perform two handshakes.
    const auto& t = *reinterpret_cast<const __gm__ GMMUT::GmmTilingData*>(tiling);
    GMMUT::RunGelu<false>(x, weight, groupList, y, t, static_cast<int32_t>(t.n));
    if ASCEND_IS_AIV {
        GMMUT::geluTrace = nullptr;
        reinterpret_cast<GMMUT::GeluTrace*>(trace)[AscendC::GetSubBlockIdx()] = local;
    }
}
