/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*! \file test_quant_grouped_matmul_swiglu_quant.cpp
 *  \brief Integer SwiGLU composition, layout, expert scale addressing and zero-coverage checks.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <new>
#include <type_traits>

#include "gtest/gtest.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"

#include "blaze_kernel_stub.h"
#include "quant_grouped_matmul/quant_grouped_matmul_cpu_debug_stub.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/epilogue/block/block_epilogue_dequant_swiglu.h"
#include "blaze/epilogue/block/block_epilogue_per_token_quant.h"

#if defined(ASCENDC_CPU_DEBUG)
#undef half
#endif

namespace {
using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
using NdLayout = asc::te::nd_ext_layout_ptn;
using GmBuffer = std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)>;
} // namespace

namespace IntegerSwigluTest {
using Policy = Blaze::Gemm::MatmulWithScaleMix<Blaze::Gemm::NONE_FULL_LOAD_MODE, false, Blaze::Gemm::KernelGmmSwiGluMix,
                                               0>;
using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, int8_t, NdLayout, AscendC::Std::tuple<int8_t, uint64_t>,
                                           asc::te::nz_layout_ptn, int32_t, NdLayout, int32_t, NdLayout>;
using Epilogue = Blaze::Epilogue::Block::BlockEpilogueDequantSwiglu;
using Quant = Blaze::Epilogue::Block::BlockEpiloguePerTokenQuant;
using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, Mmad, AscendC::Std::tuple<Epilogue, Quant>, Scheduler>;

// One tile per active expert and two K groups per tile. Record the views selected by the kernel
// before forwarding to the normal epilogue (both AIVs must acknowledge each raw slot).
class RecordingEpilogue : public Epilogue {
public:
    struct Params : Epilogue::Params {
        GM_ADDR report;
    };

    __aicore__ inline void Init(const Params& params)
    {
        Epilogue::Init(params);
        report_ = reinterpret_cast<__gm__ uint64_t*>(params.report);
    }

    template <typename ScaleTensor>
    __aicore__ inline void operator()(const ScaleTensor& act, const ScaleTensor& gate, uint64_t row, uint64_t col,
                                      uint32_t rows, uint32_t cols, bool first, bool last, uint32_t slot)
    {
        if (asc_get_sub_block_id() == 0) {
            const uint32_t group = first ? 0 : 1;
            report_[4 * row + 2 * group] = reinterpret_cast<uint64_t>(act.data().get());
            report_[4 * row + 2 * group + 1] = reinterpret_cast<uint64_t>(gate.data().get());
        }
        Epilogue::operator()(act, gate, row, col, rows, cols, first, last, slot);
    }

private:
    __gm__ uint64_t* report_{nullptr};
};

// ListTensorDesc for three [2, 64] scale tensors. The first rank word also carries the tensor count.
struct ScaleList {
    uint64_t pointerOffset;
    uint64_t shapes[3][3];
    uint64_t pointers[3];
};

struct ScaleTestBuffers {
    alignas(32) int64_t groups[3]{1, 1, 2};
    alignas(32) uint8_t x[2 * 32];
    alignas(32) uint8_t weight[3 * 32 * 64 + 512];
    alignas(32) float tokenScale[2];
    alignas(32) float workspace[2 * 32];
    alignas(32) uint64_t report[2][4];
    alignas(32) uint64_t scales[3][2 * 64];
    alignas(32) ScaleList list{
        offsetof(ScaleList, pointers), {{(uint64_t{3} << 32) | 2, 2, 64}, {2, 2, 64}, {2, 2, 64}}, {}};
};

// The address assertions cover stage one. Stage two consumes only the completed FP32 workspace.
struct SkipOutputQuant {
    struct Params {};
    __aicore__ inline void Init(const Params&) {}
    __aicore__ inline void operator()(uint64_t, uint64_t) {}
};

__global__ __aicore__ void RunScaleAddressKernel(GM_ADDR storage, GM_ADDR weightScale, bool singleWeight)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using RecordingKernel = Blaze::Gemm::Kernel::GemmUniversal<
        ProblemShape, Mmad, AscendC::Std::tuple<RecordingEpilogue, SkipOutputQuant>, Scheduler>;
    auto* buffers = reinterpret_cast<__gm__ ScaleTestBuffers*>(storage);
    RecordingKernel::Params params{};
    params.problemShape = {2, 64, 32, 3};
    params.mmParams.aGmAddr = buffers->x;
    params.mmParams.bGmAddr = buffers->weight;
    params.mmParams.problemShape = {2, 32, 16, 1};
    params.mmParams.l0TileShape = {32, 32, 128, 1};
    params.mmParams.kAL1 = 32;
    params.mmParams.kBL1 = 32;
    params.mmParams.l1BufferNum = 2;
    params.mmParams.enableL0CPingPong = true;
    const auto workspace = reinterpret_cast<GM_ADDR>(buffers->workspace);
    params.epilogue1Params = {{reinterpret_cast<GM_ADDR>(buffers->tokenScale), workspace, 32, 32, 32},
                              reinterpret_cast<GM_ADDR>(buffers->report)};
    params.groupListGmAddr = reinterpret_cast<GM_ADDR>(buffers->groups);
    params.groupNum = 3;
    params.scaleGroups = 2;
    params.groupListType = 0;
    params.weightScaleGmAddr = weightScale;
    params.singleWeight = singleWeight;
    RecordingKernel kernel;
    kernel(params);
}

__global__ __aicore__ void CheckSlices(GM_ADDR x, GM_ADDR weight, uint32_t groupK, uint32_t scaleGroups, GM_ADDR report)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        const int64_t k = static_cast<int64_t>(scaleGroups) * groupK;
        const int64_t n = 192;
        auto xBase = reinterpret_cast<__gm__ int8_t*>(x);
        auto wBase = reinterpret_cast<__gm__ int8_t*>(weight);
        const auto a = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(xBase + 11 * k),
                                            Blaze::Gemm::MakeNDExtLayout<int8_t>(7, k, k));
        const auto b = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>(wBase + 2 * k * n),
            asc::te::make_frame_layout<asc::te::nz_layout_ptn, asc::te::layout_trait_default<int8_t>>(k, n));
        const auto aSlice = a.slice(asc::te::make_coord(int64_t{2}, int64_t{groupK}),
                                    asc::te::make_shape(int64_t{1}, int64_t{groupK}));
        const auto left = b.slice(asc::te::make_coord(int64_t{groupK}, int64_t{64}),
                                  asc::te::make_shape(int64_t{groupK}, int64_t{32}));
        const auto right = b.slice(asc::te::make_coord(int64_t{groupK}, int64_t{160}),
                                   asc::te::make_shape(int64_t{groupK}, int64_t{32}));
        Epilogue epilogue;
        epilogue.Init(Epilogue::Params{nullptr, nullptr, 96, 32, 64});
        const auto rawAct = epilogue.GetAccumulatorTensor({1, 32, 0});
        const auto rawGate = epilogue.GetAccumulatorTensor({1, 32, 1});
        const auto pongAct = epilogue.GetAccumulatorTensor({1, 32, 2});
        const auto pongGate = epilogue.GetAccumulatorTensor({1, 32, 3});
        auto result = reinterpret_cast<__gm__ uint64_t*>(report);
        result[0] = aSlice.data().get() - xBase;
        result[1] = left.data().get() - wBase;
        result[2] = right.data().get() - wBase;
        result[3] = rawGate.data().get() - rawAct.data().get();
        result[4] = pongAct.data().get() - rawAct.data().get();
        result[5] = pongGate.data().get() - rawAct.data().get();
    }
}

struct EmptyGroupBuffers {
    alignas(32) int64_t groups[3];
    alignas(32) float workspace[7 * 32];
    alignas(32) int8_t y[7 * 32];
    alignas(32) float yScale[7];
};

// Instantiate the real integer composition; an all-zero group list exercises the unconditional stage barrier
// without treating simulator PV stubs as an implementation of the Cube or VF arithmetic.
__global__ __aicore__ void RunEmptyKernel(GM_ADDR storage, uint8_t listType)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    auto* buffers = reinterpret_cast<__gm__ EmptyGroupBuffers*>(storage);
    const auto s = reinterpret_cast<GM_ADDR>(buffers->workspace);
    Kernel::Params params{};
    params.problemShape = ProblemShape{7, 64, 32, 3};
    params.mmParams.problemShape = ProblemShape{7, 32, 32, 1};
    params.mmParams.l0TileShape = ProblemShape{32, 64, 128, 1};
    params.mmParams.kAL1 = 32;
    params.mmParams.kBL1 = 32;
    params.mmParams.l1BufferNum = 2;
    params.mmParams.enableL0CPingPong = true;
    params.epilogue1Params = Epilogue::Params{nullptr, s, 32, 32, 64};
    params.epilogue2Params = Quant::Params{
        s, reinterpret_cast<GM_ADDR>(buffers->y), reinterpret_cast<GM_ADDR>(buffers->yScale), 32, 32, 32, 1};
    params.groupListGmAddr = reinterpret_cast<GM_ADDR>(buffers->groups);
    params.groupNum = 3;
    params.scaleGroups = 1;
    params.groupListType = listType;
    params.singleWeight = true;
    Kernel kernel;
    kernel(params);
}
} // namespace IntegerSwigluTest

TEST(QgmmSwigluIntegerTest, NativeAssemblyAndFullStrideSlices)
{
    static_assert(std::is_same_v<IntegerSwigluTest::Mmad::L0CType, int32_t>);
    static_assert(std::is_same_v<IntegerSwigluTest::Kernel::Epilogue1, IntegerSwigluTest::Epilogue>);
    static_assert(std::is_same_v<IntegerSwigluTest::Kernel::Epilogue2, IntegerSwigluTest::Quant>);
    struct SliceCase {
        uint32_t groupK;
        uint32_t scaleGroups;
    };
    constexpr SliceCase cases[] = {{32, 2},  {64, 2},  {96, 2},  {128, 2},  {160, 2}, {256, 2}, {544, 2},
                                   {2, 8},   {6, 8},   {14, 8},  {16, 2},   {16, 3},  {48, 2},  {80, 2},
                                   {144, 2}, {176, 3}, {1, 16},  {3, 16},   {5, 16},  {7, 16},  {15, 16},
                                   {19, 16}, {31, 16}, {33, 16}, {129, 16}, {257, 16}};
    GmBuffer report(static_cast<GM_ADDR>(AscendC::GmAlloc(6 * sizeof(uint64_t))), &AscendC::GmFree);
    ASSERT_NE(report.get(), nullptr);
    auto* result = reinterpret_cast<uint64_t*>(report.get());
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    for (const SliceCase tc : cases) {
        const uint64_t k = static_cast<uint64_t>(tc.scaleGroups) * tc.groupK;
        GmBuffer x(static_cast<GM_ADDR>(AscendC::GmAlloc(18 * k)), &AscendC::GmFree);
        GmBuffer weight(static_cast<GM_ADDR>(AscendC::GmAlloc(3 * k * 192)), &AscendC::GmFree);
        ASSERT_NE(x.get(), nullptr);
        ASSERT_NE(weight.get(), nullptr);
        std::fill_n(result, 6, uint64_t{0});
        ASSERT_TRUE(KERNEL_RUN_KF(IntegerSwigluTest::CheckSlices, 1, x.get(), weight.get(), tc.groupK, tc.scaleGroups,
                                  report.get()));
        EXPECT_EQ(result[0], 13 * k + tc.groupK);
        EXPECT_EQ(result[1], 2 * k * 192 + 2 * k * 32 + tc.groupK * 32);
        EXPECT_EQ(result[2], 2 * k * 192 + 5 * k * 32 + tc.groupK * 32);
        EXPECT_EQ(result[3], 16U * 64U);
        EXPECT_EQ(result[4], 2U * 16U * 64U);
        EXPECT_EQ(result[5], 3U * 16U * 64U);
    }
}

TEST(QgmmSwigluIntegerTest, ZeroCoveragePreservesAllOutputSentinels)
{
    using Buffers = IntegerSwigluTest::EmptyGroupBuffers;
    GmBuffer storage(static_cast<GM_ADDR>(AscendC::GmAlloc(sizeof(Buffers))), &AscendC::GmFree);
    ASSERT_NE(storage, nullptr);
    auto* buffers = new (storage.get()) Buffers{};
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    for (uint8_t listType : {uint8_t{0}, uint8_t{1}}) {
        std::fill_n(buffers->y, std::size(buffers->y), int8_t{85});
        std::fill_n(buffers->yScale, std::size(buffers->yScale), 123.0F);
        ASSERT_TRUE(KERNEL_RUN_KF(IntegerSwigluTest::RunEmptyKernel, 2, storage.get(), listType));
        for (auto value : buffers->y) {
            EXPECT_EQ(value, 85);
        }
        for (auto value : buffers->yScale) {
            EXPECT_FLOAT_EQ(value, 123.0F);
        }
    }
}

TEST(QgmmSwigluIntegerTest, ContiguousAndTensorListExpertScaleAddresses)
{
    using Buffers = IntegerSwigluTest::ScaleTestBuffers;
    GmBuffer storage(static_cast<GM_ADDR>(AscendC::GmAlloc(sizeof(Buffers))), &AscendC::GmFree);
    ASSERT_NE(storage, nullptr);
    auto* buffers = new (storage.get()) Buffers{};
    // Reverse the pointers so that ignoring the descriptor gives a different address for both active experts.
    for (size_t expert = 0; expert < 3; ++expert) {
        buffers->list.pointers[expert] = reinterpret_cast<uint64_t>(buffers->scales[2 - expert]);
    }

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    for (bool singleWeight : {true, false}) {
        SCOPED_TRACE(singleWeight);
        for (auto& row : buffers->report) {
            std::fill_n(row, 4, uint64_t{0});
        }
        auto scales = singleWeight ? reinterpret_cast<GM_ADDR>(buffers->scales) :
                                     reinterpret_cast<GM_ADDR>(&buffers->list);
        ASSERT_TRUE(KERNEL_RUN_KF(IntegerSwigluTest::RunScaleAddressKernel, 1, storage.get(), scales, singleWeight));
        for (size_t row = 0; row < 2; ++row) {
            const size_t expert = row == 0 ? 0 : 2;
            const auto* base = buffers->scales[singleWeight ? expert : 2 - expert];
            for (size_t slice = 0; slice < 4; ++slice) {
                EXPECT_EQ(buffers->report[row][slice], reinterpret_cast<uint64_t>(base + slice * 32))
                    << "expert=" << expert << " slice=" << slice;
            }
        }
    }
}
