/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include "gtest/gtest.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"
#include "quant_grouped_matmul/quant_grouped_matmul_mx.h"
#include "qgmm_mx_test_utils.h"

namespace QgmmAlignedMxTest {
constexpr uint32_t GROUPS = 5;
constexpr uint32_t ROWS = 144;
constexpr uint32_t COLS = 256;
constexpr uint32_t DEPTH = 320;
constexpr uint32_t BASE_K = 128;
constexpr uint32_t HALF_N_THRESHOLD = 49;

// 保留真实的分组、调度和张量切片，只把 MMAD 替换为记录每个输出块的起点、形状和核号。
template <class Mmad>
struct RecordTiles : Mmad {
    template <class A, class B, class SA, class SB, class Bias, class C>
    __aicore__ inline void operator()(const A&, const B&, const SA&, const SB&, const Bias&, const C& c,
                                      const typename Mmad::BlockShape& shape)
    {
        auto* tile = c.data().get();
        tile[0] = static_cast<float>(asc::te::get<0>(shape));
        tile[1] = static_cast<float>(asc::te::get<1>(shape));
        tile[2] = static_cast<float>(asc::te::get<2>(shape));
        tile[3] = static_cast<float>(AscendC::GetBlockIdx() / AscendC::GetTaskRation());
    }
};

template <class T>
__global__ __aicore__ void RunAlignedMx(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR c, GM_ADDR groups)
{
    AscendC::InitSocState();
    if ASCEND_IS_AIV {
        return;
    }
    using Layout = asc::te::nd_ext_layout_ptn;
    using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using Policy = Blaze::Gemm::GroupedMatmulWithScaleMx<0>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, T, Layout, T, Layout, float, Layout, float, Layout>;
    static_assert(Mmad::SUPPORTS_PREALLOCATION);
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, RecordTiles<Mmad>,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty,
                                                      Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit>;
    typename Kernel::Params p{};
    p.problemShape = {ROWS, COLS, DEPTH, 0};
    p.mmadParams = {a, b, c, nullptr, scaleA, scaleB};
    p.groupListGmAddr = groups;
    auto& tiling = p.gmmParams;
    tiling.groupNum = GROUPS;
    tiling.m = ROWS;
    tiling.n = COLS;
    tiling.k = DEPTH;
    tiling.baseM = ROWS;
    tiling.baseN = COLS;
    tiling.baseK = BASE_K;
    tiling.kAL1 = BASE_K;
    tiling.kBL1 = BASE_K;
    tiling.scaleKAL1 = BASE_K;
    tiling.scaleKBL1 = BASE_K;
    tiling.dbL0C = 1;
    tiling.l1BufferStage = Blaze::Gemm::TRIPLE_BUFFER_COUNT;
    tiling.groupListType = 1;
    tiling.singleW = 1;
    tiling.minGroupMForHalfN = Mmad::IS_FP4_A ? HALF_N_THRESHOLD : 0U;
    Kernel kernel;
    kernel(p);
}

template <class T>
void CheckGroupedResult()
{
    // 第一个组占核 0，空组后 49 行的 FP4 组从核 1 回绕到核 0，下一组恢复原宽。
    constexpr std::array<int64_t, GROUPS> rows = {48, 0, 49, 31, 16};
    constexpr bool fp4 = std::is_same_v<T, fp4x2_e2m1_t>;
    constexpr uint32_t aBytes = ROWS * DEPTH / (fp4 ? 2U : 1U);
    constexpr uint32_t bBytes = GROUPS * COLS * DEPTH / (fp4 ? 2U : 1U);
    constexpr uint32_t scaleK = (DEPTH + 63U) / 64U * 2U;
    using QgmmMxTest::GmBuffer;
    GmBuffer a(aBytes), b(bBytes), sa(ROWS * scaleK), sb(GROUPS * COLS * scaleK);
    GmBuffer c(ROWS * COLS * sizeof(float)), gl(sizeof(rows));
    for (const auto* buffer : {&a, &b, &sa, &sb, &c, &gl}) {
        ASSERT_NE(buffer->Get(), nullptr);
    }
    auto* result = reinterpret_cast<float*>(c.Get());
    std::fill_n(result, ROWS * COLS, -1.0F);
    std::copy(rows.begin(), rows.end(), reinterpret_cast<int64_t*>(gl.Get()));
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    auto entry = RunAlignedMx<T>;
    ASSERT_TRUE(KERNEL_RUN_KF(entry, 2U, a.Get(), b.Get(), sa.Get(), sb.Get(), c.Get(), gl.Get()));
    const auto check = [result](uint32_t row, uint32_t col, uint32_t m, uint32_t n, uint32_t core) {
        const auto* tile = result + row * COLS + col;
        EXPECT_EQ(tile[0], m) << row << ", " << col;
        EXPECT_EQ(tile[1], n) << row << ", " << col;
        EXPECT_EQ(tile[2], DEPTH);
        EXPECT_EQ(tile[3], core);
    };
    check(0, 0, 48, COLS, 0);
    if constexpr (fp4) {
        check(48, 0, 49, COLS / 2, 1);
        check(48, COLS / 2, 49, COLS / 2, 0);
        check(97, 0, 31, COLS, 1);
        // 末组不满足组高门槛，仍可由独立的尾轮拆分使用空闲核。
        check(128, 0, 16, COLS / 2, 0);
        check(128, COLS / 2, 16, COLS / 2, 1);
    } else {
        check(48, 0, 49, COLS, 1);
        check(97, 0, 31, COLS, 0);
        check(128, 0, 16, COLS, 1);
    }
}

TEST(QgmmAlignedMxTest, Fp4HalfWidthAndRestore) { CheckGroupedResult<fp4x2_e2m1_t>(); }
TEST(QgmmAlignedMxTest, Fp8FullWidth) { CheckGroupedResult<fp8_e4m3fn_t>(); }
} // namespace QgmmAlignedMxTest
