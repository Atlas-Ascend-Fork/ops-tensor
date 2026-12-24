/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <gtest/gtest.h>
#include "kernel_operator.h"
#include "kernel_ut_runner.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "blaze/epilogue/block/block_epilogue_types.h"
#include "blaze/epilogue/tile/compute.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_grouped_matmul.h"
#include "blaze/gemm/utils/layout_utils.h"

namespace {
// The CPU PV stubs do not emulate MMAD results. Capture real weight slices and UB-to-GM copies instead.
struct Transfer {
    uintptr_t gmAddr;
    uint64_t rows;
    uint64_t cols;
    uintptr_t ubOffset;
};

struct Trace {
    // Two nonempty groups, up to two N tiles and two weight panels per tile.
    static constexpr uint32_t CAPACITY = 8;
    Transfer entries[CAPACITY]{};
    uint32_t count{0};
    bool initialized{false};

    void Record(const Transfer& transfer)
    {
        if (count < CAPACITY) {
            entries[count] = transfer;
        }
        ++count;
    }
};

thread_local Trace* g_swigluTrace = nullptr;
} // namespace

namespace asc::te {
template <typename Copy, typename Dst, typename Src>
inline void ObserveSwigluCopy(Copy&& op, Dst& dst, Src& src)
{
    if (g_swigluTrace != nullptr) {
        const auto base = make_mem_ptr<location::ub, half>(0);
        const auto offset = reinterpret_cast<uintptr_t>(src.data().get()) - reinterpret_cast<uintptr_t>(base.get());
        g_swigluTrace->Record({reinterpret_cast<uintptr_t>(dst.data().get()),
                               static_cast<uint64_t>(get_total_row_shape(src.layout())),
                               static_cast<uint64_t>(get_total_column_shape(src.layout())), offset});
    }
    copy(op, dst, src);
}
} // namespace asc::te

// As in the GELU UT, forward the original copy after observing only this epilogue.
#define copy ObserveSwigluCopy
#include "blaze/epilogue/block/block_epilogue_swiglu_mx_quant.h"
#undef copy
#include "blaze/gemm/kernel/kernel_universal.h"

namespace {
using Nd = asc::te::nd_ext_layout_ptn;
using Dn = asc::te::dn_ext_layout_ptn;
using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
constexpr int64_t M = 4;
constexpr int64_t K = 128;
constexpr uint32_t EXPERTS = 3;

struct Tile {
    int32_t n;
    uint32_t mL1;
    uint32_t nL1;
    uint32_t nL0{nL1};
    int32_t outputN{static_cast<int32_t>(nL1 / 2)};
    uint32_t epM{mL1};
    uint32_t epN{nL1};
    int32_t schedulerM{static_cast<int32_t>(mL1)};
};

// Forward the production slice to BlockMmad, including the actual right-branch starting column.
template <typename Tensor_>
struct ObservedWeight {
    Tensor_ weight;

    template <typename Coord, typename Shape>
    auto slice(const Coord& coord, const Shape& shape) const
    {
        auto panel = weight.slice(coord, shape);
        g_swigluTrace->Record({reinterpret_cast<uintptr_t>(panel.data().get()),
                               static_cast<uint64_t>(asc::te::get<0>(shape)),
                               static_cast<uint64_t>(asc::te::get<1>(shape)), 0});
        return panel;
    }
};

template <typename Base_>
struct ObservedBlock : Base_ {
    void Init(const typename Base_::Params& params)
    {
        g_swigluTrace->initialized = true;
        Base_::Init(params);
    }

    template <typename A, typename B, typename Bias, typename C, typename Shape>
    void operator()(A& a, B& b, Bias& bias, C& c, Shape& shape)
    {
        const auto weight = asc::te::get<0>(b);
        auto observed = AscendC::Std::make_tuple(ObservedWeight<decltype(weight)>{weight}, asc::te::get<1>(b),
                                                 asc::te::get<2>(b));
        Base_::operator()(a, observed, bias, c, shape);
    }
};

template <typename T, typename LayoutB, bool SplitM>
__global__ __aicore__ void RunGroupedSwiglu(GM_ADDR x, GM_ADDR weight, GM_ADDR groups, GM_ADDR y, uint32_t type,
                                            Tile tile, GM_ADDR traces)
{
    constexpr auto L0C_OUT_MODEL = SplitM ? Blaze::Gemm::ND_ALIG_1V2_FIXPIPE : Blaze::Gemm::ND_ALIG_1V1_FIXPIPE;
    using Policy = Blaze::Gemm::MatmulMultiBlockFixpipeOpti<L0C_OUT_MODEL, Blaze::Gemm::OP_TYPE_SWIGLU,
                                                            Blaze::Gemm::KernelGroupedMmadNoQuant>;
    using Block = Blaze::Gemm::Block::BlockMmad<Policy, T, Nd, T, LayoutB, T, Nd, float, Nd>;
    using Epilogue = Blaze::Epilogue::Block::BlockEpilogueSwigluMxQuant<T, float, void, true>;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Scheduler::ProblemShape, ObservedBlock<Block>, Epilogue,
                                                      Scheduler>;
    AscendC::InitSocState();
    // CPU debug allocates shared UB once per process. Keep MIX_MODE for its entire lifetime and
    // model 1:1 only in the forked workers, with AIV0 as the sole consumer of the single READY.
    const auto savedRatio = g_taskRation;
    if constexpr (!SplitM) {
        if ASCEND_IS_AIV {
            if (AscendC::GetSubBlockIdx() != 0) {
                return;
            }
        }
        g_taskRation = 1;
    }
    const typename Kernel::Params params{{M, tile.n, K, 1},
                                         {x, weight, nullptr, nullptr, groups, nullptr, 0U, tile.mL1, tile.nL1, K,
                                          tile.mL1, tile.nL0, 64U, Blaze::Gemm::DOUBLE_BUFFER_COUNT, 1U, SplitM, 1U},
                                         {y, nullptr, tile.epM, tile.epN, 0U, 2U, 7.0F, 1.702F, 1.0F},
                                         {tile.schedulerM, tile.outputN, 1, 1, 1, 1, 0, EXPERTS, M, true, true, true,
                                          Block::TRANS_B, false, sizeof(T), type},
                                         {EXPERTS, 0, type, 1, 1, 1, 0, 0}};
    Trace local{};
    g_swigluTrace = &local;
    Kernel kernel;
    kernel(params);
    g_swigluTrace = nullptr;
    g_taskRation = savedRatio;
    uint32_t index = 0;
    if ASCEND_IS_AIV {
        index = 1 + AscendC::GetSubBlockIdx();
    }
    reinterpret_cast<Trace*>(traces)[index] = local;
}

using Buffer = std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)>;

Buffer AllocateBuffer(size_t bytes) { return Buffer(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), AscendC::GmFree); }

void CheckWeights(const Trace& trace, const Tile& tile, uintptr_t weight, bool trans)
{
    const int32_t width = tile.n / 2;
    uint32_t i = 0;
    for (int64_t expert : {0, 2}) {
        const auto base = weight + expert * K * tile.n * sizeof(uint16_t);
        for (int32_t col = 0; col < width; col += tile.outputN) {
            const bool full = tile.outputN >= width;
            for (int32_t branch = 0; branch < (full ? 1 : 2); ++branch) {
                ASSERT_LT(i, Trace::CAPACITY);
                const auto& panel = trace.entries[i++];
                const auto offset = (col + branch * width) * (trans ? K : 1);
                EXPECT_EQ(panel.gmAddr, base + offset * sizeof(uint16_t));
                EXPECT_EQ(panel.rows, K);
                EXPECT_EQ(panel.cols, full ? tile.n : std::min(tile.outputN, width - col));
            }
        }
    }
    EXPECT_EQ(trace.count, i);
}

void CheckOutputs(const Trace* traces, const Tile& tile, uintptr_t y, bool splitM)
{
    constexpr uint64_t FIXED_OFFSET = 128 * 1024;
    const uint64_t inputBytes = static_cast<uint64_t>(tile.mL1) * tile.nL1 * sizeof(float);
    const auto ubOffset = splitM ? FIXED_OFFSET : std::max(FIXED_OFFSET, inputBytes);
    const int32_t width = tile.n / 2;
    for (uint32_t aiv = 0; aiv < 2; ++aiv) {
        const auto& trace = traces[aiv];
        uint32_t i = 0;
        // Group 0 writes row 0, group 1 is empty, group 2 writes rows 1 and 2. Row 3 is uncovered.
        for (int32_t row : {0, 1}) {
            if (aiv == 1 && (!splitM || row == 0)) {
                continue;
            }
            for (int32_t col = 0; col < width; col += tile.outputN) {
                ASSERT_LT(i, Trace::CAPACITY);
                const auto& out = trace.entries[i++];
                EXPECT_EQ(out.ubOffset, ubOffset);
                EXPECT_EQ(out.gmAddr, y + ((row + aiv) * width + col) * sizeof(uint16_t));
                EXPECT_EQ(out.rows, splitM ? 1 : row + 1);
                EXPECT_EQ(out.cols, std::min(tile.outputN, width - col));
            }
        }
        EXPECT_EQ(trace.count, i);
    }
}

class GroupedMatmulSwiglu : public testing::Test {
protected:
    void TearDown() override { AscendC::SetKernelMode(previousMode_); }

    template <typename T, typename LayoutB, bool SplitM>
    void Run(Tile tile, uint32_t type, bool valid = true)
    {
        SCOPED_TRACE(testing::Message() << "N=" << tile.n << ", mL1=" << tile.mL1 << ", nL1=" << tile.nL1);
        SCOPED_TRACE(testing::Message() << "scheduler=(" << tile.schedulerM << ", " << tile.outputN << "), epilogue=("
                                        << tile.epM << ", " << tile.epN << ")");
        auto x = AllocateBuffer(M * K * sizeof(T));
        auto w = AllocateBuffer(EXPERTS * K * tile.n * sizeof(T));
        auto groups = AllocateBuffer(EXPERTS * sizeof(int64_t));
        auto y = AllocateBuffer(M * (tile.n / 2) * sizeof(T));
        auto traces = AllocateBuffer(3 * sizeof(Trace));
        ASSERT_TRUE(x && w && groups && y && traces);
        std::fill_n(x.get(), M * K * sizeof(T), 0);
        std::fill_n(w.get(), EXPERTS * K * tile.n * sizeof(T), 0);
        std::fill_n(traces.get(), 3 * sizeof(Trace), 0);
        // Empty groups keep negative cases safe even if the early guard regresses.
        auto* list = reinterpret_cast<int64_t*>(groups.get());
        list[0] = valid ? 1 : 0;
        list[1] = valid && type == 0 ? 1 : 0;
        list[2] = valid ? (type == 0 ? 3 : 2) : 0;
        AscendC::SetKernelMode(KernelMode::MIX_MODE);
        auto fn = RunGroupedSwiglu<T, LayoutB, SplitM>;
        ASSERT_TRUE(KERNEL_RUN_KF(fn, 1, x.get(), w.get(), groups.get(), y.get(), type, tile, traces.get()));
        const auto* records = reinterpret_cast<const Trace*>(traces.get());
        ASSERT_EQ(records[0].initialized, valid);
        if (valid) {
            CheckWeights(records[0], tile, reinterpret_cast<uintptr_t>(w.get()), std::is_same_v<LayoutB, Dn>);
            CheckOutputs(records + 1, tile, reinterpret_cast<uintptr_t>(y.get()), SplitM);
        }
    }

private:
    KernelMode previousMode_{g_kernelMode};
};

TEST_F(GroupedMatmulSwiglu, FullWidthAndPartialCoverage)
{
    Run<bfloat16_t, Nd, true>({128, 16, 128}, 0);
    Run<half, Dn, true>({256, 16, 256}, 1);
    Run<bfloat16_t, Nd, true>({128, 16, 256}, 0);
}

TEST_F(GroupedMatmulSwiglu, PairedPanelsAndMaskedTail)
{
    // Single AIV: output starts at 192 KiB. Per branch, 128 columns followed by 64.
    Run<half, Nd, false>({384, 192, 256}, 1);
    Run<bfloat16_t, Dn, false>({384, 192, 256}, 0);
    // Keep logical N aligned to 128 while testing masked widths of 96 and 32 per branch.
    Run<half, Dn, true>({256, 16, 192}, 1);
    Run<bfloat16_t, Nd, true>({256, 16, 192}, 0);
}

TEST_F(GroupedMatmulSwiglu, RejectsInvalidPairWidthsBeforeHandshake)
{
    Run<bfloat16_t, Nd, true>({128, 16, 128, 64}, 1, false);
    Run<bfloat16_t, Nd, true>({128, 16, 128, 128, 32}, 1, false);
    Run<bfloat16_t, Nd, true>({128, 16, 0}, 1, false);
}

TEST_F(GroupedMatmulSwiglu, RejectsInvalidUbReservationBeforeHandshake)
{
    constexpr Tile VALID_TILE{256, 192, 256};
    auto tile = VALID_TILE;
    tile.epM = 0;
    tile.epN = 0;
    Run<half, Nd, false>(tile, 1, false);
    tile = VALID_TILE;
    tile.epM = 128;
    Run<half, Nd, false>(tile, 1, false);
    tile = VALID_TILE;
    tile.epN = tile.outputN;
    Run<half, Nd, false>(tile, 1, false);
    Run<bfloat16_t, Nd, true>(tile, 0, false);
    tile = VALID_TILE;
    tile.schedulerM = 256;
    Run<half, Nd, false>(tile, 1, false);
    Run<half, Nd, false>({256, 0, 256}, 1, false);
}
} // namespace
