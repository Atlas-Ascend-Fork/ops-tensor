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
#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include "blaze_kernel_stub.h"
#include "kernel_operator.h"
#include "kernel_ut_runner.h"
#include "blaze/gemm/kernel/kernel_universal.h"

namespace {
template <class AType_, class BType_, bool TransB_, bool HasOffset_>
void CheckAntiquantConfig()
{
    using Nd = asc::te::nd_ext_layout_ptn;
    using WeightLayout = AscendC::Std::conditional_t<TransB_, Nd, asc::te::dn_ext_layout_ptn>;
    constexpr uint64_t AIV_COUNT = 1;
    constexpr uint32_t UB_BUFFER_COUNT = 2;
    // Shared Policy compatibility argument; GMM UB geometry comes from GroupedWeightAntiquantConfig.
    constexpr uint32_t POLICY_UB_INNER_BYTES = 256;
    using Policy = Blaze::Gemm::MatmulWithWeightAntiquant<AIV_COUNT, POLICY_UB_INNER_BYTES, UB_BUFFER_COUNT,
                                                          Blaze::Gemm::QuantMode::PERCHANNEL_MODE, HasOffset_,
                                                          Blaze::Gemm::KernelWqgmmMixAntiquant>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, AType_, Nd, AscendC::Std::tuple<BType_, AType_>,
                                               AscendC::Std::tuple<WeightLayout, Nd>, AType_, Nd, AType_, Nd>;
    using Config = Blaze::Gemm::Kernel::GroupedWeightAntiquantConfig<Mmad>;
    using Views = typename Config::ParameterViews;
    EXPECT_EQ(Policy::AIV_NUM, 1U);
    EXPECT_EQ(Config::INPUT_BYTES, 65536U);
    EXPECT_EQ(Config::SCALE_BYTES, 512U);
    EXPECT_EQ(Config::OFFSET_BYTES, 512U);
    EXPECT_EQ(Config::INPUT_SLOT_BYTES, 66560U);
    EXPECT_EQ(Config::OUTPUT_SLOT_BYTES, 66048U);
    EXPECT_EQ(Config::OUTPUT_BASE, 133120U);
    const uint64_t ubBytes = Config::OUTPUT_BASE + Policy::UB_MTE2_BUFFER_NUM * Config::OUTPUT_SLOT_BYTES;
    EXPECT_EQ(ubBytes, 265216U);
    // SDK capacity for the UT compilation target; CPU debug does not query an attached device.
    const uint64_t availableUbBytes = AscendC::GetUBSizeInBytes();
    ASSERT_GT(availableUbBytes, 0U) << "UB capacity is unavailable for " << UT_SOC_VERSION;
    EXPECT_LE(ubBytes, availableUbBytes) << "Weight antiquant buffers exceed UB capacity for " << UT_SOC_VERSION;
    EXPECT_EQ(Config::INPUT_INNER_SIZE, 256U);
    EXPECT_EQ(Config::VF_K, TransB_ ? 256 : 128);
    EXPECT_EQ(Config::VF_N, TransB_ ? 128 : 256);
    if constexpr (TransB_) {
        EXPECT_EQ(Config::GetGroupBaseM(892, 256), 224);
        EXPECT_EQ(Config::GetGroupBaseM(892, 240), 224);
        EXPECT_EQ(Config::GetGroupBaseM(257, 256), 144);
        EXPECT_EQ(Config::GetGroupBaseM(241, 240), 128);
        EXPECT_EQ(Config::GetGroupBaseM(42, 256), 256);
        EXPECT_EQ(Config::GetGroupBaseM(1024, 256), 256);
    }

    auto weight = Config::MakeWeightLayout(4L, 529L, 273L);
    EXPECT_EQ(int64_t(weight(asc::te::make_coord(3L, asc::te::make_coord(528L, 272L)))),
              3L * 529 * 273 + (TransB_ ? 272L * 529 + 528 : 528L * 273 + 272));
    auto input = Config::MakeInputLayout();
    EXPECT_EQ(int64_t(input(asc::te::make_coord(1L, 2L))), TransB_ ? 513 : 258);
    auto output = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, AType_>(uint64_t{0}),
                                       Config::MakeOutputLayout());
    auto tail = output.slice(asc::te::make_coord(0L, 0L), asc::te::make_shape(17L, 19L));
    EXPECT_EQ(int64_t(tail.layout()(asc::te::make_coord(16L, 16L))), 129 * 16 + 16 * 16);
    EXPECT_EQ(asc::te::size<0>(tail.layout()), TransB_ ? 32 : 17);
    EXPECT_EQ(asc::te::size<1>(tail.layout()), TransB_ ? 19 : 32);

    AType_ paramStorage[4 * 273]{};
    auto params = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ AType_*>(paramStorage)),
        Views::MakeGmLayout(4L, 529L, 273L));
    auto task = Views::SelectTask(params, 3L, 256L, 529L, 17L);
    auto segment = Views::SelectInput(task, 512L, 17L, 17L);
    EXPECT_EQ(asc::te::size<0>(segment.layout()), 1);
    EXPECT_EQ(asc::te::size<1>(segment.layout()), 17);
    EXPECT_EQ(int64_t(segment.layout()(asc::te::make_coord(0L, 16L))), 16);
    auto paramUb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, AType_>(uint64_t{0}),
                                        Views::MakeUbLayout(Config::INPUT_N));
    auto paramTile = Views::SelectTile(paramUb, TransB_ ? 0L : 128L, TransB_ ? 128L : 0L, Config::VF_K, Config::VF_N);
    EXPECT_EQ(asc::te::size<0>(paramTile.layout()), 1);
    EXPECT_EQ(asc::te::size<1>(paramTile.layout()), Config::VF_N);
}

template <class AType_, class BType_, bool HasOffset_ = false>
void CheckBothOrientations()
{
    CheckAntiquantConfig<AType_, BType_, false, HasOffset_>();
    CheckAntiquantConfig<AType_, BType_, true, HasOffset_>();
}

TEST(GroupedWeightAntiquantConfig, StorageLayoutsParametersAndBudget)
{
    CheckBothOrientations<half, int8_t>();
    CheckBothOrientations<half, int8_t, true>();
    CheckBothOrientations<bfloat16_t, int8_t>();
    CheckBothOrientations<bfloat16_t, int8_t, true>();
    CheckBothOrientations<half, float8_e4m3_t>();
    CheckBothOrientations<bfloat16_t, float8_e4m3_t>();
    CheckBothOrientations<half, float8_e5m2_t>();
    CheckBothOrientations<bfloat16_t, float8_e5m2_t>();
    CheckBothOrientations<half, hifloat8_t>();
    CheckBothOrientations<bfloat16_t, hifloat8_t>();
}
template <class AType_, bool TransB_>
void CheckPackedInt4Config()
{
    using Nd = asc::te::nd_ext_layout_ptn;
    using WLayout = AscendC::Std::conditional_t<TransB_, Nd, asc::te::dn_ext_layout_ptn>;
    using Policy = Blaze::Gemm::MatmulWithWeightAntiquant<1, 256, 2, Blaze::Gemm::QuantMode::PERCHANNEL_MODE, true,
                                                          Blaze::Gemm::KernelWqgmmMixAntiquant>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, AType_, Nd, AscendC::Std::tuple<int4b_t, AType_>,
                                               AscendC::Std::tuple<WLayout, Nd>, AType_, Nd, AType_, Nd>;
    using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<typename Scheduler::ProblemShape, Mmad,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty, Scheduler>;
    const typename Kernel::Params params{};
    EXPECT_TRUE(params.singleTensor);
    using Config = Blaze::Gemm::Kernel::GroupedWeightAntiquantConfig<Mmad>;
    EXPECT_EQ(Config::INPUT_BYTES, 32768U);
    EXPECT_EQ(Config::OUTPUT_BASE + 2 * Config::OUTPUT_SLOT_BYTES, 199680U);
    EXPECT_EQ(Config::INPUT_INNER_SIZE, 128U);
    if constexpr (TransB_) {
        EXPECT_EQ(Config::VF_N, 128);
        EXPECT_EQ(Config::K_DIVISOR, 2);
        EXPECT_EQ(Config::N_DIVISOR, 1);
        EXPECT_EQ(Config::GetGroupBaseM(892, 256), 224);
        EXPECT_EQ(Config::GetGroupBaseM(241, 240), 128);
    }
    uint8_t bytes[3 * 530 * 274 / 2]{};
    auto w = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(bytes),
                                  Config::MakeWeightLayout(3L, 530L, 274L));
    auto group = asc::te::squeeze<0>(
        w.slice(asc::te::make_coord(2L, asc::te::make_coord(0L, 0L)),
                asc::te::make_shape(1L, asc::te::make_shape(530L / Config::K_DIVISOR, 274L / Config::N_DIVISOR))));
    EXPECT_EQ(group.data().get() - w.data().get(), 2 * 530 * 274 / 2);
    if constexpr (TransB_) {
        auto second = group.slice(asc::te::make_coord(0L, 128L), asc::te::make_shape(530L / 2, 128L));
        EXPECT_EQ(second.data().get() - group.data().get(), 128 * 530 / 2);
    }
    auto tile = group.slice(asc::te::make_coord(256L / Config::K_DIVISOR, 256L / Config::N_DIVISOR),
                            asc::te::make_shape(18L / Config::K_DIVISOR, 18L / Config::N_DIVISOR));
    EXPECT_EQ(tile.data().get() - group.data().get(), TransB_ ? 256 * 530 / 2 + 128 : 256 * 274 / 2 + 128);
    auto in = Config::MakeInputLayout();
    EXPECT_EQ(int64_t(in(asc::te::make_coord(1L, 2L))), TransB_ ? 257 : 130);
}

TEST(GroupedWeightAntiquantConfig, PackedInt4BytesAndExpertTailOffsets)
{
    CheckPackedInt4Config<half, false>();
    CheckPackedInt4Config<half, true>();
    CheckPackedInt4Config<bfloat16_t, false>();
    CheckPackedInt4Config<bfloat16_t, true>();
}

TEST(GroupedWeightAntiquantConfig, MultiTensorRejectsNonMatrixRank)
{
    using Nd = asc::te::nd_ext_layout_ptn;
    using Policy = Blaze::Gemm::MatmulWithWeightAntiquant<1, 256, 2, Blaze::Gemm::QuantMode::PERCHANNEL_MODE, false,
                                                          Blaze::Gemm::KernelWqgmmMixAntiquant>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, half, Nd, AscendC::Std::tuple<int8_t, half>,
                                               AscendC::Std::tuple<asc::te::dn_ext_layout_ptn, Nd>, half, Nd, half, Nd>;
    using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<typename Scheduler::ProblemShape, Mmad,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty, Scheduler>;
    typename Kernel::Params params{};
    params.singleTensor = false;
    params.groupNum = 1;
    params.mmParams.kSize = 64;
    params.mmParams.l1TileShape = {16, 16, 64, 64};
    params.mmParams.l0TileShape = {16, 16, 16};
    params.schedulerParams = {16, 16};
    half input{};
    half output[16];
    std::fill_n(output, 16, static_cast<half>(7));
    const auto makeList = [](uint64_t rank, void* data) {
        std::vector<uint64_t> list(rank + 3, 1);
        list[0] = (rank + 2) * sizeof(uint64_t);
        list[1] = (1UL << 32) | rank;
        list.back() = reinterpret_cast<uint64_t>(data);
        return list;
    };
    // Complete SDK descriptors cover supported ranks up to eight; non-matrix ranks must skip the group.
    for (uint64_t rank : {1UL, 3UL, 4UL, 5UL, 6UL, 7UL, 8UL}) {
        auto xList = makeList(rank, &input);
        auto yList = makeList(2, output);
        params.x = reinterpret_cast<GM_ADDR>(xList.data());
        params.y = reinterpret_cast<GM_ADDR>(yList.data());
        Kernel{}(params);
        xList = makeList(2, &input);
        yList = makeList(rank, output);
        params.x = reinterpret_cast<GM_ADDR>(xList.data());
        params.y = reinterpret_cast<GM_ADDR>(yList.data());
        Kernel{}(params);
    }
    for (auto value : output) {
        EXPECT_EQ(static_cast<float>(value), 7.0F);
    }
}

TEST(GroupedWeightAntiquantConfig, MultiTensorInvalidShapeSkipsOutputAndWeightAccess)
{
    using Nd = asc::te::nd_ext_layout_ptn;
    using Policy = Blaze::Gemm::MatmulWithWeightAntiquant<1, 256, 2, Blaze::Gemm::QuantMode::PERCHANNEL_MODE, false,
                                                          Blaze::Gemm::KernelWqgmmMixAntiquant>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, half, Nd, AscendC::Std::tuple<int8_t, half>,
                                               AscendC::Std::tuple<asc::te::dn_ext_layout_ptn, Nd>, half, Nd, half, Nd>;
    using Scheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<typename Scheduler::ProblemShape, Mmad,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty, Scheduler>;
    constexpr uint32_t MATRIX_RANK = 2;
    constexpr uint32_t COUNT_SHIFT = 32;
    constexpr uint64_t POINTER_OFFSET = (1 + 1 + MATRIX_RANK) * sizeof(uint64_t);
    half input{};
    half output[16];
    for (auto& value : output) {
        value = static_cast<half>(7);
    }
    uint64_t xList[]{POINTER_OFFSET, (1UL << COUNT_SHIFT) | MATRIX_RANK, 1, 0, reinterpret_cast<uint64_t>(&input)};
    uint64_t yList[]{POINTER_OFFSET, (1UL << COUNT_SHIFT) | MATRIX_RANK, 1, 16, reinterpret_cast<uint64_t>(output)};
    typename Kernel::Params params{};
    params.singleTensor = false;
    params.groupNum = 1;
    params.x = reinterpret_cast<GM_ADDR>(xList);
    params.y = reinterpret_cast<GM_ADDR>(yList);
    params.mmParams.kSize = 64;
    params.mmParams.l1TileShape = {16, 16, 64, 64};
    params.mmParams.l0TileShape = {16, 16, 16};
    params.schedulerParams = {16, 16};
    // Weight/scale/groupList are absent. K=0 must skip the group before consulting them.
    Kernel{}(params);
    for (auto value : output) {
        EXPECT_EQ(static_cast<float>(value), 7.0F);
    }
    // K is now valid, but x.M > y.M must still skip the group without accessing weight or output.
    xList[2] = 2;
    xList[3] = 64;
    Kernel{}(params);
    // Check the reverse mismatch as well.
    xList[2] = 1;
    yList[2] = 2;
    Kernel{}(params);
    for (auto value : output) {
        EXPECT_EQ(static_cast<float>(value), 7.0F);
    }
}
// Keep the result in shared GM so that the parent can check the CPU-debug kernel output.
template <bool TransB>
__global__ __aicore__ void PackedTileKernel(GM_ADDR result)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    AscendC::InitSocState();
    if ASCEND_IS_AIV {
        using namespace Blaze::Gemm;
        using Config = Tile::AntiquantTileConfig<TransB, Tile::ANTIQUANT_DEFAULT_OUTER_SIZE, QuantMode::PERCHANNEL_MODE,
                                                 int4b_t>;
        constexpr int INNER_WIDTH = Config::INNER_SIZE;
        constexpr int PACKED_ROW_BYTES = Config::PACKED_INNER_BYTES;
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> inputBuf, scaleBuf, outputBuf;
        // Leave a third row as a guard: the old unpacked pitch reads it instead of the second row.
        pipe.InitBuffer(inputBuf, 3 * PACKED_ROW_BYTES);
        pipe.InitBuffer(scaleBuf, INNER_WIDTH * sizeof(half));
        pipe.InitBuffer(outputBuf, Config::OUTPUT_GROUP_PITCH * (INNER_WIDTH / BLOCK_CUBE) * sizeof(half));
        auto input = inputBuf.Get<uint8_t>();
        auto scale = scaleBuf.Get<half>();
        auto output = outputBuf.Get<half>();
        for (int i = 0; i < PACKED_ROW_BYTES; ++i) {
            input.SetValue(i, 0x2f);
            input.SetValue(PACKED_ROW_BYTES + i, 0xd4);
            input.SetValue(2 * PACKED_ROW_BYTES + i, 0);
        }
        for (int i = 0; i < INNER_WIDTH; ++i) {
            scale.SetValue(i, static_cast<half>(1));
        }
        using Pattern = AscendC::Std::conditional_t<TransB, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
        auto src = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub>(reinterpret_cast<__ubuf__ uint8_t*>(input.GetPhyAddr())),
            asc::te::make_frame_layout<Pattern>(TransB ? PACKED_ROW_BYTES : 2, TransB ? 2 : PACKED_ROW_BYTES));
        auto params = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub>(reinterpret_cast<__ubuf__ half*>(scale.GetPhyAddr())),
            asc::te::make_layout(asc::te::make_shape(INNER_WIDTH)));
        using Layout = AscendC::Std::conditional_t<TransB, ZnRowPaddingUBLayout<half>, NzColPaddingUBLayout<half>>;
        auto dst = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::ub>(reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr())),
            Layout{}(Config::TILE_K, Config::TILE_N, Config::OUTPUT_GROUP_PITCH));
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        Tile::Antiquant<QuantMode::PERCHANNEL_MODE, half, int4b_t, TransB, false>{}(dst, src, params, params, 2);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (int row = 0; row < 2; ++row) {
            for (int i = 0; i < INNER_WIDTH; ++i) {
                auto idx = dst.layout()(asc::te::make_coord(TransB ? i : row, TransB ? row : i));
                reinterpret_cast<__gm__ half*>(result)[row * INNER_WIDTH + i] = output.GetValue(idx);
            }
        }
    }
}

template <bool TransB>
void CheckPackedTile()
{
    constexpr size_t INNER_WIDTH = Blaze::Gemm::Tile::AntiquantTileConfig<
        TransB, Blaze::Gemm::Tile::ANTIQUANT_DEFAULT_OUTER_SIZE, Blaze::Gemm::QuantMode::PERCHANNEL_MODE,
        int4b_t>::INNER_SIZE;
    auto release = [](half* p) { AscendC::GmFree(reinterpret_cast<GM_ADDR>(p)); };
    std::unique_ptr<half, decltype(release)> output(
        reinterpret_cast<half*>(AscendC::GmAlloc(2 * INNER_WIDTH * sizeof(half))), release);
    ASSERT_NE(output.get(), nullptr);
    std::fill_n(output.get(), 2 * INNER_WIDTH, static_cast<half>(0));
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ASSERT_TRUE(KERNEL_RUN_KF(PackedTileKernel<TransB>, 1, reinterpret_cast<GM_ADDR>(output.get())));
    const int expected[2][2] = {{-1, 2}, {4, -3}};
    for (size_t i = 0; i < 2 * INNER_WIDTH; ++i) {
        ASSERT_EQ(static_cast<float>(output.get()[i]), expected[i / INNER_WIDTH][i % 2]) << i;
    }
}

TEST(GroupedWeightAntiquantConfig, PackedInt4DefaultPitch)
{
    CheckPackedTile<false>();
    CheckPackedTile<true>();
}

__global__ __aicore__ void TwoGroupKernel(GM_ADDR x, GM_ADDR w, GM_ADDR scale, GM_ADDR y)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    AscendC::InitSocState();
    using namespace Blaze::Gemm;
    using Nd = asc::te::nd_ext_layout_ptn;
    using Policy = MatmulWithWeightAntiquant<1, 256, 2, QuantMode::PERCHANNEL_MODE, false, KernelWqgmmMixAntiquant>;
    using Mmad = Block::BlockMmad<Policy, half, Nd, AscendC::Std::tuple<int4b_t, half>,
                                  AscendC::Std::tuple<asc::te::dn_ext_layout_ptn, Nd>, half, Nd, half, Nd>;
    using Scheduler = Block::BlockSchedulerGmmSwatWithTailSplit;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Scheduler::ProblemShape, Mmad,
                                                      Blaze::Epilogue::Block::BlockEpilogueEmpty, Scheduler>;
    typename Kernel::Params params{};
    params.x = x;
    params.weight = w;
    params.scale = scale;
    params.y = y;
    params.singleTensor = false;
    params.groupNum = 2;
    params.mmParams.kSize = 192;
    params.mmParams.l1TileShape = {16, 16, 64, 64};
    params.mmParams.l0TileShape = {16, 16, 16};
    params.schedulerParams = {16, 16};
    Kernel{}(params);
}

TEST(GroupedWeightAntiquantConfig, PackedInt4TwoPositiveGroupsWithDifferentKTileCounts)
{
    struct Buffers {
        uint64_t xList[9], wList[9], scaleList[7], yList[9];
        alignas(32) half x[2][192], scale[2][16], y[2][16];
        alignas(32) uint8_t w[2][192 * 16 / 2];
    };
    auto release = [](Buffers* p) { AscendC::GmFree(reinterpret_cast<GM_ADDR>(p)); };
    std::unique_ptr<Buffers, decltype(release)> b(reinterpret_cast<Buffers*>(AscendC::GmAlloc(sizeof(Buffers))),
                                                  release);
    ASSERT_NE(b.get(), nullptr);
    const auto matrixList = [](uint64_t* list, uint64_t m0, uint64_t n0, uint64_t m1, uint64_t n1, void* p0, void* p1) {
        const uint64_t words[] = {
            7 * sizeof(uint64_t),          (2ULL << 32) | 2, m0, n0, 2, m1, n1, reinterpret_cast<uint64_t>(p0),
            reinterpret_cast<uint64_t>(p1)};
        std::copy_n(words, 9, list);
    };
    matrixList(b->xList, 1, 64, 1, 192, b->x[0], b->x[1]);
    matrixList(b->wList, 64, 16, 192, 16, b->w[0], b->w[1]);
    matrixList(b->yList, 1, 16, 1, 16, b->y[0], b->y[1]);
    const uint64_t scaleList[] = {5 * sizeof(uint64_t),
                                  (2ULL << 32) | 1,
                                  16,
                                  1,
                                  16,
                                  reinterpret_cast<uint64_t>(b->scale[0]),
                                  reinterpret_cast<uint64_t>(b->scale[1])};
    std::copy_n(scaleList, 7, b->scaleList);
    for (size_t g = 0; g < 2; ++g) {
        std::fill_n(b->x[g], 192, static_cast<half>(1));
        std::fill_n(b->w[g], sizeof(b->w[g]), g == 0 ? 0x11 : 0xee);
        std::fill_n(b->scale[g], 16, static_cast<half>(1));
        std::fill_n(b->y[g], 16, static_cast<half>(0));
    }
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ASSERT_TRUE(KERNEL_RUN_KF(TwoGroupKernel, 1, reinterpret_cast<GM_ADDR>(b->xList),
                              reinterpret_cast<GM_ADDR>(b->wList), reinterpret_cast<GM_ADDR>(b->scaleList),
                              reinterpret_cast<GM_ADDR>(b->yList)));
    for (int n = 0; n < 16; ++n) {
        EXPECT_EQ(static_cast<float>(b->y[0][n]), 64.0F);
        EXPECT_EQ(static_cast<float>(b->y[1][n]), -384.0F);
    }
}
} // namespace
