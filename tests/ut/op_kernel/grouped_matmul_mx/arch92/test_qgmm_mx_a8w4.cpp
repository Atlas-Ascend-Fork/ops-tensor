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
#include <cstddef>
#include <type_traits>
#include <numeric>
#include <vector>
#include "gtest/gtest.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"
#include "quant_grouped_matmul/quant_grouped_matmul_mx.h"
#include "quant_grouped_matmul/gmm_fixpipe_quant.h"
#include "../../grouped_matmul_mx_a8w4/grouped_matmul_mx_a8w4.h"
#include "qgmm_mx_test_utils.h"

namespace QgmmMxA8W4Test {
constexpr uint32_t BLOCK_NUM = 1U;
constexpr uint32_t BASE_M = 16U;
constexpr uint32_t BASE_N = 64U;
constexpr uint32_t BASE_K = 128U;
constexpr uint32_t ASW_K_L1_WINDOW = 4U * BASE_K;
constexpr uint32_t SCALE_K_L1_WINDOW = 4096U;
constexpr uint32_t SCALE_K_PAIR = 64U;
constexpr uint32_t SCALE_PAIR_ELEMENTS = 2U;
constexpr uint32_t FP4_ELEMENTS_PER_BYTE = 2U;
constexpr uint8_t FP8_ONE_BITS = 0x38U;
constexpr uint8_t E8M0_ONE_BITS = 0x7fU;
constexpr std::array<uint8_t, 3> PACKED_WEIGHTS = {0x22U, 0x44U, 0x55U};
constexpr std::array<uint16_t, 3> HALF_BIASES = {0x3c00U, 0x4000U, 0x4200U};
constexpr std::array<uint16_t, 3> BFLOAT16_BIASES = {0x3f80U, 0x4000U, 0x4040U};

using QgmmMxTest::GmBuffer;

template <class BiasType_>
void FillBias(GM_ADDR address, size_t groupCount, int64_t n)
{
    if constexpr (std::is_same_v<BiasType_, float>) {
        for (size_t group = 0; group < groupCount; ++group) {
            std::fill_n(reinterpret_cast<float*>(address) + group * n, n, static_cast<float>(group + 1U));
        }
    } else {
        static_assert(sizeof(BiasType_) == sizeof(uint16_t), "Half bias storage must be 16 bits.");
        for (size_t group = 0; group < groupCount; ++group) {
            const uint16_t bits = std::is_same_v<BiasType_, half> ? HALF_BIASES[group] : BFLOAT16_BIASES[group];
            std::fill_n(reinterpret_cast<uint16_t*>(address) + group * n, n, bits);
        }
    }
}

QGMMUT::QgmmTilingData MakeTiling(const std::vector<int64_t>& groupM, int64_t n, int64_t k, bool hasBias,
                                  uint8_t groupListType, uint8_t dbL0C)
{
    const uint64_t alignedK = Blaze::Gemm::CeilAlign<uint64_t>(k, Blaze::Gemm::C0_SIZE_B4);
    const uint32_t baseK = static_cast<uint32_t>(std::min<uint64_t>(BASE_K, alignedK));
    const uint32_t kL1 = k % SCALE_K_PAIR == 0 ? static_cast<uint32_t>(k) : ASW_K_L1_WINDOW;
    return {static_cast<uint32_t>(groupM.size()),
            std::accumulate(groupM.begin(), groupM.end(), int64_t{0}),
            n,
            k,
            BASE_M,
            BASE_N,
            baseK,
            kL1,
            kL1,
            SCALE_K_L1_WINDOW,
            SCALE_K_L1_WINDOW,
            static_cast<uint8_t>(hasBias),
            dbL0C,
            static_cast<uint8_t>(Blaze::Gemm::DOUBLE_BUFFER_COUNT),
            0,
            groupListType,
            1};
}

struct CaseBuffers {
    explicit CaseBuffers(const QGMMUT::QgmmTilingData& t, size_t biasElementBytes,
                         uint64_t weightK0 = Blaze::Gemm::C0_SIZE_B4)
        : scaleK(Blaze::Gemm::CeilDiv<uint64_t>(t.k, SCALE_K_PAIR) * SCALE_PAIR_ELEMENTS),
          bGroupBytes(Blaze::Gemm::CeilAlign<uint64_t>(t.n, Blaze::Gemm::BLOCK_CUBE) *
                      Blaze::Gemm::CeilAlign<uint64_t>(t.k, weightK0) / FP4_ELEMENTS_PER_BYTE),
          a(t.m * t.k),
          b(t.groupNum * bGroupBytes),
          scaleA(t.m * scaleK),
          scaleB(t.groupNum * t.n * scaleK),
          bias(t.groupNum * t.n * biasElementBytes),
          c(t.m * t.n * sizeof(float)),
          groupList(t.groupNum * sizeof(int64_t)),
          tiling(sizeof(t))
    {}

    size_t scaleK;
    size_t bGroupBytes;
    GmBuffer a, b, scaleA, scaleB, bias, c, groupList, tiling;
};

template <class BiasType_>
void PrepareInputs(const CaseBuffers& buffers, const QGMMUT::QgmmTilingData& t, const std::vector<int64_t>& groupM)
{
    for (const GmBuffer* buffer : {&buffers.a, &buffers.b, &buffers.scaleA, &buffers.scaleB, &buffers.bias, &buffers.c,
                                   &buffers.groupList, &buffers.tiling}) {
        ASSERT_NE(buffer->Get(), nullptr);
    }
    std::fill_n(buffers.a.Get(), t.m * t.k, FP8_ONE_BITS);
    std::fill_n(buffers.scaleA.Get(), t.m * buffers.scaleK, E8M0_ONE_BITS);
    std::fill_n(buffers.c.Get(), t.m * t.n * sizeof(float), 0xffU);
    const size_t scaleBGroupBytes = t.n * buffers.scaleK;
    int64_t offset = 0;
    for (size_t group = 0; group < groupM.size(); ++group) {
        // Keep ZN K padding nonzero so extra MMAD elements can affect the result.
        std::fill_n(buffers.b.Get() + group * buffers.bGroupBytes, buffers.bGroupBytes, PACKED_WEIGHTS[group]);
        std::fill_n(buffers.scaleB.Get() + group * scaleBGroupBytes, scaleBGroupBytes,
                    static_cast<uint8_t>(E8M0_ONE_BITS + group % SCALE_PAIR_ELEMENTS));
        offset += groupM[group];
        reinterpret_cast<int64_t*>(buffers.groupList.Get())[group] = t.groupListType == 0U ? offset : groupM[group];
    }
    FillBias<BiasType_>(buffers.bias.Get(), t.groupNum, t.n);
    *reinterpret_cast<QGMMUT::QgmmTilingData*>(buffers.tiling.Get()) = t;
}

template <typename OutputType>
void CheckOutput(const OutputType* actual, const QGMMUT::QgmmTilingData& t, const std::vector<int64_t>& groupM)
{
    size_t outputOffset = 0;
    for (size_t group = 0; group < groupM.size(); ++group) {
        const int64_t weight = static_cast<int64_t>(group) + 1;
        const int64_t scale = group % SCALE_PAIR_ELEMENTS == 0U ? 1 : 2;
        const int64_t expected = t.k * weight * scale + (t.isBias ? weight : 0);
        for (int64_t index = 0; index < groupM[group] * t.n; ++index) {
            ASSERT_FLOAT_EQ(static_cast<float>(actual[outputOffset++]), static_cast<float>(expected))
                << "group=" << group << " index=" << index;
        }
    }
}

template <class BiasType_>
void LaunchKernel(const CaseBuffers& buffers, bool hasBias)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    auto entry = qgmm_mx_kernel_entry<fp8_e4m3fn_t, fp4x2_e2m1_t, float, BiasType_, asc::te::nd_ext_layout_ptn,
                                      asc::te::zn_layout_ptn>;
    ASSERT_TRUE(KERNEL_RUN_KF(entry, BLOCK_NUM, buffers.a.Get(), buffers.b.Get(), buffers.scaleA.Get(),
                              buffers.scaleB.Get(), hasBias ? buffers.bias.Get() : nullptr, buffers.c.Get(),
                              buffers.groupList.Get(), buffers.tiling.Get()));
}

template <class BiasType_>
void RunCase(const std::vector<int64_t>& groupM, int64_t n, int64_t k, bool hasBias, uint8_t groupListType,
             uint8_t dbL0C)
{
    ASSERT_LE(groupM.size(), PACKED_WEIGHTS.size());
    const auto t = MakeTiling(groupM, n, k, hasBias, groupListType, dbL0C);
    CaseBuffers buffers(t, sizeof(BiasType_));
    ASSERT_NO_FATAL_FAILURE(PrepareInputs<BiasType_>(buffers, t, groupM));
    ASSERT_NO_FATAL_FAILURE(LaunchKernel<BiasType_>(buffers, hasBias));
    CheckOutput(reinterpret_cast<const float*>(buffers.c.Get()), t, groupM);
}

TEST(QgmmMxA8W4KernelTest, KAndNTailsWithEmptyExpert)
{
    constexpr int64_t N = 71;
    constexpr int64_t K = 66;
    constexpr int64_t SCALE_GROUP = SCALE_K_PAIR / SCALE_PAIR_ELEMENTS;
    constexpr int64_t N0 = Blaze::Gemm::BLOCK_CUBE;
    constexpr int64_t K0 = Blaze::Gemm::C0_SIZE_B4;
    constexpr int64_t PADDED_N = (N + N0 - 1) / N0 * N0;
    const std::vector<int64_t> groupM = {1, 0, 66};
    const auto t = MakeTiling(groupM, N, K, true, 0, 2);
    CaseBuffers buffers(t, sizeof(bfloat16_t));
    ASSERT_NO_FATAL_FAILURE(PrepareInputs<bfloat16_t>(buffers, t, groupM));

    // E2M1 codes and their exact values. Distinguish the seven tail columns from the first N tile.
    constexpr std::array<uint8_t, 8> packed = {0x22, 0x44, 0x55, 0x66, 0xaa, 0xcc, 0xdd, 0xee};
    constexpr std::array<float, 8> values = {1, 2, 3, 4, -1, -2, -3, -4};
    constexpr size_t SCALE_PERIOD = 8;
    std::vector<float> golden(t.groupNum * N);
    for (size_t g = 0; g < groupM.size(); ++g) {
        auto* weight = buffers.b.Get() + g * buffers.bGroupBytes;
        for (int64_t col = 0; col < N; ++col) {
            const size_t column = g * N + col;
            const size_t pattern = g + col + col / BASE_N;
            auto* scale = buffers.scaleB.Get() + column * buffers.scaleK;
            for (size_t s = 0; s < buffers.scaleK; ++s) {
                scale[s] = static_cast<uint8_t>(E8M0_ONE_BITS + (pattern + s) % SCALE_PERIOD);
            }
            // A and scaleA are one. Bias is g + 1, including the slot for the empty expert.
            float expected = static_cast<float>(g + 1);
            for (int64_t ki = 0; ki < K; ++ki) {
                const size_t index = (pattern + ki / K0) % packed.size();
                // ZN [K1, N1, N0, K0]. Only overwrite logical pairs, leaving nonzero padding intact.
                if (ki % FP4_ELEMENTS_PER_BYTE == 0) {
                    const int64_t pos = (ki / K0 * PADDED_N + col) * K0 + ki % K0;
                    weight[pos / FP4_ELEMENTS_PER_BYTE] = packed[index];
                }
                const int exponent = (pattern + ki / SCALE_GROUP) % SCALE_PERIOD;
                expected += values[index] * static_cast<float>(1U << exponent);
            }
            golden[column] = expected;
        }
    }

    ASSERT_NO_FATAL_FAILURE(LaunchKernel<bfloat16_t>(buffers, true));
    const auto* actual = reinterpret_cast<const float*>(buffers.c.Get());
    int64_t rowOffset = 0;
    for (size_t g = 0; g < groupM.size(); ++g) {
        for (int64_t row = 0; row < groupM[g]; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                ASSERT_FLOAT_EQ(actual[(rowOffset + row) * N + col], golden[g * N + col])
                    << "group=" << g << " row=" << row << " col=" << col;
            }
        }
        rowOffset += groupM[g];
    }
}

class GroupedMatmulMxSingleAivTest : public testing::Test {
protected:
    static constexpr size_t LIST_HEADER_WORDS = 3U;
    static constexpr uint32_t GROUP_COUNT_SHIFT = 32U;
    static constexpr size_t TENSOR_LIST_COUNT = 2U;
    static constexpr uint64_t C032_WEIGHT_K0 = 32U;
    static constexpr uint64_t C032_TEST_K = 96U;
    static constexpr uint8_t GROUP_LIST_TYPE_LENGTH = 1U;
    static constexpr uint8_t L0C_SINGLE_BUFFER = 1U;

    static void BuildTensorList(GM_ADDR list, GM_ADDR data, size_t stride, uint32_t groups)
    {
        auto* words = reinterpret_cast<uint64_t*>(list);
        words[0] = LIST_HEADER_WORDS * sizeof(uint64_t);
        words[1] = static_cast<uint64_t>(groups) << GROUP_COUNT_SHIFT;
        words[2] = UINT32_MAX;
        for (uint32_t i = 0; i < groups; ++i) {
            words[LIST_HEADER_WORDS + i] = reinterpret_cast<uint64_t>(data + i * stride);
        }
    }

    template <bool TensorList>
    void RunSingleAiv(uint32_t n = BASE_N, bool hasBias = false)
    {
        const std::vector<int64_t> groupM{8, 0, 16};
        const auto t = MakeTiling(groupM, n, C032_TEST_K, hasBias, GROUP_LIST_TYPE_LENGTH, L0C_SINGLE_BUFFER);
        CaseBuffers buffers(t, sizeof(half), C032_WEIGHT_K0);
        ASSERT_NO_FATAL_FAILURE(PrepareInputs<half>(buffers, t, groupM));
        GmBuffer tiling(sizeof(GroupedMatmulMxA8W4TilingData));
        ASSERT_NE(tiling.Get(), nullptr);
        GroupedMatmulMxA8W4TilingData config{};
        config.groupNum = t.groupNum;
        config.coreNum = BLOCK_NUM;
        config.kSize = C032_TEST_K;
        config.nSize = n;
        config.cubeNumBlocksN = 1U;
        config.mainBlockSize = n;
        config.mainBlockCount = config.cubeNumBlocksN;
        config.baseM = BASE_M;
        config.groupListType = t.groupListType;
        config.hasBias = t.isBias;
        *reinterpret_cast<GroupedMatmulMxA8W4TilingData*>(tiling.Get()) = config;

        GM_ADDR weight = buffers.b.Get();
        GM_ADDR scale = buffers.scaleB.Get();
        const size_t listBytes = (LIST_HEADER_WORDS + t.groupNum) * sizeof(uint64_t);
        GmBuffer lists(TENSOR_LIST_COUNT * listBytes);
        if constexpr (TensorList) {
            ASSERT_NE(lists.Get(), nullptr);
            weight = lists.Get();
            scale = weight + listBytes;
            BuildTensorList(weight, buffers.b.Get(), buffers.bGroupBytes, t.groupNum);
            BuildTensorList(scale, buffers.scaleB.Get(), n * buffers.scaleK, t.groupNum);
        }
        AscendC::SetKernelMode(KernelMode::MIX_MODE);
        auto entry = GroupedMatmulMxA8W4KernelEntry<fp4x2_e2m1_t, half, TensorList>;
        ASSERT_TRUE(KERNEL_RUN_KF(entry, BLOCK_NUM, buffers.a.Get(), weight, hasBias ? buffers.bias.Get() : nullptr,
                                  buffers.scaleA.Get(), scale, buffers.c.Get(), buffers.groupList.Get(), tiling.Get()));
        CheckOutput(reinterpret_cast<const half*>(buffers.c.Get()), t, groupM);
    }
};

TEST_F(GroupedMatmulMxSingleAivTest, C032Contiguous) { RunSingleAiv<false>(); }
TEST_F(GroupedMatmulMxSingleAivTest, C032TensorList) { RunSingleAiv<true>(); }
TEST_F(GroupedMatmulMxSingleAivTest, C032ContiguousWithBiasAcrossNHalves)
{
    constexpr uint32_t N_CROSSING_BIAS_SPLIT = 144U;
    RunSingleAiv<false>(N_CROSSING_BIAS_SPLIT, true);
}
} // namespace QgmmMxA8W4Test

TEST(QgmmMxA8W4KernelTest, LengthGroupsWithTailAndNoBias)
{
    QgmmMxA8W4Test::RunCase<float>({16, 9}, 32, 64, false, 1, 1);
}

TEST(QgmmMxA8W4KernelTest, OffsetGroupsEmptyMiddleAndHalfBias)
{
    QgmmMxA8W4Test::RunCase<half>({3, 0, 9}, 80, 128, true, 0, 1);
}

TEST(QgmmMxA8W4KernelTest, LengthGroupsBfloat16BiasAndL0cDoubleBuffer)
{
    QgmmMxA8W4Test::RunCase<bfloat16_t>({7, 10}, 16, 512, true, 1, 2);
}

TEST(QgmmMxA8W4KernelTest, OffsetGroupsFloatBias) { QgmmMxA8W4Test::RunCase<float>({1, 15}, 80, 128, true, 0, 2); }

TEST(QgmmMxA8W4KernelTest, ShortKTailReusesL0A) { QgmmMxA8W4Test::RunCase<float>({16}, 32, 258, false, 1, 1); }

TEST(QgmmMxA8W4KernelTest, OddKTailWithNonzeroWeightPadding)
{
    QgmmMxA8W4Test::RunCase<float>({16, 9}, 32, 65, false, 1, 1);
}

TEST(QgmmMxA8W4KernelTest, OddKTailWithBiasAndNonzeroWeightPadding)
{
    QgmmMxA8W4Test::RunCase<float>({16, 9}, 32, 65, true, 1, 1);
}

TEST(GmmFixpipeQuantAscend960Test, PerGroupNzSingleAivSmoke)
{
    ASSERT_EQ(Blaze::Gemm::MIX_CV_RATIO, 1U);
    using QgmmMxA8W4Test::GmBuffer;
    constexpr int64_t M = 7;
    constexpr int64_t N = 16;
    constexpr int64_t K = 512;
    constexpr uint32_t BASE_M = 16U;
    constexpr uint32_t QUANT_GROUP_SIZE = 256U;
    constexpr size_t NZ_WEIGHT_BYTES = K * 32;
    constexpr size_t SCALE_COUNT = (K / QUANT_GROUP_SIZE) * N;
    GmBuffer a(M * K), b(NZ_WEIGHT_BYTES), scale(SCALE_COUNT * sizeof(uint64_t));
    GmBuffer perToken(M * sizeof(float)), workspace(BASE_M * N * sizeof(half)), out(M * N * sizeof(half));
    GmBuffer groupList(sizeof(int64_t)), tiling(sizeof(GMMFixpipeUT::TilingData));
    for (const GmBuffer* buffer : {&a, &b, &scale, &perToken, &workspace, &out, &groupList, &tiling}) {
        ASSERT_NE(buffer->Get(), nullptr);
    }

    std::fill_n(a.Get(), M * K, 1U);
    std::fill_n(b.Get(), NZ_WEIGHT_BYTES, 1U);
    std::fill_n(reinterpret_cast<uint64_t*>(scale.Get()), SCALE_COUNT, 0x000040003F800000ULL);
    std::fill_n(reinterpret_cast<float*>(perToken.Get()), M, 0.25F);
    std::fill_n(workspace.Get(), BASE_M * N * sizeof(half), 0U);
    *reinterpret_cast<int64_t*>(groupList.Get()) = M;
    *reinterpret_cast<GMMFixpipeUT::TilingData*>(tiling.Get()) = {
        1U,
        M,
        N,
        K,
        BASE_M,
        N,
        128U,
        QUANT_GROUP_SIZE,
        static_cast<uint32_t>(Blaze::Gemm::QuantMode::PERGROUP_MODE),
        QUANT_GROUP_SIZE,
        QUANT_GROUP_SIZE,
        2U,
        1U,
        1U,
        0U};

    AscendC::SetKernelMode(KernelMode::MIX_AIC_1_1);
    auto entry = gmm_fixpipe_quant_kernel_entry<half, asc::te::nz_layout_ptn>;
    const bool ok = KERNEL_RUN_KF(entry, 1U, a.Get(), b.Get(), scale.Get(), perToken.Get(), nullptr, nullptr,
                                  workspace.Get(), out.Get(), groupList.Get(), tiling.Get());
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ASSERT_TRUE(ok);
}
