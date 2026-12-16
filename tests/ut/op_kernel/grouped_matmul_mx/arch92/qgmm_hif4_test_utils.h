/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <vector>
#include "gtest/gtest.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"
#include "quant_grouped_matmul/quant_grouped_matmul_mx.h"
#include "qgmm_mx_test_utils.h"

namespace QgmmHif4Test {
constexpr uint32_t BLOCK_NUM = 1U;
enum class Fp8Input : uint8_t { One = 0x38U, Half = 0x30U };
constexpr uint8_t E8M0_ONE_BITS = 0x7fU;
static constexpr int64_t MX_K_BLOCK_SIZE = 64;
static constexpr int64_t E8M0_K_GROUP_SIZE = 32;
static constexpr int64_t NZ_N_BLOCK_SIZE = 16;
static constexpr int64_t HIF4_ELEMENTS_PER_BYTE = 2;
static constexpr uint8_t HIF4_BITS_PER_ELEMENT = 4U;
static constexpr uint8_t HIF4_PACKED_ONES = 0x44U;
static constexpr int64_t SCALE_ONE = 1;
static constexpr int64_t SCALE_DOUBLE = 2;
using QgmmMxTest::GmBuffer;

struct Hif4Weight {
    uint8_t code;
    float value;
};

// Keep expert offsets distinguishable after BF16 rounding, even for large dot products.
inline float ExpertBias(int64_t expert) { return 16.0F + 512.0F * static_cast<float>(expert); }

inline Hif4Weight MixedWeight(int64_t expert, int64_t column, int64_t ki, int64_t groupK)
{
    static constexpr std::array<Hif4Weight, 8> weights = {{
        {0x2U, 0.5F},
        {0x4U, 1.0F},
        {0x6U, 1.5F},
        {0x7U, 1.75F},
        {0xaU, -0.5F},
        {0xcU, -1.0F},
        {0xeU, -1.5F},
        {0xfU, -1.75F},
    }};
    // Give each complete K64 block a different prefix length. A partial block uses the opposite sign.
    const int64_t kg = ki / MX_K_BLOCK_SIZE;
    const int64_t prefix = kg % (MX_K_BLOCK_SIZE + 1);
    constexpr size_t signMask = weights.size() / 2;
    constexpr size_t magnitudeMask = signMask / 2;
    size_t index = (expert + column) % weights.size();
    if (kg == groupK / MX_K_BLOCK_SIZE) {
        index ^= signMask;
    } else if (ki % MX_K_BLOCK_SIZE < prefix) {
        index ^= magnitudeMask;
    }
    return weights[index];
}

// Ea is E6M2 (bias 48), Eb and Ec are zero. ND scaleB and DN scaleA
// store the low and high halfwords as separate rows for each K64 group.
inline void WriteHif4Scale(uint16_t* dst, bool splitHalves, int64_t rows, int64_t kGroups, int64_t row, int64_t kg,
                           uint16_t exponent)
{
    const int64_t index = splitHalves ? 2 * kg * rows + row : 2 * (row * kGroups + kg);
    dst[index] = (48U + exponent) << 2;
    dst[index + (splitHalves ? rows : 1)] = 0;
}

template <typename A, typename LayoutA, typename LayoutB, typename C = half, Fp8Input inputA = Fp8Input::One>
void RunHif4Case(int64_t groupK, uint8_t groupListType = 1, bool hasBias = std::is_same_v<A, fp8_e4m3fn_t>,
                 bool distinctHalfScales = false, const std::vector<int64_t>& groupM = {128, 128}, uint32_t kAL1 = 128U,
                 uint32_t kBL1 = 128U, int64_t n = 128)
{
    constexpr bool mixed = std::is_same_v<A, fp8_e4m3fn_t>;
    static_assert(mixed || inputA == Fp8Input::One);
    constexpr float aValue = inputA == Fp8Input::Half ? 0.5F : 1.0F;
    constexpr bool splitK = std::is_same_v<LayoutA, asc::te::dn_ext_layout_ptn>;
    constexpr bool scaleBNd = std::is_same_v<LayoutB, asc::te::nd_ext_layout_ptn>;
    constexpr int64_t m = 128;
    const int64_t groups = groupM.size();
    const int64_t totalM = std::accumulate(groupM.begin(), groupM.end(), int64_t{0});
    ASSERT_FALSE(hasBias && !mixed);
    ASSERT_FALSE(distinctHalfScales && !mixed);
    if constexpr (splitK) {
        ASSERT_TRUE(std::all_of(groupM.begin(), groupM.end(), [](int64_t rows) { return rows == m; }));
    }
    const int64_t kGroups = (groupK + MX_K_BLOCK_SIZE - 1) / MX_K_BLOCK_SIZE;
    const int64_t scalePitch = splitK ? groupK / 64 + 1 : kGroups;
    const uint32_t scaleWindow = mixed ? 2048U : std::max(kAL1, kBL1);
    QGMMUT::QgmmTilingData t{static_cast<uint32_t>(groups),
                             splitK ? m : totalM,
                             n,
                             splitK ? groups * groupK : groupK,
                             64,
                             64,
                             64,
                             kAL1,
                             kBL1,
                             scaleWindow,
                             scaleWindow,
                             static_cast<uint8_t>(hasBias),
                             2,
                             2,
                             splitK ? 2 : 0,
                             groupListType,
                             1};
    // Mixed-input B uses physical K64/N16 blocks, including logical tails.
    const size_t aBytes = totalM * groupK / (mixed ? 1 : 2);
    const int64_t nBlocks = (n + NZ_N_BLOCK_SIZE - 1) / NZ_N_BLOCK_SIZE;
    const int64_t bGroupElements = mixed ? nBlocks * NZ_N_BLOCK_SIZE * kGroups * MX_K_BLOCK_SIZE : n * groupK;
    const size_t bBytes = groups * bGroupElements / HIF4_ELEMENTS_PER_BYTE;
    const size_t scaleAGroupBytes = m * scalePitch * (mixed ? 2 : sizeof(uint32_t));
    const size_t scaleBGroupBytes = n * scalePitch * sizeof(uint32_t);
    const size_t scaleABytes = totalM * scalePitch * (mixed ? 2 : sizeof(uint32_t));
    GmBuffer a(aBytes), b(bBytes), scaleA(scaleABytes), scaleB(groups * scaleBGroupBytes);
    GmBuffer c(totalM * n * sizeof(C)), bias(groups * n * sizeof(C));
    GmBuffer list(groups * sizeof(int64_t)), tiling(sizeof(t));
    for (const auto* buf : {&a, &b, &scaleA, &scaleB, &c, &bias, &list, &tiling}) {
        ASSERT_NE(buf->Get(), nullptr);
    }
    // For a tail beyond the first scale window, isolate one K64 per row and retain dense rows.
    const auto isolateBlocks = [&](int64_t rows) {
        return mixed && groupK > scaleWindow && groupK % MX_K_BLOCK_SIZE != 0 && rows > kGroups;
    };
    std::fill_n(a.Get(), aBytes, mixed ? static_cast<uint8_t>(inputA) : HIF4_PACKED_ONES);
    std::fill_n(b.Get(), bBytes, mixed ? 0 : HIF4_PACKED_ONES);
    if constexpr (mixed) {
        auto* groupA = a.Get();
        for (int64_t g = 0; g < groups; ++g) {
            if (isolateBlocks(groupM[g])) {
                std::fill_n(groupA, kGroups * groupK, 0);
                for (int64_t kg = 0; kg < kGroups; ++kg) {
                    const int64_t start = kg * MX_K_BLOCK_SIZE;
                    std::fill_n(groupA + kg * groupK + start, std::min(MX_K_BLOCK_SIZE, groupK - start),
                                static_cast<uint8_t>(inputA));
                }
            }
            groupA += groupM[g] * groupK;
            for (int64_t col = 0; col < n; ++col) {
                for (int64_t ki = 0; ki < groupK; ++ki) {
                    const uint8_t code = MixedWeight(g, col, ki, groupK).code;
                    const int64_t block = (ki / MX_K_BLOCK_SIZE) * nBlocks + col / NZ_N_BLOCK_SIZE;
                    const int64_t pos = g * bGroupElements + block * NZ_N_BLOCK_SIZE * MX_K_BLOCK_SIZE +
                                        (col % NZ_N_BLOCK_SIZE) * MX_K_BLOCK_SIZE + ki % MX_K_BLOCK_SIZE;
                    b.Get()[pos / HIF4_ELEMENTS_PER_BYTE] |= static_cast<uint8_t>(
                        code << (HIF4_BITS_PER_ELEMENT * (pos % HIF4_ELEMENTS_PER_BYTE)));
                }
            }
        }
    }
    std::fill_n(scaleA.Get(), scaleABytes, 0);
    std::fill_n(scaleB.Get(), groups * scaleBGroupBytes, 0);
    std::fill_n(c.Get(), totalM * n * sizeof(C), 0xffU);
    int64_t rowOffset = 0;
    int64_t splitOffset = 0;
    for (int64_t g = 0; g < groups; ++g) {
        if (hasBias) {
            std::fill_n(reinterpret_cast<C*>(bias.Get()) + g * n, n, static_cast<C>(ExpertBias(g)));
        }
        const int64_t rows = splitK ? m : groupM[g];
        const int64_t groupLength = splitK ? groupK : rows;
        splitOffset += groupLength;
        reinterpret_cast<int64_t*>(list.Get())[g] = groupListType == 0 ? splitOffset : groupLength;
        auto* sa = scaleA.Get() +
                   (splitK ? g * scaleAGroupBytes : rowOffset * scalePitch * (mixed ? 2 : sizeof(uint32_t)));
        auto* sb = reinterpret_cast<uint16_t*>(scaleB.Get() + g * scaleBGroupBytes);
        for (int64_t kg = 0; kg < kGroups; ++kg) {
            for (int64_t row = 0; row < rows; ++row) {
                const auto exponent = (row / 64 + g) % 2;
                if constexpr (mixed) {
                    auto* pair = sa + 2 * (row * kGroups + kg);
                    pair[0] = E8M0_ONE_BITS + exponent;
                    pair[1] = pair[0] + static_cast<uint8_t>(distinctHalfScales);
                } else {
                    WriteHif4Scale(reinterpret_cast<uint16_t*>(sa), splitK, rows, kGroups, row, kg, exponent);
                }
            }
            for (int64_t col = 0; col < n; ++col) {
                WriteHif4Scale(sb, scaleBNd, n, kGroups, col, kg, col / 64 + g + (kg == kGroups - 1));
            }
        }
        rowOffset += rows;
    }
    *reinterpret_cast<QGMMUT::QgmmTilingData*>(tiling.Get()) = t;
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    using Bias = std::conditional_t<mixed, C, float>;
    auto entry = qgmm_mx_kernel_entry<A, hifloat4x2_t, C, Bias, LayoutA, LayoutB>;
    ASSERT_TRUE(KERNEL_RUN_KF(entry, BLOCK_NUM, a.Get(), b.Get(), scaleA.Get(), scaleB.Get(),
                              hasBias ? bias.Get() : nullptr, c.Get(), list.Get(), tiling.Get()));
    const auto* output = reinterpret_cast<const C*>(c.Get());
    rowOffset = 0;
    std::vector<float> blockDots(kGroups);
    for (int64_t g = 0; g < groups; ++g) {
        const float biasValue = hasBias ? ExpertBias(g) : 0.0F;
        const bool isolated = isolateBlocks(groupM[g]);
        for (int64_t col = 0; col < n; ++col) {
            std::fill(blockDots.begin(), blockDots.end(), 0.0F);
            float denseDot = 0.0F;
            for (int64_t ki = 0; ki < groupK; ++ki) {
                const int64_t kg = ki / MX_K_BLOCK_SIZE;
                const bool secondHalf = ki % MX_K_BLOCK_SIZE >= E8M0_K_GROUP_SIZE;
                const int64_t aScale = distinctHalfScales && secondHalf ? SCALE_DOUBLE : SCALE_ONE;
                const int64_t bScale = kg == kGroups - 1 ? SCALE_DOUBLE : SCALE_ONE;
                const float weight = mixed ? MixedWeight(g, col, ki, groupK).value : 1.0F;
                const float term = aValue * aScale * weight * bScale;
                blockDots[kg] += term;
                denseDot += term;
            }
            for (int64_t row = 0; row < groupM[g]; ++row) {
                const int64_t exponent = (row / 64 + g) % 2 + col / 64 + g;
                const float dot = isolated && row < kGroups ? blockDots[row] : denseDot;
                const float value = std::ldexp(dot, exponent) + biasValue;
                const float expected = static_cast<float>(static_cast<C>(value));
                ASSERT_TRUE(std::isfinite(expected)) << g << "/" << row << "/" << col << " value=" << value;
                ASSERT_EQ(static_cast<float>(output[(rowOffset + row) * n + col]), expected)
                    << g << "/" << row << "/" << col;
            }
        }
        rowOffset += groupM[g];
    }
}
} // namespace QgmmHif4Test
