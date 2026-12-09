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
constexpr uint8_t FP8_ONE_BITS = 0x38U;
constexpr uint8_t E8M0_ONE_BITS = 0x7fU;
using QgmmMxTest::GmBuffer;

// Ea is E6M2 (bias 48), Eb and Ec are zero. ND scaleB and DN scaleA
// store the low and high halfwords as separate rows for each K64 group.
inline void WriteHif4Scale(uint16_t* dst, bool splitHalves, int64_t rows, int64_t kGroups, int64_t row, int64_t kg,
                           uint16_t exponent)
{
    const int64_t index = splitHalves ? 2 * kg * rows + row : 2 * (row * kGroups + kg);
    dst[index] = (48U + exponent) << 2;
    dst[index + (splitHalves ? rows : 1)] = 0;
}

template <typename A, typename LayoutA, typename LayoutB, typename C = half>
void RunHif4Case(int64_t groupK, uint8_t groupListType = 1, bool hasBias = std::is_same_v<A, fp8_e4m3fn_t>,
                 bool distinctHalfScales = false, const std::vector<int64_t>& groupM = {128, 128}, uint32_t kAL1 = 128U,
                 uint32_t kBL1 = 128U)
{
    constexpr bool mixed = std::is_same_v<A, fp8_e4m3fn_t>;
    constexpr bool splitK = std::is_same_v<LayoutA, asc::te::dn_ext_layout_ptn>;
    constexpr bool scaleBNd = std::is_same_v<LayoutB, asc::te::nd_ext_layout_ptn>;
    constexpr int64_t m = 128, n = 128;
    const int64_t groups = groupM.size();
    const int64_t totalM = std::accumulate(groupM.begin(), groupM.end(), int64_t{0});
    ASSERT_FALSE(hasBias && !mixed);
    ASSERT_FALSE(distinctHalfScales && !mixed);
    if constexpr (splitK) {
        ASSERT_TRUE(std::all_of(groupM.begin(), groupM.end(), [](int64_t rows) { return rows == m; }));
    }
    const int64_t kGroups = (groupK + 63) / 64;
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
    // NZ is already aligned in the mixed-input case. Every packed HiF4 nibble encodes 1.0.
    const size_t aBytes = totalM * groupK / (mixed ? 1 : 2);
    const size_t bBytes = groups * n * groupK / 2;
    const size_t scaleAGroupBytes = m * scalePitch * (mixed ? 2 : sizeof(uint32_t));
    const size_t scaleBGroupBytes = n * scalePitch * sizeof(uint32_t);
    const size_t scaleABytes = totalM * scalePitch * (mixed ? 2 : sizeof(uint32_t));
    GmBuffer a(aBytes), b(bBytes), scaleA(scaleABytes), scaleB(groups * scaleBGroupBytes);
    GmBuffer c(totalM * n * sizeof(C)), bias(groups * n * sizeof(C));
    GmBuffer list(groups * sizeof(int64_t)), tiling(sizeof(t));
    for (const auto* buf : {&a, &b, &scaleA, &scaleB, &c, &bias, &list, &tiling}) {
        ASSERT_NE(buf->Get(), nullptr);
    }
    std::fill_n(a.Get(), aBytes, mixed ? FP8_ONE_BITS : 0x44U);
    std::fill_n(b.Get(), bBytes, 0x44U);
    std::fill_n(scaleA.Get(), scaleABytes, 0);
    std::fill_n(scaleB.Get(), groups * scaleBGroupBytes, 0);
    std::fill_n(c.Get(), totalM * n * sizeof(C), 0xffU);
    const uint16_t biasBits = std::is_same_v<C, half> ? 0x4c00U : 0x4180U; // 16.0
    std::fill_n(reinterpret_cast<uint16_t*>(bias.Get()), groups * n, biasBits);
    int64_t rowOffset = 0;
    int64_t splitOffset = 0;
    for (int64_t g = 0; g < groups; ++g) {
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
    const int64_t lastK = groupK - (kGroups - 1) * 64;
    const auto* output = reinterpret_cast<const C*>(c.Get());
    rowOffset = 0;
    for (int64_t g = 0; g < groups; ++g) {
        for (int64_t row = 0; row < groupM[g]; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                const int64_t exponent = (row / 64 + g) % 2 + col / 64 + g;
                // Each full K64 block contributes 32*s0 + 32*s1. The last B scale is doubled.
                const int64_t dot = distinctHalfScales ? (groupK + lastK) * 3 / 2 : groupK + lastK;
                const float expected = static_cast<float>(
                    static_cast<C>(static_cast<float>((dot << exponent) + (hasBias ? 16 : 0))));
                ASSERT_EQ(static_cast<float>(output[(rowOffset + row) * n + col]), expected)
                    << g << "/" << row << "/" << col;
            }
        }
        rowOffset += groupM[g];
    }
}
} // namespace QgmmHif4Test
