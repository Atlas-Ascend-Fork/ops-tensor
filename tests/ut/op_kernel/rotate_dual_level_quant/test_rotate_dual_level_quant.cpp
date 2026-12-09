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
#include <cstring>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_ut_runner.h"
#include "rotate_dual_level_quant.h"
#include "tikicpulib.h"

namespace {
using namespace RotateDualLevelQuantUT;
constexpr uint32_t CORES = 2;
constexpr uint8_t SENTINEL = 0xA5;
constexpr size_t GUARD_BYTES = 64;

class GmBuffer {
public:
    explicit GmBuffer(size_t bytes)
        : size_(bytes), base_(static_cast<GM_ADDR>(AscendC::GmAlloc(bytes + 2 * GUARD_BYTES)))
    {
        if (base_ != nullptr) {
            std::memset(base_, SENTINEL, size_ + 2 * GUARD_BYTES);
        }
    }
    ~GmBuffer()
    {
        if (base_ != nullptr) {
            AscendC::GmFree(base_);
        }
    }
    GmBuffer(const GmBuffer&) = delete;
    GmBuffer& operator=(const GmBuffer&) = delete;
    GM_ADDR Data() const { return base_ == nullptr ? nullptr : base_ + GUARD_BYTES; }
    void CheckBytes(const std::vector<uint8_t>& expected, const char* output) const
    {
        ASSERT_EQ(expected.size(), size_) << output;
        const auto diff = std::mismatch(expected.begin(), expected.end(), Data());
        if (diff.first != expected.end()) {
            ADD_FAILURE() << output << " byte " << (diff.first - expected.begin()) << ": expected " << +*diff.first
                          << ", got " << +*diff.second;
        }
    }

    void CheckGuards() const
    {
        EXPECT_TRUE(std::all_of(base_, Data(), [](uint8_t v) { return v == SENTINEL; }));
        EXPECT_TRUE(std::all_of(Data() + size_, Data() + size_ + GUARD_BYTES, [](uint8_t v) { return v == SENTINEL; }));
    }

private:
    size_t size_;
    GM_ADDR base_;
};

template <class InputType_, bool Grouped_, bool Folded_>
void CheckSchedule(CaseTiling tiling, const std::vector<int64_t>& groups, uint32_t activeRows,
                   const std::vector<uint32_t>& tailRows = {})
{
    SCOPED_TRACE(::testing::Message() << "M=" << tiling.m << ", N=" << tiling.n << ", K=" << tiling.k);
    ASSERT_EQ(groups.size(), tiling.groupCount);
    const uint32_t blocksPerRow = (tiling.n + LEVEL0_COLS - 1) / LEVEL0_COLS;
    const uint32_t blocks = tiling.m * blocksPerRow;
    const uint32_t visitsPerLane = blocks + 1;
    const size_t visitBytes = CORES * AIV_COUNT * visitsPerLane * sizeof(Visit);
    GmBuffer x(tiling.m * tiling.n * sizeof(InputType_));
    GmBuffer rotation(std::max(tiling.groupCount, 1U) * tiling.rotations * tiling.k * tiling.k * sizeof(InputType_));
    GmBuffer groupList(groups.size() * sizeof(int64_t));
    GmBuffer visits(visitBytes);
    ASSERT_NE(x.Data(), nullptr);
    ASSERT_NE(rotation.Data(), nullptr);
    ASSERT_NE(groupList.Data(), nullptr);
    ASSERT_NE(visits.Data(), nullptr);
    if (Grouped_) {
        std::memcpy(groupList.Data(), groups.data(), groups.size() * sizeof(int64_t));
    }
    std::memset(visits.Data(), 0, visitBytes);
    Buffers buffers{x.Data(), rotation.Data(), Grouped_ ? groupList.Data() : nullptr, nullptr, nullptr,
                    nullptr,  visits.Data()};
    tiling.useFoldedPanels = Folded_;
    auto entry = KernelEntry<InputType_, fp4x2_e2m1_t, Grouped_, true>;
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ASSERT_TRUE(KERNEL_RUN_KF(entry, CORES, tiling, buffers));

    auto records = reinterpret_cast<const Visit*>(visits.Data());
    for (uint32_t lane = 0; lane < AIV_COUNT; ++lane) {
        for (uint32_t block = 0; block <= blocks; ++block) {
            const uint32_t row = block / blocksPerRow;
            const bool groupTail = block % blocksPerRow == blocksPerRow - 1 &&
                                   std::find(tailRows.begin(), tailRows.end(), row) != tailRows.end();
            const auto expected = groupTail ? Callback::GROUP_TAIL : (Folded_ ? Callback::FOLDED : Callback::COMPLETE);
            uint32_t count = 0;
            for (uint32_t core = 0; core < CORES; ++core) {
                const auto& visit = records[(core * AIV_COUNT + lane) * visitsPerLane + block];
                if (visit.count != 0) {
                    EXPECT_EQ(visit.callback, expected) << "core=" << core << ", block=" << block;
                    if constexpr (!Grouped_ && Folded_) {
                        const uint64_t element = static_cast<uint64_t>(block) * std::min(tiling.n, LEVEL0_COLS);
                        const uint64_t panel = (element / tiling.k) / tiling.baseM;
                        EXPECT_EQ(core, panel % CORES) << "Level0 block=" << block;
                    }
                }
                count += visit.count;
            }
            EXPECT_EQ(count, row < activeRows ? 1U : 0U) << "AIV lane=" << lane << ", Level0 block=" << block;
        }
    }
    visits.CheckGuards();
}

TEST(RotateDualLevelQuantTest, NormalCompleteTilesCoverPartialLevel0Block)
{
    CheckSchedule<bfloat16_t, false, false>({17, 544, 32, 16, 17, 1, 0, 0}, {}, 17);
}

TEST(RotateDualLevelQuantTest, NormalSharedRotationCoversEveryLevel0Block)
{
    CheckSchedule<half, false, false>({8, 1024, 128, 16, 1, 2, 0, 0}, {}, 8);
}

TEST(RotateDualLevelQuantTest, NormalFoldedPanelsKeepRoundRobinCoreOwnership)
{
    // Four Level0 blocks per full panel, three per original row, two in the tail panel.
    CheckSchedule<half, false, true>({10, 1536, 128, 16, 1, 2, 0, 0}, {}, 10);
    // Only AIV0 receives the last row. Both AIVs return the slot credit.
    CheckSchedule<bfloat16_t, false, true>({17, 32, 32, 16, 1, 1, 0, 0}, {}, 17);
}

TEST(RotateDualLevelQuantTest, GroupCompleteTilesRespectCountAndCumulativePrefixes)
{
    CheckSchedule<half, true, false>({12, 768, 256, 16, 3, 2, 3, 1}, {3, 0, 7}, 10);
    CheckSchedule<half, true, false>({12, 768, 256, 16, 3, 2, 3, 0}, {3, 3, 10}, 10);
}

TEST(RotateDualLevelQuantTest, FoldedOddGroupsUseTailCallbackOnlyForTheLastLevel0Block)
{
    // The second nonempty group's final Cube tile contains paired blocks as well as an odd tail.
    CheckSchedule<bfloat16_t, true, true>({12, 1536, 64, 64, 1, 2, 4, 1}, {3, 0, 5, 2}, 10, {2, 7});
    CheckSchedule<bfloat16_t, true, true>({12, 1536, 64, 64, 1, 1, 4, 0}, {3, 3, 8, 10}, 10, {2, 7});
}

TEST(RotateDualLevelQuantTest, FoldedShortRowsNeedNoSpecialTailWhenRotationSpansTheRow)
{
    CheckSchedule<half, true, true>({5, 256, 256, 16, 1, 1, 2, 1}, {1, 3}, 4);
}

TEST(RotateDualLevelQuantTest, FoldedShortGroupTailConsumesEveryRotationSlice)
{
    // The third row of the first group is a single 256-element tail spanning four K-wide slices.
    CheckSchedule<half, true, true>({5, 256, 64, 16, 1, 2, 2, 1}, {3, 2}, 5, {2});
}

TEST(RotateDualLevelQuantTest, EmptyGroupsAndMalformedListsDoNotScheduleTheSuffix)
{
    CheckSchedule<half, true, true>({8, 512, 64, 16, 1, 2, 3, 1}, {0, 0, 0}, 0);
    CheckSchedule<half, true, false>({8, 512, 32, 16, 1, 1, 3, 0}, {3, 2, 8}, 3);
    CheckSchedule<half, true, false>({8, 512, 32, 16, 1, 1, 3, 1}, {3, 6, 1}, 3);
}

#if defined(ROTATE_DUAL_LEVEL_QUANT_UT_REAL_EPILOGUE)
template <class InputType_, class OutputType_, bool Grouped_, bool Folded_>
void CheckQuantized(CaseTiling tiling, const std::vector<int64_t>& groups, const std::vector<int>& rowOwners)
{
    ASSERT_EQ(rowOwners.size(), tiling.m);
    SCOPED_TRACE(::testing::Message() << "M=" << tiling.m << ", N=" << tiling.n << ", K=" << tiling.k);
    ASSERT_EQ(groups.size(), tiling.groupCount);
    constexpr bool FP4 = std::is_same_v<OutputType_, fp4x2_e2m1_t>;
    constexpr bool E4M3 = std::is_same_v<OutputType_, fp8_e4m3fn_t>;
    constexpr float MAX_FINITE = FP4 ? 6.0f : (E4M3 ? 448.0f : 57344.0f);
    constexpr uint8_t FULL_CODE = FP4 ? 0x7 : (E4M3 ? 0x7e : 0x7b);
    constexpr uint8_t HALF_CODE = FP4 ? 0x5 : (E4M3 ? 0x76 : 0x77);
    const uint32_t blocksPerRow = (tiling.n + LEVEL0_COLS - 1) / LEVEL0_COLS;
    const uint32_t mxBlocks = tiling.n / MX_COLS;
    const uint32_t mxStride = (mxBlocks + 1) / 2 * 2; // E8M0 output stores pairs.
    const uint32_t rotations = std::max(tiling.groupCount, 1U) * tiling.rotations;
    const size_t yStride = FP4 ? tiling.n / 2 : tiling.n;
    GmBuffer x(tiling.m * tiling.n * sizeof(InputType_));
    GmBuffer rotation(rotations * tiling.k * tiling.k * sizeof(InputType_));
    GmBuffer groupList(groups.size() * sizeof(int64_t));
    GmBuffer y(tiling.m * yStride);
    GmBuffer scale0(tiling.m * blocksPerRow * sizeof(float));
    GmBuffer scale1(tiling.m * mxStride);
    for (auto* ptr : {x.Data(), rotation.Data(), groupList.Data(), y.Data(), scale0.Data(), scale1.Data()}) {
        ASSERT_NE(ptr, nullptr);
    }
    if constexpr (Grouped_) {
        std::memcpy(groupList.Data(), groups.data(), groups.size() * sizeof(int64_t));
    }
    // Signed diagonal rotations make the exact product observable by group and K segment.
    auto* weights = reinterpret_cast<InputType_*>(rotation.Data());
    std::fill_n(weights, rotations * tiling.k * tiling.k, InputType_(0.0f));
    for (uint32_t matrix = 0; matrix < rotations; ++matrix) {
        for (uint32_t i = 0; i < tiling.k; ++i) {
            weights[(matrix * tiling.k + i) * tiling.k + i] = InputType_((matrix + i) % 3 == 0 ? -1.0f : 1.0f);
        }
    }
    std::vector<uint8_t> expectedY(tiling.m * yStride, SENTINEL);
    std::vector<uint8_t> expectedScale0(tiling.m * blocksPerRow * sizeof(float), SENTINEL);
    std::vector<uint8_t> expectedScale1(tiling.m * mxStride, SENTINEL);
    auto* input = reinterpret_cast<InputType_*>(x.Data());
    for (uint32_t row = 0; row < tiling.m; ++row) {
        for (uint32_t col = 0; col < tiling.n; ++col) {
            const uint32_t block = col / LEVEL0_COLS;
            const float peak = (FP4 ? 6.0f : 7.0f) * (1U << ((row + block) % 3));
            const bool smallMx = (col / MX_COLS) % 2 != 0;
            const bool odd = col % 2 != 0;
            input[row * tiling.n + col] = InputType_(peak * (smallMx ? 0.5f : 1.0f) * (odd ? -0.5f : 1.0f));
            if (rowOwners[row] < 0) {
                continue; // groupList covers only a prefix. All three outputs retain the sentinel here.
            }
            if (col % LEVEL0_COLS == 0) {
                const float s0 = (tiling.clamp ? 0.5f * peak : peak) / MAX_FINITE;
                std::memcpy(expectedScale0.data() + (row * blocksPerRow + block) * sizeof(float), &s0, sizeof(s0));
            }
            // Each even MX block reaches the Level0 maximum; odd blocks reach exactly half.
            expectedScale1[row * mxStride + col / MX_COLS] = smallMx ? 126 : 127;
            const uint32_t matrix = rowOwners[row] * tiling.rotations + (tiling.rotations == 1 ? 0 : col / tiling.k);
            const bool negative = odd != ((matrix + col % tiling.k) % 3 == 0);
            // With alpha=0.5 both magnitudes reach the per-MX clipping limit.
            const uint8_t magnitude = odd && !tiling.clamp ? HALF_CODE : FULL_CODE;
            const uint8_t code = magnitude | (negative ? (FP4 ? 0x08 : 0x80) : 0);
            if constexpr (FP4) {
                auto& byte = expectedY[row * yStride + col / 2];
                byte = odd ? static_cast<uint8_t>(byte | (code << 4)) : code;
            } else {
                expectedY[row * yStride + col] = code;
            }
        }
        if (rowOwners[row] >= 0 && mxBlocks != mxStride) {
            expectedScale1[row * mxStride + mxBlocks] = 0;
        }
    }
    Buffers buffers{x.Data(),      rotation.Data(), Grouped_ ? groupList.Data() : nullptr, y.Data(), scale0.Data(),
                    scale1.Data(), nullptr};
    tiling.useFoldedPanels = Folded_;
    auto entry = KernelEntry<InputType_, OutputType_, Grouped_, false>;
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ASSERT_TRUE(KERNEL_RUN_KF(entry, CORES, tiling, buffers));
    y.CheckBytes(expectedY, "y");
    scale0.CheckBytes(expectedScale0, "FP32 Level0 scales");
    scale1.CheckBytes(expectedScale1, "E8M0 Level1 scales");
    y.CheckGuards();
    scale0.CheckGuards();
    scale1.CheckGuards();
}

TEST(RotateDualLevelQuantOutputTest, NormalFp4PerColumnAndSharedRotations)
{
    CheckQuantized<bfloat16_t, fp4x2_e2m1_t, false, false>({3, 544, 32, 16, 17, 1, 0, 0, true}, {}, {0, 0, 0});
    CheckQuantized<half, fp4x2_e2m1_t, false, false>({4, 1024, 128, 16, 1, 2, 0, 0}, {}, {0, 0, 0, 0});
}

TEST(RotateDualLevelQuantOutputTest, NormalFoldedFp4WritesOriginalRowsAndScales)
{
    CheckQuantized<half, fp4x2_e2m1_t, false, true>({10, 1536, 128, 16, 1, 2, 0, 0}, {}, std::vector<int>(10, 0));
    CheckQuantized<bfloat16_t, fp4x2_e2m1_t, false, true>({17, 32, 32, 16, 1, 1, 0, 0}, {}, std::vector<int>(17, 0));
}

TEST(RotateDualLevelQuantOutputTest, GroupSharedFp4OddTailAndUnwrittenSuffix)
{
    const CaseTiling tiling{8, 1536, 64, 64, 1, 2, 3, 1};
    const std::vector<int64_t> groups{3, 0, 3};
    const std::vector<int> rowOwners{0, 0, 0, 2, 2, 2, -1, -1};
    CheckQuantized<bfloat16_t, fp4x2_e2m1_t, true, true>(tiling, groups, rowOwners);
    CheckQuantized<bfloat16_t, fp4x2_e2m1_t, true, false>(tiling, groups, rowOwners);
}

TEST(RotateDualLevelQuantOutputTest, Fp8CompletePerBlockRotationsAndMxPadding)
{
    CheckQuantized<half, fp8_e4m3fn_t, true, false>({4, 544, 32, 16, 17, 2, 3, 0}, {1, 1, 3}, {0, 2, 2, -1});
    CheckQuantized<bfloat16_t, fp8_e5m2_t, false, false>({3, 768, 256, 16, 3, 1, 0, 0}, {}, {0, 0, 0});
}

template <class OutputType_>
void CheckMixedFp8NormalizationRows()
{
    // One Cube tile, one bank per AIV. Each AIV sees the entire sequence in one callback.
    constexpr std::array<float, 8> ROW_PEAKS{7.0f, 0x1p-33f, 14.0f, 0x1p33f, 0.0f, 28.0f, 0x1p-40f, 56.0f};
    constexpr uint32_t ROWS = AIV_COUNT * ROW_PEAKS.size();
    constexpr uint32_t K = 64;
    constexpr uint32_t MX_GROUPS = LEVEL0_COLS / MX_COLS;
    constexpr CaseTiling TILING{ROWS, LEVEL0_COLS, K, ROWS, 1, 1, 0, 0};
    constexpr bool E4M3 = std::is_same_v<OutputType_, fp8_e4m3fn_t>;
    constexpr float MAX_FINITE = E4M3 ? 448.0f : 57344.0f;
    constexpr uint8_t FULL_CODE = E4M3 ? 0x7e : 0x7b;
    constexpr uint8_t HALF_CODE = E4M3 ? 0x76 : 0x77;

    GmBuffer x(ROWS * LEVEL0_COLS * sizeof(bfloat16_t));
    GmBuffer rotation(K * K * sizeof(bfloat16_t));
    GmBuffer y(ROWS * LEVEL0_COLS);
    GmBuffer scale0(ROWS * sizeof(float));
    GmBuffer scale1(ROWS * MX_GROUPS);
    for (auto* ptr : {x.Data(), rotation.Data(), y.Data(), scale0.Data(), scale1.Data()}) {
        ASSERT_NE(ptr, nullptr);
    }
    auto* weights = reinterpret_cast<bfloat16_t*>(rotation.Data());
    std::fill_n(weights, K * K, bfloat16_t(0.0f));
    for (uint32_t i = 0; i < K; ++i) {
        weights[i * K + i] = bfloat16_t(1.0f);
    }

    auto* input = reinterpret_cast<bfloat16_t*>(x.Data());
    std::vector<uint8_t> expectedY(ROWS * LEVEL0_COLS);
    std::vector<uint8_t> expectedScale0(ROWS * sizeof(float));
    std::vector<uint8_t> expectedScale1(ROWS * MX_GROUPS);
    for (uint32_t row = 0; row < ROWS; ++row) {
        const float peak = ROW_PEAKS[row % ROW_PEAKS.size()];
        const float level0Scale = peak / MAX_FINITE;
        std::memcpy(expectedScale0.data() + row * sizeof(float), &level0Scale, sizeof(float));
        if (peak == 0.0f) {
            std::fill_n(input + row * LEVEL0_COLS, LEVEL0_COLS, bfloat16_t(0.0f));
            continue; // Both FP8 values and E8M0 scales in this row have code zero.
        }
        for (uint32_t group = 0; group < MX_GROUPS; ++group) {
            // After Level0 normalization the group maximum is MAX_FINITE or half of it.
            // The corresponding E8M0 scales are 1 and 1/2 (biased exponents 127 and 126).
            const bool halfGroup = (group + row) % 2 != 0;
            const float groupPeak = halfGroup ? peak * 0.5f : peak;
            expectedScale1[row * MX_GROUPS + group] = halfGroup ? 126 : 127;
            for (uint32_t col = 0; col < MX_COLS; ++col) {
                const size_t idx = row * LEVEL0_COLS + group * MX_COLS + col;
                const bool negativeHalf = (col + row) % 2 != 0;
                input[idx] = bfloat16_t(negativeHalf ? -0.5f * groupPeak : groupPeak);
                expectedY[idx] = negativeHalf ? (0x80 | HALF_CODE) : FULL_CODE;
            }
        }
    }
    // A single tiny element in an otherwise ordinary row also requires exact normalization.
    // Its MX group retains its maximum, and this positive element rounds to zero in both FP8 formats.
    constexpr size_t LAST_IN_FIRST_AIV = ROW_PEAKS.size() * LEVEL0_COLS - 1;
    input[LAST_IN_FIRST_AIV] = bfloat16_t(0x1p-40f);
    expectedY[LAST_IN_FIRST_AIV] = 0;

    Buffers buffers{x.Data(), rotation.Data(), nullptr, y.Data(), scale0.Data(), scale1.Data(), nullptr};
    auto entry = KernelEntry<bfloat16_t, OutputType_, false, false>;
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ASSERT_TRUE(KERNEL_RUN_KF(entry, CORES, TILING, buffers));
    y.CheckBytes(expectedY, "y");
    scale0.CheckBytes(expectedScale0, "FP32 Level0 scales");
    scale1.CheckBytes(expectedScale1, "E8M0 Level1 scales");
    y.CheckGuards();
    scale0.CheckGuards();
    scale1.CheckGuards();
}

TEST(RotateDualLevelQuantOutputTest, Fp8E4M3MixedNormalizationRowsInOneBank)
{
    CheckMixedFp8NormalizationRows<fp8_e4m3fn_t>();
}

TEST(RotateDualLevelQuantOutputTest, Fp8E5M2MixedNormalizationRowsInOneBank)
{
    CheckMixedFp8NormalizationRows<fp8_e5m2_t>();
}
#endif
} // namespace
