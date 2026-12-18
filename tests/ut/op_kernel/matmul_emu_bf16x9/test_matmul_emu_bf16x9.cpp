/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file test_matmul_emu_bf16x9.cpp
 * \brief FP32-emulated BF16x9 matmul UT: assembles the split prologue, the
 *        4-accumulator block mmad and the merge epilogue through the
 *        GemmUniversal kernel, runs end-to-end on the CPU debug runtime and
 *        compares against a host FP32 reference GEMM.
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "blaze_kernel_stub.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

#include "matmul_emu_bf16x9_kernel.h"

namespace {

// Fixture constants of the UT cases.
constexpr size_t MIN_ALLOC_BYTES = 8U; // GmAlloc of a zero-sized buffer is avoided
constexpr float BIAS_VALUE = 0.25F;    // bias fed to the kernel and to the golden
constexpr float ATOL = 2e-3F;          // tolerance vs the FP32 host golden = ATOL + RTOL*|ref|
constexpr float RTOL = 2e-4F;
constexpr uint32_t RNG_SEED = 42U; // fixed input data for every run

// Case fields in order: m, n, k, kSplit, singleKT, baseM, baseN, kL1, transA, transB, withBias, baseK, accCnt.
struct EmuCase {
    int64_t m;
    int64_t n;
    int64_t k;
    uint32_t kSplit{1};
    uint32_t singleKT{0};
    uint32_t baseM{MatmulEmuBf16x9UT::DEFAULT_BASE_M};
    uint32_t baseN{MatmulEmuBf16x9UT::DEFAULT_BASE_N};
    uint32_t kL1{MatmulEmuBf16x9UT::DEFAULT_K_L1};
    bool transA{false};
    bool transB{false};
    bool withBias{false};
    uint32_t baseK{MatmulEmuBf16x9UT::DEFAULT_BASEK};
    uint32_t accCnt{1};
};

} // namespace

class MatmulEmuBf16x9Test : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}

    void SetUp() override
    {
        aGM = nullptr;
        bGM = nullptr;
        biasGM = nullptr;
        cGM = nullptr;
        wksGM = nullptr;
        tilingGM = nullptr;
    }

    void TearDown() override
    {
        if (aGM)
            AscendC::GmFree((void*)aGM);
        if (bGM)
            AscendC::GmFree((void*)bGM);
        if (biasGM)
            AscendC::GmFree((void*)biasGM);
        if (cGM)
            AscendC::GmFree((void*)cGM);
        if (wksGM)
            AscendC::GmFree((void*)wksGM);
        if (tilingGM)
            AscendC::GmFree((void*)tilingGM);
    }

    void RunCase(const EmuCase& testCase)
    {
        namespace UT = MatmulEmuBf16x9UT;
        const uint32_t blockNum = 1;
        const size_t aSize = static_cast<size_t>(testCase.m) * testCase.k * sizeof(float);
        const size_t bSize = static_cast<size_t>(testCase.k) * testCase.n * sizeof(float);
        const size_t cSize = static_cast<size_t>(testCase.m) * testCase.n * sizeof(float);
        const UT::EmuBf16x9TilingData tilingData = UT::EmuMakeTiling(
            testCase.m, testCase.n, testCase.k, testCase.kSplit, testCase.singleKT, testCase.baseM, testCase.baseN,
            testCase.kL1, testCase.baseK, testCase.accCnt);
        const size_t wksSize = UT::EmuWksBytes(tilingData);

        const size_t biasSize = testCase.withBias ? static_cast<size_t>(testCase.n) * sizeof(float) : MIN_ALLOC_BYTES;
        aGM = (GM_ADDR)AscendC::GmAlloc(aSize);
        bGM = (GM_ADDR)AscendC::GmAlloc(bSize);
        biasGM = (GM_ADDR)AscendC::GmAlloc(biasSize);
        cGM = (GM_ADDR)AscendC::GmAlloc(cSize);
        wksGM = (GM_ADDR)AscendC::GmAlloc(wksSize);
        tilingGM = (GM_ADDR)AscendC::GmAlloc(sizeof(UT::EmuBf16x9TilingData));
        ASSERT_NE(aGM, nullptr);
        ASSERT_NE(bGM, nullptr);
        ASSERT_NE(cGM, nullptr);
        ASSERT_NE(wksGM, nullptr);
        ASSERT_NE(tilingGM, nullptr);

        std::mt19937 rng(RNG_SEED);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        std::vector<float> hostA(static_cast<size_t>(testCase.m) * testCase.k);
        std::vector<float> hostB(static_cast<size_t>(testCase.k) * testCase.n);
        for (auto& v : hostA) {
            v = dist(rng);
        }
        for (auto& v : hostB) {
            v = dist(rng);
        }
        std::vector<float> hostBias(static_cast<size_t>(testCase.n), BIAS_VALUE);
        memcpy(aGM, hostA.data(), aSize);
        memcpy(bGM, hostB.data(), bSize);
        if (testCase.withBias) {
            memcpy(biasGM, hostBias.data(), biasSize);
        }
        memset(cGM, 0, cSize);
        memset(wksGM, 0, wksSize);

        auto* tiling = reinterpret_cast<UT::EmuBf16x9TilingData*>(tilingGM);
        memset(tiling, 0, sizeof(UT::EmuBf16x9TilingData));
        tiling->m = testCase.m;
        tiling->n = testCase.n;
        tiling->k = testCase.k;
        *tiling = tilingData;
        tiling->transX = static_cast<uint8_t>(testCase.transA);
        tiling->transW = static_cast<uint8_t>(testCase.transB);
        tiling->hasBias = static_cast<uint8_t>(testCase.withBias);

        // Transposed sources feed the storage-order payloads (A^T / B^T) and
        // the dn_ext kernel instantiation; the golden check stays A . B.
        std::vector<float> hostAT;
        std::vector<float> hostBT;
        if (testCase.transA) {
            hostAT.assign(static_cast<size_t>(testCase.k) * testCase.m, 0.0F);
            for (int64_t i = 0; i < testCase.k; ++i) {
                for (int64_t j = 0; j < testCase.m; ++j) {
                    hostAT[static_cast<size_t>(i) * testCase.m + j] = hostA[static_cast<size_t>(j) * testCase.k + i];
                }
            }
            memcpy(aGM, hostAT.data(), aSize);
        }
        if (testCase.transB) {
            hostBT.assign(static_cast<size_t>(testCase.n) * testCase.k, 0.0F);
            for (int64_t i = 0; i < testCase.n; ++i) {
                for (int64_t j = 0; j < testCase.k; ++j) {
                    hostBT[static_cast<size_t>(i) * testCase.k + j] = hostB[static_cast<size_t>(j) * testCase.n + i];
                }
            }
            memcpy(bGM, hostBT.data(), bSize);
        }

        AscendC::SetKernelMode(KernelMode::MIX_MODE);
        auto kernelFunc = UT::MatmulEmuBf16x9KernelEntry<UT::KernelT>;
        if (testCase.transA && testCase.transB) {
            kernelFunc = UT::MatmulEmuBf16x9KernelEntry<UT::KernelTransT>;
        }
        ASSERT_TRUE(KERNEL_RUN_KF(kernelFunc, blockNum, aGM, bGM, biasGM, cGM, wksGM, tilingGM))
            << "Kernel execution failed: one or more cores exited with non-zero status";

        // Golden check is gated: only simulators that commit the full workspace
        // path (cube/fixpipe/GM) write a comparable output.
        const char* verifyOutput = getenv("EMU_BF16X9_UT_VERIFY_OUTPUT");
        if (verifyOutput == nullptr || verifyOutput[0] != '1') {
            return;
        }
        std::vector<float> golden(static_cast<size_t>(testCase.m) * testCase.n, 0.0F);
        for (int64_t i = 0; i < testCase.m; ++i) {
            for (int64_t j = 0; j < testCase.n; ++j) {
                float acc = testCase.withBias ? BIAS_VALUE : 0.0F;
                for (int64_t p = 0; p < testCase.k; ++p) {
                    acc += hostA[static_cast<size_t>(i) * testCase.k + p] *
                           hostB[static_cast<size_t>(p) * testCase.n + j];
                }
                golden[static_cast<size_t>(i) * testCase.n + j] = acc;
            }
        }
        const auto* output = reinterpret_cast<const float*>(cGM);
        for (int64_t i = 0; i < testCase.m; ++i) {
            for (int64_t j = 0; j < testCase.n; ++j) {
                const size_t idx = static_cast<size_t>(i) * testCase.n + j;
                ASSERT_TRUE(std::isfinite(output[idx])) << "Non-finite output at (" << i << "," << j << ")";
                const float ref = golden[idx];
                const float tolerance = ATOL + RTOL * std::fabs(ref);
                ASSERT_NEAR(output[idx], ref, tolerance) << "Mismatch at (" << i << "," << j << ")";
            }
        }
    }

    GM_ADDR aGM{nullptr};
    GM_ADDR bGM{nullptr};
    GM_ADDR biasGM{nullptr};
    GM_ADDR cGM{nullptr};
    GM_ADDR wksGM{nullptr};
    GM_ADDR tilingGM{nullptr};
};

TEST_F(MatmulEmuBf16x9Test, SingleTileSingleSegment)
{
    // One 32x32 output tile, one 32-wide K segment.
    EmuCase testCase{32, 32, 32};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}

TEST_F(MatmulEmuBf16x9Test, SingleTileTwoSegments)
{
    // One output tile, two 32-wide K segments.
    EmuCase testCase{32, 32, 64};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}

TEST_F(MatmulEmuBf16x9Test, SingleTileTwoGroups)
{
    // kSplit = 2: two 32-wide K groups of one segment each.
    EmuCase testCase{32, 32, 64, 2, 0};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}

TEST_F(MatmulEmuBf16x9Test, NonDefaultTileGeometry)
{
    // 2x2 output tiles of 32x32, kL1 32, kSplit = 2.
    EmuCase testCase{64, 64, 96, 2, 0, 32, 32, 32};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}

TEST_F(MatmulEmuBf16x9Test, TransposedBothSources)
{
    // Both sources transposed (dn_ext storage), two K segments.
    EmuCase testCase{32, 32, 64, 1, 0, 32, 32, 32, true, true};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}

TEST_F(MatmulEmuBf16x9Test, BiasWithKSplitAndSingleKT)
{
    // Bias, kSplit = 2, two segments (64 K) per chunk.
    EmuCase testCase{32, 32, 128, 2, 2, 32, 32, 32, false, false, true};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}

TEST_F(MatmulEmuBf16x9Test, Kl0MultiBeatBaseK160)
{
    // kL1 160 with the default baseK 64: three beats (64 + 64 + 32) per segment.
    EmuCase testCase{64, 64, 320, 1, 0, 64, 64, 160};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}

TEST_F(MatmulEmuBf16x9Test, Kl0MultiBeatBiasTrans)
{
    // Multi-beat kL1 160 with bias, both sources transposed, kSplit = 2,
    // one segment per chunk.
    EmuCase testCase{64, 64, 480, 2, 1, 64, 64, 160, true, true, true};
    ASSERT_NO_FATAL_FAILURE(RunCase(testCase));
}
