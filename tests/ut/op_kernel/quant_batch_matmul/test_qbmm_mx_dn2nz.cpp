/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING, BUT NOT LIMITED TO, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "blaze_kernel_stub.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "qbmm_mx.h"
#include "blaze/gemm/tile/tile_trait.h"

namespace {

static_assert(Blaze::Gemm::Tile::MxDn2NzTrait::SUPPORTED);

TEST(QbmmMxDn2NzSelectionTest, ChecksB8PackWithActualSourceStride)
{
    using MxType = fp8_e4m3fn_t;
    using DnLayout = asc::te::dn_ext_layout_ptn;
    using NdLayout = asc::te::nd_ext_layout_ptn;
    using Policy = Blaze::Gemm::MatmulWithScaleMx<Blaze::Gemm::NONE_FULL_LOAD_MODE, false,
                                                  Blaze::Gemm::KernelMmadWithScaleMxWithoutBatch>;
    using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, MxType, DnLayout, MxType, NdLayout, float, NdLayout, float,
                                               NdLayout>;
    const auto a128 = asc::te::make_frame_layout<asc::te::dn_ext_layout_ptn>(128UL, 768UL);
    const auto a143 = asc::te::make_frame_layout<asc::te::dn_ext_layout_ptn>(143UL, 768UL);
    const auto b48 = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(768UL, 48UL);
    const auto bOverlap = Blaze::Gemm::MakeNDExtLayout<fp8_e4m3fn_t>(768, 49, 48);
    const auto bZeroStride = Blaze::Gemm::MakeNDExtLayout<fp8_e4m3fn_t>(768, 48, 0);
    const auto b129 = asc::te::make_frame_layout<asc::te::nd_ext_layout_ptn>(768UL, 129UL);
    const auto aPlain128 = asc::te::make_frame_layout<asc::te::dn_layout_ptn>(128UL, 768UL);
    const auto bPlain48 = asc::te::make_frame_layout<asc::te::nd_layout_ptn>(768UL, 48UL);

    EXPECT_TRUE(Mmad::CanPackDn2NzB8<1>(128, a128));
    EXPECT_FALSE(Mmad::CanPackDn2NzB8<1>(48, a143));
    EXPECT_FALSE(Mmad::CanPackDn2NzB8<1>(143, a143));
    EXPECT_FALSE(Mmad::CanPackDn2NzB8<1>(0, a128));
    EXPECT_TRUE(Mmad::CanPackDn2NzB8<0>(48, b48));
    EXPECT_FALSE(Mmad::CanPackDn2NzB8<0>(47, b48));
    EXPECT_TRUE(Mmad::CanPackDn2NzB8<0>(49, bOverlap));
    EXPECT_FALSE(Mmad::CanPackDn2NzB8<0>(48, bZeroStride));
    EXPECT_FALSE(Mmad::CanPackDn2NzB8<0>(129, b129));
    EXPECT_TRUE(Mmad::CanPackDn2NzB8<1>(128, aPlain128));
    EXPECT_TRUE(Mmad::CanPackDn2NzB8<0>(48, bPlain48));
}

class GmBuffer {
public:
    explicit GmBuffer(size_t size) : addr_(static_cast<GM_ADDR>(AscendC::GmAlloc(size))) {}

    ~GmBuffer()
    {
        if (addr_ != nullptr) {
            AscendC::GmFree(addr_);
        }
    }

    GmBuffer(const GmBuffer&) = delete;
    GmBuffer& operator=(const GmBuffer&) = delete;

    GM_ADDR Get() const { return addr_; }

private:
    GM_ADDR addr_;
};

struct Dn2NzTileConfig {
    uint32_t m;
    uint32_t n;
    uint32_t baseK;
    uint32_t kL1;
    uint32_t baseN = 0;
    uint32_t k = 0;
};

struct Dn2NzTileSelection {
    uint64_t n;
    uint64_t previousL1Iterations;
    bool convertA;
    bool convertB;
};

struct Dn2NzTrace {
    static constexpr uint32_t MAX_TILES = 3;
    uint32_t count = 0;
    Dn2NzTileSelection tiles[MAX_TILES]{};
};

thread_local Dn2NzTrace* activeTrace = nullptr;

template <typename Block>
class ObservedDn2NzBlock : public Block {
public:
    template <typename TensorA, typename TensorB, typename TensorScaleA, typename TensorScaleB, typename TensorBias,
              typename TensorC>
    __aicore__ inline void operator()(const TensorA& a, const TensorB& b, const TensorScaleA& scaleA,
                                      const TensorScaleB& scaleB, const TensorBias& bias, const TensorC& out,
                                      const typename Block::BlockShape& shape)
    {
        const auto previousL1Iterations = this->abL1LoopCnt_;
        Block::operator()(a, b, scaleA, scaleB, bias, out, shape);
        const uint32_t index = activeTrace->count++;
        if (index < Dn2NzTrace::MAX_TILES) {
            const auto n = asc::te::get<Blaze::Gemm::IDX_N_TILEIDX>(shape);
            activeTrace->tiles[index] = {static_cast<uint64_t>(n), previousL1Iterations, this->dn2NzMTE2TransA_,
                                         this->dn2NzMTE2TransB_};
        }
    }
};

template <bool TransA, uint64_t FullLoadMode>
__global__ __aicore__ void ObserveMxDn2Nz(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR scaleAGM, GM_ADDR scaleBGM, GM_ADDR yGM,
                                          GM_ADDR tilingGM, GM_ADDR traceGM)
{
    if ASCEND_IS_AIV {
        return;
    }
    using MxType = fp8_e4m3fn_t;
    QBMMV3TilingData tiling{};
    std::memcpy(&tiling, tilingGM, sizeof(tiling));
    Dn2NzTrace trace{};
    activeTrace = &trace;
    QBMMUT::QBMMMxWithoutBatchWrapper<MxType, MxType, float, float, FullLoadMode, TransA, ObservedDn2NzBlock>(
        x1GM, x2GM, scaleAGM, scaleBGM, nullptr, yGM, tiling);
    activeTrace = nullptr;
    // CPU-debug only. The single AIC returns its trace through a separate GM buffer because the PV
    // memory stubs leave the matrix output unchanged.
    std::memcpy(traceGM, &trace, sizeof(trace));
}

template <bool TransA, uint64_t FullLoadMode = Blaze::Gemm::NONE_FULL_LOAD_MODE>
void RunMxDn2Nz(const Dn2NzTileConfig& config, Dn2NzTrace& trace)
{
    using MxType = fp8_e4m3fn_t;
    const auto m = config.m;
    const auto n = config.n;
    const auto kL1 = config.kL1;
    const auto k = config.k != 0 ? config.k : kL1;
    const size_t scaleKLen = Blaze::Gemm::MxScaleKLen<MxType>(k);
    const size_t x1Size = static_cast<size_t>(m) * k * sizeof(MxType);
    const size_t x2Size = static_cast<size_t>(n) * k * sizeof(MxType);
    const size_t scaleASize = m * scaleKLen * sizeof(AscendC::fp8_e8m0_t);
    const size_t scaleBSize = n * scaleKLen * sizeof(AscendC::fp8_e8m0_t);
    const size_t ySize = static_cast<size_t>(m) * n * sizeof(float);

    GmBuffer x1GM(x1Size);
    GmBuffer x2GM(x2Size);
    GmBuffer scaleAGM(scaleASize);
    GmBuffer scaleBGM(scaleBSize);
    GmBuffer yGM(ySize);
    GmBuffer tilingGM(sizeof(QBMMV3TilingData));
    GmBuffer traceGM(sizeof(trace));

    ASSERT_NE(x1GM.Get(), nullptr);
    ASSERT_NE(x2GM.Get(), nullptr);
    ASSERT_NE(scaleAGM.Get(), nullptr);
    ASSERT_NE(scaleBGM.Get(), nullptr);
    ASSERT_NE(yGM.Get(), nullptr);
    ASSERT_NE(tilingGM.Get(), nullptr);
    ASSERT_NE(traceGM.Get(), nullptr);

    std::memset(x1GM.Get(), 0, x1Size);
    std::memset(x2GM.Get(), 0, x2Size);
    std::memset(scaleAGM.Get(), 0x7f, scaleASize);
    std::memset(scaleBGM.Get(), 0x7f, scaleBSize);
    std::memset(yGM.Get(), 0, ySize);
    std::memset(traceGM.Get(), 0, sizeof(trace));

    QBMMV3TilingData tilingData{};
    tilingData.m = m;
    tilingData.n = n;
    tilingData.k = k;
    tilingData.baseM = static_cast<uint32_t>(Blaze::Gemm::Align32(m));
    tilingData.baseN = config.baseN != 0 ? config.baseN : static_cast<uint32_t>(Blaze::Gemm::Align32(n));
    tilingData.mTailTile = 1;
    tilingData.nTailTile = 1;
    tilingData.mBaseTailSplitCnt = 1;
    tilingData.nBaseTailSplitCnt = 1;
    tilingData.kAL1 = kL1;
    tilingData.kBL1 = kL1;
    tilingData.nBufferNum = 2;
    tilingData.baseM_qbmm = tilingData.baseM;
    // Keep the scheduler's logical N tile width, but reserve whole FP8 C0 blocks for B in L1.
    tilingData.baseN_qbmm = static_cast<uint32_t>(Blaze::Gemm::Align32(tilingData.baseN));
    tilingData.baseK_qbmm = config.baseK;
    tilingData.dbL0C = 1;
    tilingData.weightMustHitL2 = 1;
    std::memcpy(tilingGM.Get(), &tilingData, sizeof(tilingData));

    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    auto kernelFunc = ObserveMxDn2Nz<TransA, FullLoadMode>;
    const bool ok = ::KernelUT::RunAndCheck(kernelFunc, 1U, x1GM.Get(), x2GM.Get(), scaleAGM.Get(), scaleBGM.Get(),
                                            yGM.Get(), tilingGM.Get(), traceGM.Get());
    ASSERT_TRUE(ok) << "QBMM MX DN2NZ kernel execution failed";
    std::memcpy(&trace, traceGM.Get(), sizeof(trace));
}

template <bool TransA>
void ExpectSingleTile(const Dn2NzTileConfig& config, bool convertA, bool convertB)
{
    Dn2NzTrace trace;
    ASSERT_NO_FATAL_FAILURE(RunMxDn2Nz<TransA>(config, trace));
    ASSERT_EQ(trace.count, 1U);
    EXPECT_EQ(trace.tiles[0].n, config.n);
    EXPECT_EQ(trace.tiles[0].convertA, convertA);
    EXPECT_EQ(trace.tiles[0].convertB, convertB);
}

template <size_t NumTiles>
void ExpectNTileSelections(const Dn2NzTileConfig& config, const Dn2NzTileSelection (&expectedStreamed)[NumTiles])
{
    static_assert(NumTiles <= Dn2NzTrace::MAX_TILES);
    Dn2NzTrace streamed;
    Dn2NzTrace resident;
    ASSERT_NO_FATAL_FAILURE(RunMxDn2Nz<true>(config, streamed));
    ASSERT_NO_FATAL_FAILURE((RunMxDn2Nz<true, Blaze::Gemm::A_FULL_LOAD_MODE>(config, resident)));
    ASSERT_EQ(streamed.count, NumTiles);
    ASSERT_EQ(resident.count, NumTiles);
    for (size_t i = 0; i < NumTiles; ++i) {
        SCOPED_TRACE(i);
        const auto& expected = expectedStreamed[i];
        EXPECT_EQ(streamed.tiles[i].n, expected.n);
        EXPECT_EQ(resident.tiles[i].n, expected.n);
        EXPECT_EQ(streamed.tiles[i].previousL1Iterations, expected.previousL1Iterations);
        EXPECT_EQ(resident.tiles[i].previousL1Iterations, expected.previousL1Iterations);
        EXPECT_EQ(streamed.tiles[i].convertA, expected.convertA);
        // Full-load A keeps the layout written by the first tile. Both modes reload B on every tile.
        EXPECT_EQ(resident.tiles[i].convertA, expectedStreamed[0].convertA);
        EXPECT_EQ(streamed.tiles[i].convertB, expected.convertB);
        EXPECT_EQ(resident.tiles[i].convertB, expected.convertB);
    }
}

TEST(QbmmMxDn2NzSelectionTest, KeepsOriginalLayoutsBelowMte1Budget)
{
    ExpectSingleTile<true>({16, 32, 128, 384}, false, false);
}

TEST(QbmmMxDn2NzSelectionTest, KeepsOriginalLayoutsAtMte1Budget)
{
    // The current estimate counts 32 issues across four K subtiles.
    ExpectSingleTile<true>({16, 16, 64, 256}, false, false);
}

TEST(QbmmMxDn2NzSelectionTest, ConvertsOnlyAAboveMte1Budget)
{
    ExpectSingleTile<true>({16, 32, 128, 512}, true, false);
}

TEST(QbmmMxDn2NzSelectionTest, ConvertsOnlyBAboveMte1Budget)
{
    ExpectSingleTile<false>({32, 16, 128, 640}, false, true);
}

TEST(QbmmMxDn2NzSelectionTest, ConvertsSmallerOperandWhenSingleConversionFits)
{
    // Three K subtiles cost 30 copies before conversion and 21 after one conversion, with a budget of 26.
    constexpr Dn2NzTileSelection expectedA[] = {{48, 0, true, false}};
    ExpectNTileSelections({16, 48, 128, 384}, expectedA);
    // Both configured tile widths are 64, but the actual N tail is smaller than M.
    constexpr Dn2NzTileSelection expectedB[] = {{16, 0, false, true}};
    ExpectNTileSelections({48, 16, 128, 384, 64}, expectedB);
}

TEST(QbmmMxDn2NzSelectionTest, PrefersAForEqualTileWidths) { ExpectSingleTile<true>({48, 48, 128, 384}, true, false); }

TEST(QbmmMxDn2NzSelectionTest, ConvertsOneOperandAtSingleConversionBudget)
{
    // The configured window needs 32 copies, or 4 * (2 + 1 + 3) = 24 with only B converted.
    // K=64 runs one aligned L0 tile without advancing the scale offset by a non-aligned baseK.
    ExpectSingleTile<true>({48, 16, 96, 384, 32, 64}, false, true);
}

TEST(QbmmMxDn2NzSelectionTest, ConvertsOnlyPackableOperandsAboveBudget)
{
    // A 144-byte GM stride exceeds the B8 packing limit even when both matrix copies split.
    ExpectSingleTile<true>({144, 48, 128, 384}, false, true);
    ExpectSingleTile<true>({48, 144, 128, 384}, true, false);
    ExpectSingleTile<true>({144, 144, 128, 384}, false, false);
}

TEST(QbmmMxDn2NzSelectionTest, ConvertsBothWhenSingleConversionExceedsBudget)
{
    // Four K subtiles leave 24 copies, so even a single conversion costing 28 copies is insufficient.
    ExpectSingleTile<true>({16, 48, 128, 512}, true, true);
    ExpectSingleTile<true>({16, 16, 128, 640}, true, true);
}

TEST(QbmmMxDn2NzSelectionTest, RejectsNTailPackWithLargerSourceStride)
{
    const Dn2NzTileConfig config{16, 80, 128, 384, 32, 768};
    // Only the tail exceeds the 26-copy budget (21, 21, 30). B's 80-byte stride exceeds every tile width.
    constexpr Dn2NzTileSelection expectedStreamed[] = {
        {32, 0, false, false}, {32, 2, false, false}, {16, 4, true, false}};
    ExpectNTileSelections(config, expectedStreamed);
}

TEST(QbmmMxDn2NzSelectionTest, KeepsConvertedFullLoadAWhenNTailFitsBudget)
{
    const Dn2NzTileConfig config{16, 80, 128, 384, 48, 768};
    // The 48-column tile needs 30 copies. Its 32-column tail needs only 21, so only streamed A switches back.
    constexpr Dn2NzTileSelection expectedStreamed[] = {{48, 0, true, false}, {32, 2, false, false}};
    ExpectNTileSelections(config, expectedStreamed);
}

} // namespace
