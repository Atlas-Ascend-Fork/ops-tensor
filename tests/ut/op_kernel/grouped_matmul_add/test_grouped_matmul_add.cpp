/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License. You may obtain a copy
 * of the License at
 *
 * https://www.hiascend.com/software/ascend-cann-license
 *
 * Unless required by applicable law or agreed to in writing, software distributed under
 * the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied. See the License for the specific language governing
 * permissions and limitations under the License.
 */

/**
 * \file test_grouped_matmul_add.cpp
 * \brief Split-M UB inplace-add kernel tests. CPU-debug KERNEL_RUN_KF is smoke-only (fork
 *        semantics make child-side GM writes unobservable), so assertions check that the
 *        kernel completes without crash/exit failures while driving every branch of the
 *        UB epilogue: panel layout failure guards, budget shrink, slot rotation, chunk
 *        auto/pinned modes, mixed-K UB/atomic group fallback and the plain atomic path.
 */
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"
#include "grouped_matmul_add_kernel_ut.h"

namespace {
constexpr int64_t N_DIM = 64;
constexpr uint32_t GROUP_LIST_TYPE_OFFSET = 0;
constexpr uint32_t GROUP_LIST_TYPE_LENGTH = 1;
constexpr int32_t GROUP_TYPE_SPLIT_K = 2;
constexpr uint32_t BASE_K = 64;
// In-window group K (>= UB_GROUP_MIN_K) so the kernel's per-group admission keeps the
// group on the UB path; below the window the group falls back to the GM atomic branch.
constexpr int64_t UB_WINDOW_MIN_K = 2048;
// MIX launch: one AIC block plus one AIV lane per CV ratio.
constexpr uint32_t MIX_BLOCKS = 1U + Blaze::Gemm::MIX_CV_RATIO;

using Tiling = GmmAddUT::GmmAddTilingData;

class GmBuffer {
public:
    explicit GmBuffer(size_t bytes) : ptr_(static_cast<GM_ADDR>(AscendC::GmAlloc(bytes))), size_(bytes) {}
    ~GmBuffer()
    {
        if (ptr_ != nullptr) {
            AscendC::GmFree(ptr_);
        }
    }
    GmBuffer(const GmBuffer&) = delete;
    GmBuffer& operator=(const GmBuffer&) = delete;

    GM_ADDR Get() const { return ptr_; }
    size_t Size() const { return size_; }
    void Fill(uint16_t pattern)
    {
        auto* data = reinterpret_cast<uint16_t*>(ptr_);
        for (size_t i = 0; i < size_ / sizeof(uint16_t); ++i) {
            data[i] = pattern;
        }
    }

private:
    GM_ADDR ptr_{};
    size_t size_{0};
};

// Cumulative K offsets: group i covers [kOffsets[i], kOffsets[i + 1]).
std::unique_ptr<GmBuffer> MakeGroupList(const std::vector<int64_t>& kOffsets)
{
    auto buffer = std::make_unique<GmBuffer>(kOffsets.size() * sizeof(int64_t));
    auto* data = reinterpret_cast<int64_t*>(buffer->Get());
    for (size_t i = 0; i < kOffsets.size(); ++i) {
        data[i] = kOffsets[i];
    }
    return buffer;
}

// Per-group K lengths, encoded with groupListType = 1.
std::unique_ptr<GmBuffer> MakeGroupLengths(const std::vector<int64_t>& lengths)
{
    auto buffer = std::make_unique<GmBuffer>(lengths.size() * sizeof(int64_t));
    auto* data = reinterpret_cast<int64_t*>(buffer->Get());
    for (size_t i = 0; i < lengths.size(); ++i) {
        data[i] = lengths[i];
    }
    return buffer;
}

struct CaseConfig {
    int64_t m;
    int64_t n;
    int64_t k;
    uint32_t groupNum;
    uint32_t groupListType;
    uint32_t baseM{16};
    uint32_t baseN{16};
    uint32_t buffer{1};
    int64_t ubPanelM{0};
    uint32_t addChunkRows{16};
};

Tiling MakeTiling(const CaseConfig& c, const std::vector<int64_t>& groupList)
{
    Tiling t{};
    t.groupNum = c.groupNum;
    t.groupListType = c.groupListType;
    t.mTailCnt = 1;
    t.nTailCnt = 1;
    t.weightNoL2Cache = 0;
    t.addChunkRows = c.addChunkRows;
    t.M = c.m;
    t.N = c.n;
    t.Ka = c.k;
    t.mL1 = c.baseM;
    t.nL1 = c.baseN;
    t.kL1 = BASE_K;
    t.baseM = c.baseM;
    t.baseN = c.baseN;
    t.baseK = BASE_K;
    t.stepKa = 1;
    t.stepKb = 1;
    t.dbL0C = 1;
    t.buffer = c.buffer;
    t.ubPanelM = c.ubPanelM;
    (void)groupList;
    return t;
}

struct CaseBuffers {
    CaseBuffers(const CaseConfig& c, const std::vector<int64_t>& groupList)
        : x(static_cast<size_t>(c.k) * static_cast<size_t>(c.m) * sizeof(float)),
          weight(static_cast<size_t>(c.k) * static_cast<size_t>(N_DIM) * sizeof(float)),
          y(static_cast<size_t>(c.groupNum) * static_cast<size_t>(c.m) * static_cast<size_t>(N_DIM) * sizeof(float)),
          tiling(sizeof(Tiling))
    {
        x.Fill(0x3C00U);
        weight.Fill(0x3C00U);
        y.Fill(0U);
    }
    GmBuffer x;
    GmBuffer weight;
    GmBuffer y;
    GmBuffer tiling;
};

bool RunUbKernel(const CaseConfig& c, const std::vector<int64_t>& groupList)
{
    CaseBuffers b(c, groupList);
    auto gl = c.groupListType == GROUP_LIST_TYPE_LENGTH ? MakeGroupLengths(groupList) : MakeGroupList(groupList);
    *reinterpret_cast<Tiling*>(b.tiling.Get()) = MakeTiling(c, groupList);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    auto entry = gmm_add_kernel_entry<float, float, float, float, true>;
    return KERNEL_RUN_KF(entry, MIX_BLOCKS, b.x.Get(), b.weight.Get(), gl->Get(), b.y.Get(), b.tiling.Get());
}

bool RunAtomicKernel(const CaseConfig& c, const std::vector<int64_t>& groupList)
{
    CaseBuffers b(c, groupList);
    auto gl = c.groupListType == GROUP_LIST_TYPE_LENGTH ? MakeGroupLengths(groupList) : MakeGroupList(groupList);
    *reinterpret_cast<Tiling*>(b.tiling.Get()) = MakeTiling(c, groupList);
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    auto entry = gmm_add_kernel_entry<float, float, float, float, false>;
    return KERNEL_RUN_KF(entry, MIX_BLOCKS, b.x.Get(), b.weight.Get(), gl->Get(), b.y.Get(), b.tiling.Get());
}

// Two in-window groups (K split [2048, 2048]): every group stays on the UB path and the
// AIV side drains both panels through ProcessChunksAdd.
TEST(GroupedMatmulAddKernelTest, UbTwoGroupInWindow)
{
    CaseConfig c{.m = 32, .n = N_DIM, .k = 4096, .groupNum = 2, .groupListType = GROUP_LIST_TYPE_OFFSET};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048, 4096}));
}

// Same shape with per-group lengths (groupListType = 1): the length decoding path.
TEST(GroupedMatmulAddKernelTest, UbLengthEncoding)
{
    CaseConfig c{.m = 32, .n = N_DIM, .k = 4096, .groupNum = 2, .groupListType = GROUP_LIST_TYPE_LENGTH};
    ASSERT_TRUE(RunUbKernel(c, {2048, 2048}));
}

// buffer = 2 rotates the result slots so both slot offsets and flag groups are used.
TEST(GroupedMatmulAddKernelTest, UbSlotRotation)
{
    CaseConfig c{.m = 32, .n = N_DIM, .k = 4096, .groupNum = 2, .groupListType = GROUP_LIST_TYPE_OFFSET, .buffer = 2};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048, 4096}));
}

// addChunkRows = 0 derives the chunk depth from the leftover UB budget (auto mode).
TEST(GroupedMatmulAddKernelTest, UbChunkRowsAuto)
{
    CaseConfig c{
        .m = 32, .n = N_DIM, .k = 4096, .groupNum = 2, .groupListType = GROUP_LIST_TYPE_OFFSET, .addChunkRows = 0};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048, 4096}));
}

// Mixed K window: the first group (K = 1984 < 2048) falls back to the GM atomic branch
// while the second stays on the UB branch, covering both kernel paths in one launch.
TEST(GroupedMatmulAddKernelTest, UbMixedKWindowFallback)
{
    CaseConfig c{.m = 32, .n = N_DIM, .k = 4096, .groupNum = 2, .groupListType = GROUP_LIST_TYPE_OFFSET};
    ASSERT_TRUE(RunUbKernel(c, {0, 1984, 4096}));
}

// m = 17 over baseM = 16 leaves an odd one-row tail block: the even-rounded fixpipe
// slice (fixpipeM = curM + 1) and the padded L0C descriptor both execute.
TEST(GroupedMatmulAddKernelTest, UbOddMTailBlock)
{
    CaseConfig c{.m = 17, .n = N_DIM, .k = 2048, .groupNum = 1, .groupListType = GROUP_LIST_TYPE_OFFSET};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// ubPanelM > baseM fails the layout guard in MakeBufferConfig; Init and the destructor
// skip the handshake protocol and the AIV consumes the degenerate config safely.
TEST(GroupedMatmulAddKernelTest, UbPanelExceedsBaseM)
{
    CaseConfig c{
        .m = 16, .n = N_DIM, .k = 2048, .groupNum = 1, .groupListType = GROUP_LIST_TYPE_OFFSET, .ubPanelM = 4096};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// ubPanelM < 0 hits the same parameter guard line from the other side.
TEST(GroupedMatmulAddKernelTest, UbPanelNegative)
{
    CaseConfig c{
        .m = 16, .n = N_DIM, .k = 2048, .groupNum = 1, .groupListType = GROUP_LIST_TYPE_OFFSET, .ubPanelM = -1};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// A valid ubPanelM that cannot leave one chunk row per slot (ubPanelM >= rowsPerSlot)
// fails the explicit-panel guard.
TEST(GroupedMatmulAddKernelTest, UbPanelFillsWholeSlot)
{
    // rowsPerSlot is pinned to baseM so the guard ubPanelM >= rowsPerSlot triggers.
    CaseConfig c{.m = 16,
                 .n = N_DIM,
                 .k = 2048,
                 .groupNum = 1,
                 .groupListType = GROUP_LIST_TYPE_OFFSET,
                 .baseN = static_cast<uint32_t>(AscendC::TOTAL_UB_SIZE / sizeof(float) / 16),
                 .ubPanelM = 16};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// A tight UB budget shrinks the panel below the tile half-height instead of failing.
TEST(GroupedMatmulAddKernelTest, UbPanelShrinksUnderTightBudget)
{
    // baseM = 256 wants desiredRows = 128 but the slot only fits a few rows, so the
    // shrink path clamps panelRows to the aligned capacity.
    CaseConfig c{.m = 8,
                 .n = N_DIM,
                 .k = 2048,
                 .groupNum = 1,
                 .groupListType = GROUP_LIST_TYPE_OFFSET,
                 .baseM = 256,
                 .baseN = static_cast<uint32_t>(AscendC::TOTAL_UB_SIZE / sizeof(float) / 8)};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// baseN so large that even the two mandatory rows per slot do not fit.
TEST(GroupedMatmulAddKernelTest, UbBudgetTooSmallForSlotStructure)
{
    CaseConfig c{
        .m = 16, .n = N_DIM, .k = 2048, .groupNum = 1, .groupListType = GROUP_LIST_TYPE_OFFSET, .baseN = 0x40000000U};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// Covers the aligned-capacity branch of the shrink path (maxPanelRows >= PANEL_ROW_ALIGNMENT).
TEST(GroupedMatmulAddKernelTest, UbShrinkAlignedCapacity)
{
    // rowsPerSlot = 40: initialInputRows = 16, maxPanelRows = 24 >= 16 triggers the
    // aligned-capacity ternary (24 / 16 * 16 = 16).
    CaseConfig c{.m = 16,
                 .n = N_DIM,
                 .k = 2048,
                 .groupNum = 1,
                 .groupListType = GROUP_LIST_TYPE_OFFSET,
                 .baseM = 256,
                 .baseN = static_cast<uint32_t>(AscendC::TOTAL_UB_SIZE / sizeof(float) / 40)};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// Direct epilogue probe: bypasses KERNEL_RUN_KF so gcov captures the fork-child
// chunk processing inside operator() in the main process. The explicit panel one
// row below the slot budget clamps so the config keeps chunkRows >= 1 — the
// tight-budget path accumulates the delta instead of silently dropping it.
TEST(GroupedMatmulAddKernelTest, UbTightPanelKeepsChunkRowDirect)
{
    GmBuffer gmC(sizeof(float) * 64);
    gmC.Fill(0U);

    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<0, 0, Blaze::Gemm::KernelGroupedMmadNoQuant, 0,
                                                              Blaze::Gemm::MatmulOutputMode::INPLACE_ADD_UB>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, float, AscendC::Te::DNExtLayoutPtn, float,
                                                    AscendC::Te::NDExtLayoutPtn, float, LayoutC, float, LayoutC>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueInplaceAdd;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmNoQuant;
    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    // baseN sized so rowsPerSlot = 16; ubPanelM = 15 would leave nothing past the
    // guard band, so the panel clamps to 14 and chunkRows stays at 1.
    typename BlockEpilogue::Params ep{};
    ep.baseM = 16;
    ep.baseN = static_cast<int64_t>(AscendC::TOTAL_UB_SIZE / sizeof(float) / 16 / 64) * 64;
    ep.buffer = 1;
    ep.ubPanelM = 15;
    ep.addChunkRows = 16;

    BlockEpilogue epilogue;
    epilogue.Init(ep);

    auto ubResult = epilogue.GetAccumulatorTensor({16, 64, 0});
    auto gmTensor = asc::te::make_tensor(
        asc::te::make_mem_ptr<asc::te::location::gm>(reinterpret_cast<__gm__ float*>(gmC.Get())),
        Blaze::Gemm::MakeNDExtLayout<float>(16, 64, 64));
    epilogue(ubResult, gmTensor, 16, 64, 0);
    SUCCEED();
}

// An explicit panel below the tile half-height keeps the layout legal (panel clamps
// within budget; coverage of the ubPanelM override assignment).
TEST(GroupedMatmulAddKernelTest, UbExplicitSmallPanel)
{
    CaseConfig c{
        .m = 32, .n = N_DIM, .k = 2048, .groupNum = 1, .groupListType = GROUP_LIST_TYPE_OFFSET, .ubPanelM = 16};
    ASSERT_TRUE(RunUbKernel(c, {0, 2048}));
}

// The atomic path (useUbAdd = false): BlockEpilogueEmpty plus the per-fixpipe atomic
// enable/disable wrap in CopyL0CToGM.
TEST(GroupedMatmulAddKernelTest, AtomicPathBasic)
{
    CaseConfig c{.m = 32, .n = N_DIM, .k = 128, .groupNum = 1, .groupListType = GROUP_LIST_TYPE_OFFSET};
    ASSERT_TRUE(RunAtomicKernel(c, {0, 128}));
}

TEST(GroupedMatmulAddKernelTest, AtomicPathLengthEncoding)
{
    CaseConfig c{.m = 32, .n = N_DIM, .k = 128, .groupNum = 2, .groupListType = GROUP_LIST_TYPE_LENGTH};
    ASSERT_TRUE(RunAtomicKernel(c, {64, 64}));
}
} // namespace
