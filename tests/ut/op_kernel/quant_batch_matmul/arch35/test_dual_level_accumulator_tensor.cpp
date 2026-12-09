/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include "gtest/gtest.h"
#include "blaze_kernel_stub.h"
#include "kernel_ut_runner.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "qbmm_cpu_debug_stub.h"
#include "blaze/epilogue/block/block_epilogue_dual_level_scale.h"

namespace DualLevelAccumulatorTensorUT {
struct Result {
    uint64_t slotBytes;
    uint64_t tailSlotBytes;
    int64_t rows;
    int64_t cols;
    int64_t rowPitch;
    int64_t sliceRowPitch;
};

template <int64_t PartialCols>
__global__ __aicore__ void InspectAccumulatorTensors(GM_ADDR output)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        // PR594 requires runtime UB layout initialization on AIC before requesting views.
        Blaze::Epilogue::Block::BlockEpilogueDualLevelScale<half> epilogue;
        epilogue.template Init<128, PartialCols, 2, 2>({nullptr, nullptr, nullptr, nullptr, 256, 256, 256, 2});
        auto ping = epilogue.GetAccumulatorTensor({128, PartialCols, 0, 1});
        auto pong = epilogue.GetAccumulatorTensor({128, PartialCols, 1, 1});
        auto tailPing = epilogue.GetAccumulatorTensor({17, 33, 0, 1});
        auto tailPong = epilogue.GetAccumulatorTensor({17, 33, 1, 1});
        auto slice = pong.slice(asc::te::make_coord(0L, 0L), asc::te::make_shape(18L, 64L));
        auto* result = reinterpret_cast<Result*>(output);
        *result = {
            reinterpret_cast<uint64_t>(pong.data().get()) - reinterpret_cast<uint64_t>(ping.data().get()),
            reinterpret_cast<uint64_t>(tailPong.data().get()) - reinterpret_cast<uint64_t>(tailPing.data().get()),
            asc::te::get<1>(asc::te::get<0>(tailPong.layout().shape())),
            asc::te::get<1>(asc::te::get<1>(tailPong.layout().shape())),
            asc::te::get<1>(asc::te::get<0>(tailPong.layout().stride())),
            asc::te::get<1>(asc::te::get<0>(slice.layout().stride()))};
    }
}

template <int64_t PartialCols>
void CheckAccumulatorTensors(uint64_t expectedSlotBytes, int64_t expectedTailRows)
{
    auto output = reinterpret_cast<GM_ADDR>(AscendC::GmAlloc(sizeof(Result)));
    ASSERT_NE(output, nullptr);
    std::memset(output, 0, sizeof(Result));
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    auto entry = InspectAccumulatorTensors<PartialCols>;
    const bool ran = KERNEL_RUN_KF(entry, 1, output);
    if (ran) {
        const auto& result = *reinterpret_cast<const Result*>(output);
        EXPECT_EQ(result.slotBytes, expectedSlotBytes);
        EXPECT_EQ(result.tailSlotBytes, expectedSlotBytes);
        EXPECT_EQ(result.rows, expectedTailRows);
        EXPECT_EQ(result.cols, PartialCols);
        EXPECT_EQ(result.rowPitch, PartialCols);
        EXPECT_EQ(result.sliceRowPitch, PartialCols);
    }
    AscendC::GmFree(output);
    EXPECT_TRUE(ran);
}

TEST(DualLevelAccumulatorTensor, SplitMUsesPerAivCapacityAndFixedTailPitch) { CheckAccumulatorTensors<128>(32768, 18); }

TEST(DualLevelAccumulatorTensor, ConfiguredRegisterWidthUsesFixedTailPitch) { CheckAccumulatorTensors<64>(16384, 18); }
} // namespace DualLevelAccumulatorTensorUT
