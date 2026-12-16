/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <utility>
#include "qgmm_hif4_test_utils.h"

TEST(QgmmHif4KernelTest, MxA8Hif4WithTransposedNzWeightsAcrossScaleWindows)
{
    QgmmHif4Test::RunHif4Case<fp8_e4m3fn_t, asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn>(2112);
}

// X1/X5: unequal E8M0 half scales must survive both 2048-element scale-window transitions.
TEST(QgmmHif4KernelTest, MxA8Hif4DistinctHalfScalesAcrossTwoWindowsWithoutBias)
{
    // A = 0.5 keeps the largest mixed-weight result within FP16 range.
    QgmmHif4Test::RunHif4Case<fp8_e4m3fn_t, asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn, half,
                              QgmmHif4Test::Fp8Input::Half>(4160, 0, false, true);
}

TEST(QgmmHif4KernelTest, MxA8Hif4Bfloat16BiasWithEmptyMiddleAndTailRows)
{
    QgmmHif4Test::RunHif4Case<fp8_e4m3fn_t, asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn, bfloat16_t>(
        2112, 1, true, true, {1, 0, 65});
}

TEST(QgmmHif4KernelTest, MxA8Hif4DistinctHalfScalesInSingleK64Block)
{
    QgmmHif4Test::RunHif4Case<fp8_e4m3fn_t, asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn>(64, 1, false, true,
                                                                                                {64});
}

TEST(QgmmHif4KernelTest, MxA8Hif4KAndNTailsWithEmptyExpert)
{
    for (const auto& shape : {std::pair<int64_t, int64_t>{2, 15},
                              {32, 1},
                              {34, 17},
                              {64, 71},
                              {66, 128},
                              {66, 71},
                              {130, 70},
                              {2050, 17}}) {
        QgmmHif4Test::RunHif4Case<fp8_e4m3fn_t, asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn>(
            shape.first, 1, false, true, {1, 0, 65}, 128, 128, shape.second);
        QgmmHif4Test::RunHif4Case<fp8_e4m3fn_t, asc::te::nd_ext_layout_ptn, asc::te::zn_layout_ptn, bfloat16_t>(
            shape.first, 0, true, true, {1, 0, 65}, 128, 128, shape.second);
    }
}
