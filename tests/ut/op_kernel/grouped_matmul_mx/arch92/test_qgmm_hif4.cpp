/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "qgmm_hif4_test_utils.h"

TEST(QgmmHif4KernelTest, SplitMWithNdWeights)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::nd_ext_layout_ptn, asc::te::nd_ext_layout_ptn>(130);
}

TEST(QgmmHif4KernelTest, SplitMWithTransposedWeights)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::nd_ext_layout_ptn, asc::te::dn_ext_layout_ptn>(130);
}

TEST(QgmmHif4KernelTest, SplitKWithPaddedGroupScales)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>(128);
}

TEST(QgmmHif4KernelTest, SplitKWithOddKAndAOuter)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>(
        129, 1, false, false, {128, 128}, 128, 64);
}

TEST(QgmmHif4KernelTest, SplitKWithOddKAndBOuter)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>(
        129, 0, false, false, {128, 128}, 64, 128);
}

TEST(QgmmHif4KernelTest, SplitKWithShortOddKTail)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>(65);
}

TEST(QgmmHif4KernelTest, SplitKWithEvenUnalignedK)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>(130);
}

// SRS: count and cumulative lists use the same scale addressing, including empty M groups.
TEST(QgmmHif4KernelTest, SplitMOffsetGroupsWithEmptyMiddleAndBfloat16Output)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::nd_ext_layout_ptn, asc::te::nd_ext_layout_ptn, bfloat16_t>(
        130, 0, false, false, {31, 0, 34});
}

TEST(QgmmHif4KernelTest, SplitMTransposedWeightsWithEmptyFirstAndShortK)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::nd_ext_layout_ptn, asc::te::dn_ext_layout_ptn>(4, 1, false, false,
                                                                                                    {0, 65, 64});
}

TEST(QgmmHif4KernelTest, SplitKOffsetGroupsWithBfloat16Output)
{
    QgmmHif4Test::RunHif4Case<hifloat4x2_t, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn, bfloat16_t>(128, 0,
                                                                                                                false);
}
