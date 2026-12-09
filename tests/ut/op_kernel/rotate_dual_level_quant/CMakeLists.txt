# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Some tikicpulib versions cannot execute the MX vector stores. The scheduling tests run on those versions too.
option(ROTATE_DUAL_LEVEL_QUANT_UT_REAL_EPILOGUE
       "Verify all three quantized outputs on simulators with Cube/Fixpipe and MX support" OFF)
set(rdlq_ut_flags "")
if(ROTATE_DUAL_LEVEL_QUANT_UT_REAL_EPILOGUE)
    set(rdlq_ut_flags "-DROTATE_DUAL_LEVEL_QUANT_UT_REAL_EPILOGUE=1")
endif()
AddOpTestCase(rotate_dual_level_quant "ascend950pr_9599" "${rdlq_ut_flags}")
