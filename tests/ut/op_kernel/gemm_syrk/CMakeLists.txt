# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# ascend950pr_9599 (dav_3510): MIX AIC:AIV = 1:2, the two fixpipe images land in
# the two AIV sub-blocks' own UBs; ascend960DT (dav_9201): MIX AIC:AIV = 1:1,
# the single lane consumes both images back to back (kernel_matmul_syrk.h).
AddOpTestCase(gemm_syrk "ascend950pr_9599;${BLOCK_ATTN_RES_PREPARE_960DT_SOC}" "")
