#!/usr/bin/python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common")
)
from metrics import write_metrics_json

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import numpy as np
import torch

DTYPE_CONFIG = {
    "float16": {
        "np_dtype": np.uint16,
        "torch_dtype": torch.float16,
        "atol": 4e-3,
        "rtol": 4e-3,
    },
    "bfloat16": {
        "np_dtype": np.uint16,
        "torch_dtype": torch.bfloat16,
        "atol": 2e-2,
        "rtol": 2e-2,
    },
}
RATIO_TOL = 1e-3


def verify_result(m, n, batch, dtype_str):
    cfg = DTYPE_CONFIG[dtype_str]
    numel = batch * m * n
    output = np.fromfile("./output/npu_out.bin", dtype=cfg["np_dtype"])
    golden = np.fromfile("./output/golden_c.bin", dtype=cfg["np_dtype"])
    if output.size != numel or golden.size != numel:
        raise ValueError(
            f"file size mismatch: output={output.size}, golden={golden.size}, expected={numel}"
        )

    npu_tensor = torch.from_numpy(output).view(cfg["torch_dtype"]).reshape(batch, m, n)
    golden_tensor = (
        torch.from_numpy(golden).view(cfg["torch_dtype"]).reshape(batch, m, n)
    )
    golden_f32 = golden_tensor.to(torch.float32)
    npu_f32 = npu_tensor.to(torch.float32)
    abs_diff = torch.abs(golden_f32 - npu_f32)
    tol = cfg["atol"] + cfg["rtol"] * torch.abs(golden_f32)
    error_count = int((abs_diff > tol).sum().item())
    error_ratio = error_count / numel if numel else 0.0
    max_abs_diff = float(abs_diff.max().item()) if numel else 0.0

    print(f"[verify] shape=({batch}, {m}, {n}), elements={numel}")
    print(f"max abs diff: {max_abs_diff}")
    print(
        f"error count(|diff| > atol + rtol*|golden|): {error_count}/{numel}, "
        f"error ratio: {error_ratio:.6f} (tol {RATIO_TOL})"
    )
    accuracy_ok = error_ratio <= RATIO_TOL
    write_metrics_json(
        [
            {
                "name": "output",
                "max_abs_diff": max_abs_diff,
                "error_ratio": float(error_ratio),
                "ratio_tol": float(RATIO_TOL),
                "status": "pass" if accuracy_ok else "fail",
            }
        ],
        "pass" if accuracy_ok else "fail",
        "./output",
    )
    return accuracy_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify gemm_symm NPU output against golden."
    )
    parser.add_argument("m", type=int, help="M dimension (= reduction K)")
    parser.add_argument("n", type=int, help="N dimension")
    parser.add_argument("batch", type=int, help="Batch dimension")
    parser.add_argument("dtype", type=str, choices=["float16", "bfloat16"])
    args = parser.parse_args()
    try:
        if not verify_result(args.m, args.n, args.batch, args.dtype):
            raise ValueError(
                "[ERROR] NPU results differ from golden (error ratio > tolerance).\n"
            )
        print("[PASS] NPU results are consistent with golden.\n")
    except Exception as e:
        print(e)
        sys.exit(1)
