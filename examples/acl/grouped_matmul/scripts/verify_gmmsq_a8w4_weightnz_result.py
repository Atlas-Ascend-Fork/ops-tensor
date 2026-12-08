#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify INT8 Y elementwise (+/-1) and FP32 YScale with dual 0.1% limits."""

import argparse
from pathlib import Path

import numpy as np


Y_ABSOLUTE_TOLERANCE = 1
SCALE_RELATIVE_TOLERANCE = 1e-3
SCALE_MAX_MISMATCH_RATIO = 1e-3


def read_output(path, dtype, count):
    expected_bytes = count * np.dtype(dtype).itemsize
    if count <= 0 or Path(path).stat().st_size != expected_bytes:
        raise ValueError(f"{path}: invalid file size; expected {expected_bytes} bytes")
    return np.fromfile(path, dtype=dtype)


def compare_y(expected, actual):
    if expected.size == 0 or expected.shape != actual.shape:
        raise ValueError("Y: empty or mismatched shapes")
    # Widen before subtracting, otherwise INT8 wraps around.
    error = np.abs(actual.astype(np.int32) - expected.astype(np.int32))
    if np.any(error > Y_ABSOLUTE_TOLERANCE):
        raise ValueError(
            f"Y mismatch: max_abs_diff={error.max()}, limit={Y_ABSOLUTE_TOLERANCE}"
        )
    print(f"[PASS] Y: {expected.size} values, max_abs_diff={error.max()}")


def compare_scale(expected, actual):
    if expected.size == 0 or expected.shape != actual.shape:
        raise ValueError("YScale: empty or mismatched shapes")
    if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(actual)):
        raise ValueError("YScale: non-finite value")
    expected = expected.astype(np.float64)
    actual = actual.astype(np.float64)
    denominator = np.maximum(np.abs(actual), np.abs(expected))
    error = np.divide(
        np.abs(actual - expected),
        denominator,
        out=np.zeros_like(expected),
        where=denominator != 0,
    )
    mismatches = int(np.count_nonzero(error > SCALE_RELATIVE_TOLERANCE))
    if mismatches / expected.size > SCALE_MAX_MISMATCH_RATIO:
        raise ValueError(
            f"YScale mismatch: max_relative_error={error.max()}, errors={mismatches}/{expected.size}"
        )
    print(
        f"[PASS] YScale: max_relative_error={error.max()}, errors={mismatches}/{expected.size}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden_y")
    parser.add_argument("actual_y")
    parser.add_argument("golden_scale")
    parser.add_argument("actual_scale")
    parser.add_argument("--m", required=True, type=int)
    parser.add_argument("--n", required=True, type=int, help="full width before SwiGLU")
    args = parser.parse_args()
    if args.m <= 0 or args.n <= 0 or args.n % 2:
        raise ValueError("requires positive M and positive even N")
    compare_y(
        read_output(args.golden_y, np.int8, args.m * (args.n // 2)),
        read_output(args.actual_y, np.int8, args.m * (args.n // 2)),
    )
    compare_scale(
        read_output(args.golden_scale, "<f4", args.m),
        read_output(args.actual_scale, "<f4", args.m),
    )


if __name__ == "__main__":
    main()
