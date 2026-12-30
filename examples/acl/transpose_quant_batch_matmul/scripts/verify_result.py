#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

"""Verify transpose quantized batch matmul results.

Keeps PR #485 output-size and isfinite checks. With --golden, compares against
the generated golden result using qbmm verify_result_mx.py (default mx mode) or
qbmm verify_result_cube.py two-level criteria (--verify-mode cube, used by
tqbmm_fixpipe_quant). Non-finite output always fails.
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"),
)
from metrics import write_metrics_json


DTYPE_CONFIG = {
    "float16": {"np_dtype": np.float16, "ratio_tol": 1e-3},
    "bfloat16": {"np_dtype": np.uint16, "ratio_tol": 1e-3},
}
CUBE_POINT_ERROR_TOL = 1e-1
CUBE_RATIO_POINT_ERROR_TOL = 1e-3
CUBE_ERROR_RATIO_TOL = 1e-3


def _read_output(path, dtype):
    if dtype == "bfloat16":
        raw = np.fromfile(path, dtype=np.uint16)
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if dtype == "float16":
        return np.fromfile(path, dtype=np.float16).astype(np.float32)
    raise ValueError(f"unsupported dtype: {dtype}")


def _write_metrics(out_path, status, max_abs_diff, error_ratio, ratio_tol):
    try:
        write_metrics_json(
            [
                {
                    "name": "output",
                    "max_abs_diff": float(max_abs_diff),
                    "error_ratio": float(error_ratio),
                    "ratio_tol": float(ratio_tol),
                    "status": status,
                }
            ],
            status,
            os.path.dirname(os.path.abspath(out_path)),
        )
    except OSError:
        pass


def _check_golden(out_path, golden_path, dtype, expected_size, verify_mode):
    if not os.path.exists(golden_path):
        print(f"FAIL: golden file not found: {golden_path}")
        _write_metrics(out_path, "fail", 0.0, 1.0, 1.0)
        return False
    golden_size = os.path.getsize(golden_path)
    if golden_size != expected_size:
        print(
            f"FAIL: golden size mismatch expected={expected_size} actual={golden_size}"
        )
        _write_metrics(out_path, "fail", 0.0, 1.0, 1.0)
        return False
    golden_f32 = _read_output(golden_path, dtype).astype(np.float32)
    result_f32 = _read_output(out_path, dtype).astype(np.float32)
    if golden_f32.size != result_f32.size:
        print(
            f"FAIL: golden/output element mismatch golden={golden_f32.size} "
            f"output={result_f32.size}"
        )
        _write_metrics(out_path, "fail", 0.0, 1.0, 1.0)
        return False
    if not np.all(np.isfinite(golden_f32)):
        print("FAIL: golden contains non-finite values")
        _write_metrics(out_path, "fail", 0.0, 1.0, 1.0)
        return False

    abs_diff = np.abs(golden_f32 - result_f32)
    max_abs_diff = (
        float(np.max(abs_diff)) if np.all(np.isfinite(abs_diff)) else float("inf")
    )
    finite_mask = (
        np.isfinite(golden_f32) & np.isfinite(result_f32) & np.isfinite(abs_diff)
    )

    if verify_mode == "cube":
        # qbmm verify_result_cube.py two-level criterion.
        abs_golden = np.abs(golden_f32)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_diff = np.where(
                abs_golden > 0,
                abs_diff / abs_golden,
                np.where(abs_diff == 0, np.zeros_like(abs_diff), np.inf),
            )
        point_error_count = int(
            np.count_nonzero((rel_diff > CUBE_POINT_ERROR_TOL) | ~finite_mask)
        )
        ratio_error_count = int(
            np.count_nonzero((abs_diff > CUBE_RATIO_POINT_ERROR_TOL) | ~finite_mask)
        )
        error_ratio = ratio_error_count / result_f32.size if result_f32.size else 0.0
        print(
            f"[verify] dtype={dtype}, mode=cube, elements={result_f32.size}, "
            f"max_abs_diff={max_abs_diff:.6e}"
        )
        print(
            f"point error count(>{CUBE_POINT_ERROR_TOL}): "
            f"{point_error_count}/{result_f32.size}"
        )
        print(
            f"ratio error count(>{CUBE_RATIO_POINT_ERROR_TOL}): "
            f"{ratio_error_count}/{result_f32.size}, error ratio: {error_ratio:.6f}"
        )
        if point_error_count != 0 or error_ratio > CUBE_ERROR_RATIO_TOL:
            print(
                f"FAIL: golden mismatch: point_error_count={point_error_count}, "
                f"error_ratio={error_ratio:.6f} > {CUBE_ERROR_RATIO_TOL:g}"
            )
            _write_metrics(
                out_path,
                "fail",
                max_abs_diff,
                error_ratio,
                CUBE_ERROR_RATIO_TOL,
            )
            return False
        _write_metrics(
            out_path, "pass", max_abs_diff, error_ratio, CUBE_ERROR_RATIO_TOL
        )
        return True

    ratio_tol = DTYPE_CONFIG[dtype]["ratio_tol"]
    non_finite_mask = ~finite_mask
    error_mask = (abs_diff > ratio_tol) | non_finite_mask
    error_count = int(np.count_nonzero(error_mask))
    error_ratio = error_count / result_f32.size
    print(
        f"[verify] dtype={dtype}, elements={result_f32.size}, "
        f"max_abs_diff={max_abs_diff:.6e}, "
        f"ratio_error={error_count}/{result_f32.size} ({error_ratio:.6f}), "
        f"ratio_tol={ratio_tol:g}"
    )
    if error_ratio > ratio_tol:
        first = int(np.flatnonzero(error_mask)[0])
        print(
            f"FAIL: golden mismatch at {first}: expected={golden_f32[first]}, "
            f"actual={result_f32[first]}, abs_diff={abs_diff[first]}"
        )
        _write_metrics(out_path, "fail", max_abs_diff, error_ratio, ratio_tol)
        return False
    _write_metrics(out_path, "pass", max_abs_diff, error_ratio, ratio_tol)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("M", type=int)
    parser.add_argument("N", type=int)
    parser.add_argument("K", type=int)
    parser.add_argument("Batch", type=int)
    parser.add_argument("--output", type=str, default="output/npu_out.bin")
    parser.add_argument(
        "--golden",
        type=str,
        default=None,
        help="Optional golden_c.bin for tolerance comparison",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=sorted(DTYPE_CONFIG.keys()),
    )
    parser.add_argument(
        "--verify-mode",
        type=str,
        default="mx",
        choices=["mx", "cube"],
        help="mx: qbmm verify_result_mx.py criterion; cube: qbmm verify_result_cube.py",
    )
    args = parser.parse_args()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    if not os.path.exists(out_path):
        print(f"FAIL: output file not found: {out_path}")
        exit(1)

    cfg = DTYPE_CONFIG.get(args.dtype)
    if cfg is None:
        print(
            f"FAIL: unsupported dtype '{args.dtype}', supported: {list(DTYPE_CONFIG.keys())}"
        )
        exit(1)
    expected_size = args.M * args.Batch * args.N * np.dtype(cfg["np_dtype"]).itemsize
    actual_size = os.path.getsize(out_path)

    if actual_size != expected_size:
        print(f"FAIL: size mismatch expected={expected_size} actual={actual_size}")
        exit(1)

    result = _read_output(out_path, args.dtype)
    if not np.all(np.isfinite(result)):
        print("FAIL: output contains non-finite values")
        _write_metrics(out_path, "fail", 0.0, 1.0, 1.0)
        exit(1)

    if args.golden is not None:
        golden_path = args.golden
        if not os.path.isabs(golden_path):
            golden_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), golden_path
            )
        if not _check_golden(
            out_path, golden_path, args.dtype, expected_size, args.verify_mode
        ):
            exit(1)
        print(
            f"PASS: output size={actual_size} bytes, elements={len(result)}, "
            "golden comparison passed"
        )
        return

    print(f"PASS: output size={actual_size} bytes, elements={len(result)}")


if __name__ == "__main__":
    main()
