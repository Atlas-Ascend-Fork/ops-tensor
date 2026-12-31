#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
"""Generate a small deterministic GMMAQ MX input set.

The full-quantization cases use zero inputs. The A8W4 case uses alternating
weight columns and an exact E4M3FN output to check NZ conversion and MX scales.
"""

import argparse
import os

import numpy as np

_NZ_INNER_ROWS = 16
_FP8_NZ_C0 = 32
_FP4_NZ_C0 = 64
_FP4_VALUES_PER_BYTE = 2
_MX_SCALE_BLOCK = 64
_MX_SCALE_PAIR = 2
_A8W4_GOLDEN_K = 128
_SCALE_PADDING_GOLDEN_K = 128
_A8W4_N_ALIGNMENT = 128
_ALTERNATING_COLUMN_PERIOD = 2
_E4M3FN_ONE = 0x38
_PACKED_E2M1_HALVES = 0x11
_PACKED_E2M1_ONES = 0x22
_E4M3FN_128 = 0x70
_E4M3FN_256 = 0x78
_E8M0_ONE = 127
_E8M0_HALF = 126


def align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def mx_scale_elements(dimension):
    return (dimension + _MX_SCALE_BLOCK - 1) // _MX_SCALE_BLOCK * _MX_SCALE_PAIR


def main():
    parser = argparse.ArgumentParser(description="Generate GMMAQ MX example data")
    parser.add_argument("--group-num", type=int, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument(
        "--dtype", choices=("mxfp8_e4m3", "mxfp4_e2m1", "mxa8w4_e2m1"), required=True
    )
    parser.add_argument("--group-list", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scale-padding-check", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()

    if min(args.group_num, args.m, args.n, args.k) <= 0:
        raise ValueError("group_num, M, N and K must be positive")
    if args.k % _NZ_INNER_ROWS != 0:
        raise ValueError(f"K must be a multiple of {_NZ_INNER_ROWS}")
    a8w4 = args.dtype == "mxa8w4_e2m1"
    if a8w4 and (args.k != _A8W4_GOLDEN_K or args.n % _A8W4_N_ALIGNMENT):
        raise ValueError(
            f"the A8W4 golden requires K={_A8W4_GOLDEN_K} and N divisible by {_A8W4_N_ALIGNMENT}"
        )
    c0 = _FP4_NZ_C0 if args.dtype == "mxfp4_e2m1" else _FP8_NZ_C0
    if args.n % c0 != 0:
        raise ValueError(f"N must be a multiple of {c0} for this fixed NZ example")
    if args.scale_padding_check and (
        args.dtype != "mxfp8_e4m3"
        or args.k != _SCALE_PADDING_GOLDEN_K
        or args.n % _MX_SCALE_BLOCK != c0
    ):
        raise ValueError(
            "scale padding check requires MXFP8, K=128 and an odd number of N32 scale groups"
        )

    group_list = np.asarray(
        [int(value) for value in args.group_list.split(";")], dtype=np.int64
    )
    if group_list.size != args.group_num or np.any(group_list != args.m):
        raise ValueError("length group-list must contain one M value per group")

    os.makedirs(args.output_dir, exist_ok=True)
    values_per_group = args.m * args.k
    weight_elements = align(args.k, _NZ_INNER_ROWS) * align(args.n, c0)
    value_bytes = (
        (values_per_group + 1) // _FP4_VALUES_PER_BYTE
        if args.dtype.startswith("mxfp4")
        else values_per_group
    )
    weight_bytes = (
        (weight_elements + 1) // _FP4_VALUES_PER_BYTE
        if args.dtype.startswith("mxfp4") or a8w4
        else weight_elements
    )
    scale_k = mx_scale_elements(args.k)
    scale_n = mx_scale_elements(args.n)

    np.full(
        args.group_num * value_bytes,
        _E4M3FN_ONE if a8w4 or args.scale_padding_check else 0,
        dtype=np.uint8,
    ).tofile(os.path.join(args.output_dir, "input_x.bin"))
    if a8w4:
        # C0=32 packs 16 bytes per K32 row. Alternate 0.5 and 1.0 across N.
        even_columns = np.arange(args.n) % _ALTERNATING_COLUMN_PERIOD == 0
        columns = np.where(even_columns, _PACKED_E2M1_HALVES, _PACKED_E2M1_ONES).astype(
            np.uint8
        )
        weight_n_blocks = args.n // _NZ_INNER_ROWS
        weight_nz = np.broadcast_to(
            columns.reshape(1, 1, weight_n_blocks, _NZ_INNER_ROWS, 1),
            (
                args.group_num,
                args.k // c0,
                weight_n_blocks,
                _NZ_INNER_ROWS,
                c0 // _FP4_VALUES_PER_BYTE,
            ),
        )
    else:
        weight_nz = np.full(
            args.group_num * weight_bytes,
            _E4M3FN_ONE if args.scale_padding_check else 0,
            dtype=np.uint8,
        )
    weight_nz.tofile(os.path.join(args.output_dir, "input_weight.bin"))
    np.full(args.group_num * args.m * scale_k, _E8M0_ONE, dtype=np.uint8).tofile(
        os.path.join(args.output_dir, "x_scale.bin")
    )
    np.full(args.group_num * args.n * scale_k, _E8M0_ONE, dtype=np.uint8).tofile(
        os.path.join(args.output_dir, "weight_scale.bin")
    )
    group_list.tofile(os.path.join(args.output_dir, "group_list.bin"))

    output_elements = args.group_num * args.m * args.n
    output_bytes = (
        (output_elements + 1) // _FP4_VALUES_PER_BYTE
        if args.dtype.startswith("mxfp4")
        else output_elements
    )
    if a8w4:
        # GELU rounds the alternating 64 and 128 accumulations to those values.
        # OCP scale 2^-1 stores 128 (0x70) and 256 (0x78) in E4M3FN.
        y_columns = np.where(even_columns, _E4M3FN_128, _E4M3FN_256).astype(np.uint8)
        golden_y = np.broadcast_to(y_columns, (args.group_num, args.m, args.n))
    else:
        golden_y = np.full(
            output_bytes,
            _E4M3FN_256 if args.scale_padding_check else 0,
            dtype=np.uint8,
        )
    golden_y.tofile(os.path.join(args.output_dir, "golden_y.bin"))
    # A zero activation has exponent zero; the MX epilogue emits the minimum
    # E8M0 exponent for this empty dynamic range.
    golden_scale = np.full(
        (args.group_num * args.m, scale_n),
        _E8M0_HALF if a8w4 or args.scale_padding_check else 0,
        dtype=np.uint8,
    )
    if args.scale_padding_check:
        # All-one operands give 128 after GEMM and GELU. The OCP scale
        # is 2^-1 for each valid group, leaving one zero padding byte per row.
        golden_scale[:, -1] = 0
    golden_scale.tofile(os.path.join(args.output_dir, "golden_y_scale.bin"))


if __name__ == "__main__":
    main()
