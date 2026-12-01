#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate dual-level MXFP4 inputs and a NumPy reference from logical matrices."""

import argparse
from pathlib import Path
import struct

import numpy as np

from gen_data import OUTPUT_DTYPE_MAP, TYPE_INFO, _align_up, _format_weight, _pack_fp4


def group_list(rows, list_type):
    if list_type == 0:
        return np.cumsum(rows, dtype="<i8")
    if list_type == 1:
        return np.asarray(rows, dtype="<i8")
    return np.asarray(
        sorted(enumerate(rows), key=lambda entry: entry[1] == 0), dtype="<i8"
    )


def generate(args):
    rows = [int(value) for value in args.group_rows.split(";")]
    if min(rows) < 0 or not sum(rows):
        raise ValueError(
            "group rows must be nonnegative and contain at least one token"
        )
    m, k, n = sum(rows), args.k, args.n
    if k <= 0 or k % 2 or n <= 0 or args.cores <= 0:
        raise ValueError(
            "K must be positive and even, and N and core count must be positive"
        )
    levels = _align_up(k, args.level0_size) // args.level0_size
    scale_k = _align_up(k, 64) // 32
    experts = len(rows)
    rng = np.random.default_rng(2026)

    case_dir = args.output_dir
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "output.bin").unlink(missing_ok=True)

    values, codes, c0 = TYPE_INFO["mxfp4_e2m1"]
    a_idx = rng.integers(len(values), size=(m, k), dtype=np.uint8)
    _pack_fp4(codes[a_idx]).tofile(case_dir / "x.bin")
    a0 = rng.choice([0.25, 0.5, 1.0], size=(m, levels)).astype("<f4")
    b0 = rng.choice([0.25, 0.5, 1.0], size=(experts, levels, n)).astype("<f4")
    bias = rng.choice([-0.25, 0.25, 0.5], size=(experts, n)).astype("<f4")
    a0.tofile(case_dir / "a0.bin")
    b0.tofile(case_dir / "b0.bin")
    # Use non-unit E8M0 codes. B varies by expert and is uniform within
    # each physical scale plane for both transpose modes.
    np.full((m, scale_k), 126, np.uint8).tofile(case_dir / "a1.bin")
    group_list(rows, args.group_list_type).tofile(case_dir / "groups.bin")

    bias_file = case_dir / "bias.bin"
    if args.has_bias:
        bias.tofile(bias_file)
    else:
        bias_file.unlink(missing_ok=True)

    golden = np.zeros((m, n), dtype=np.float32)
    row_start = 0
    with (
        (case_dir / "weight.bin").open("wb") as weight_file,
        (case_dir / "b1.bin").open("wb") as scale_file,
    ):
        for expert, count in enumerate(rows):
            b_idx = rng.integers(len(values), size=(k, n), dtype=np.uint8)
            weight = _pack_fp4(_format_weight(codes[b_idx], args.layout_b, k, n, c0))
            weight.tofile(weight_file)
            b1_exp = expert % 3 - 1
            np.full((n, scale_k), 127 + b1_exp, np.uint8).tofile(scale_file)

            row_slice = slice(row_start, row_start + count)
            result = golden[row_slice]
            for level, start in enumerate(range(0, k, args.level0_size)):
                section = slice(start, start + args.level0_size)
                partial = values[a_idx[row_slice, section]] @ values[b_idx[section]]
                partial *= 2.0 ** (b1_exp - 1)
                result += partial * (a0[row_slice, level, None] * b0[expert, level])
            if args.has_bias:
                result += bias[expert]
            row_start += count

    golden.astype(OUTPUT_DTYPE_MAP[args.output_dtype]).tofile(case_dir / "golden.bin")
    # Tiling v1 in dual_level_grouped_matmul.cpp. Dimensions are logical.
    tiling = struct.pack(
        "<Q4q9Q",
        1,
        m,
        n,
        k,
        experts,
        weight.size,
        32,
        64,
        args.level0_size,
        args.cores,
        args.layout_b == "zn",
        args.group_list_type,
        args.has_bias,
        args.output_dtype == "bfloat16",
    )
    (case_dir / "tiling.bin").write_bytes(tiling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-rows", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--layout-b", choices=("nz", "zn"), required=True)
    parser.add_argument("--group-list-type", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--has-bias", type=int, choices=(0, 1), required=True)
    parser.add_argument(
        "--output-dtype", choices=("float16", "bfloat16"), required=True
    )
    parser.add_argument("--level0-size", type=int, choices=(256, 512), required=True)
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
