#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You should not use this file except in compliance with
# the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR
# FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the
# full text of the License.
# ============================================================================

"""Generate deterministic K-axis grouped matmul in-place-add inputs and a NumPy golden result.

The kernel computes y = y_input + x^T @ weight per group slice; the golden folds that single
add operation into the reference generation.
"""

import argparse
import os

import ml_dtypes
import numpy as np

DTYPE_MAP = {
    "float16": np.float16,
    "bfloat16": ml_dtypes.bfloat16,
    "float32": np.float32,
}


def parse_ints(text):
    return [int(item) for item in text.split(";") if item != ""]


def parse_group_sizes(text, group_num, group_list_type):
    values = parse_ints(text)
    if len(values) != group_num:
        raise ValueError("groupList length must equal groupNum")
    if group_list_type == 0:  # cumsum
        bounds = [0] + values
        return [bounds[i + 1] - bounds[i] for i in range(group_num)]
    return values  # count


def main():
    parser = argparse.ArgumentParser(description="Generate grouped matmul add inputs")
    parser.add_argument("--mode", choices=("atomic", "ub"), required=True)
    parser.add_argument("--group-num", type=int, required=True)
    parser.add_argument("--group-list-type", type=int, choices=(0, 1), required=True)
    parser.add_argument("--single-weight", type=int, choices=(0, 1), required=True)
    parser.add_argument("--single-y", type=int, choices=(0, 1), required=True)
    parser.add_argument("--dtype", choices=tuple(DTYPE_MAP), required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--group-list", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.single_weight != args.single_y:
        raise ValueError("K-axis grouping pairs single or multi weight and y")
    sizes = parse_group_sizes(args.group_list, args.group_num, args.group_list_type)
    if sum(sizes) != args.k:
        raise ValueError(f"groupList sizes sum to {sum(sizes)}, expected k={args.k}")

    np_dtype = DTYPE_MAP[args.dtype]
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # x is stored transposed as [K, M]; each group contributes a [k_g, M] segment.
    segments = [
        rng.uniform(-0.08, 0.08, size=(args.m, size)).astype(np_dtype) for size in sizes
    ]
    np.concatenate([segment.T for segment in segments]).tofile(
        os.path.join(args.output_dir, "input_a.bin")
    )

    y_chunks = [
        rng.uniform(-0.5, 0.5, size=(args.m, args.n)).astype(np.float32)
        for _ in range(args.group_num)
    ]

    weight_segments = []
    if args.single_weight:
        weight = rng.uniform(-0.08, 0.08, size=(args.k, args.n)).astype(np_dtype)
        k_start = 0
        for size in sizes:
            weight_segments.append(weight[k_start : k_start + size])
            k_start += size
        weight.tofile(os.path.join(args.output_dir, "input_b.bin"))
        np.concatenate(y_chunks).tofile(os.path.join(args.output_dir, "y_input.bin"))
    else:
        for index, size in enumerate(sizes):
            segment = rng.uniform(-0.08, 0.08, size=(size, args.n)).astype(np_dtype)
            weight_segments.append(segment)
            segment.tofile(os.path.join(args.output_dir, f"input_b_{index}.bin"))
            y_chunks[index].tofile(
                os.path.join(args.output_dir, f"y_input_{index}.bin")
            )

    np.asarray(parse_ints(args.group_list), np.int64).tofile(
        os.path.join(args.output_dir, "group_list.bin")
    )

    # golden: one add operation — y_input + x^T @ weight per group slice.
    golden = [
        (y + segment.astype(np.float32) @ weight_segment.astype(np.float32))
        for segment, weight_segment, y in zip(segments, weight_segments, y_chunks)
    ]
    np.concatenate([chunk.reshape(-1) for chunk in golden]).tofile(
        os.path.join(args.output_dir, "golden_c.bin")
    )
    print(
        f"[INFO] generated grouped matmul add data: mode={args.mode}, dtype={args.dtype}, "
        f"groups={args.group_num}, m={args.m}, n={args.n}, k={args.k}"
    )


if __name__ == "__main__":
    main()
