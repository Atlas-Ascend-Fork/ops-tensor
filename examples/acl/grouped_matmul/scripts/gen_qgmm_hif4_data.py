#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate HiF4@HiF4 or MxA8HiF4 data for the native Blaze examples."""

import argparse
from pathlib import Path

import numpy as np

from gen_data import OUTPUT_DTYPE_MAP, TYPE_INFO, _format_weight, _pack_fp4
from gen_wqgmm_mx_a8w4_data import parse_group_list

FP4_ELEMENTS_PER_BYTE = 2
MX_AMBIGUOUS_WEIGHT_K = 2
MIN_MXA8HIF4_K = 2
MIN_HIF4_K = 4
SINGLE_COLUMN_COUNT = 1

# HiF4's payload is signed E1M2. Ea (E6M2, bias 48), Eb and Ec are in the scale.
HIF4_CODES = np.array([2, 4, 6, 7, 10, 12, 14, 15], np.uint8)
HIF4_VALUES = np.array([0.5, 1, 1.5, 1.75, -0.5, -1, -1.5, -1.75], np.float32)


def make_hif4_scale(rng, rows, slots):
    exponent = rng.integers(-1, 2, size=(rows, slots), dtype=np.int32)
    ea = ((exponent + 48) << 2).astype(np.uint32)
    eb = rng.integers(0, 256, size=(rows, slots), dtype=np.uint32)
    ec = rng.integers(0, 65536, size=(rows, slots), dtype=np.uint32)
    return ea | (eb << 8) | (ec << 16)


def expand_hif4_scale(words, k):
    """Decode the generated Ea powers of two and the per-K8/K4 exponent bits."""
    pos = np.arange(k)
    scale = words[:, pos // 64]
    ea = ((scale & 255) >> 2).astype(np.int32) - 48
    eb = (scale >> (8 + pos % 64 // 8).astype(np.uint32)) & 1
    ec = (scale >> (16 + pos % 64 // 4).astype(np.uint32)) & 1
    return np.exp2(ea + eb.astype(np.int32) + ec.astype(np.int32)).astype(np.float32)


def serialize_hif4_scale(words, split_halves=False):
    """ScaleA DN / ScaleB ND store [S,2,R] halfwords; other layouts use [R,S,2]."""
    halves = np.stack((words & 65535, words >> 16), axis=-1).astype("<u2")
    if split_halves:
        halves = halves.transpose(1, 2, 0)
    return halves.reshape(-1)


def validate(args):
    if not (
        1 <= args.groups <= 1024
        and 1 <= args.m <= 1048576
        and 1 <= args.n <= 4096
        and (MIN_MXA8HIF4_K if args.mode == "mxa8hif4" else MIN_HIF4_K)
        <= args.k
        <= 8192
        and args.k % FP4_ELEMENTS_PER_BYTE == 0
    ):
        raise ValueError("invalid HiF4 example dimensions")
    if args.mode == "mxa8hif4":
        if args.layout != "nz" or (
            args.k == MX_AMBIGUOUS_WEIGHT_K and args.n == SINGLE_COLUMN_COUNT
        ):
            raise ValueError(
                "MxA8HiF4 requires transposed NZ weights and excludes K=2, N=1"
            )
    elif args.bias_dtype != "none" or args.layout not in ("nn", "nt", "tn"):
        raise ValueError("HiF4@HiF4 requires NN/NT/TN and no bias")
    if args.bias_dtype not in ("none", args.output_dtype):
        raise ValueError("bias dtype must match output dtype")
    if args.layout in ("nn", "tn") and args.n % 2:
        raise ValueError("non-transposed HiF4 weights require even N")
    if args.layout == "tn" and args.m % 2:
        raise ValueError("transposed HiF4 input requires even M")
    return parse_group_list(
        args.group_list,
        args.groups,
        args.k if args.layout == "tn" else args.m,
        args.list_type,
    )


def generate(args):
    group_list, lengths = validate(args)
    rng = np.random.default_rng(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    split_k = args.layout == "tn"
    mixed = args.mode == "mxa8hif4"
    output_dtype = OUTPUT_DTYPE_MAP[args.output_dtype]
    golden = np.zeros((args.groups * args.m if split_k else args.m, args.n), np.float32)
    if split_k:
        pitch = args.k // 64 + args.groups
        scale_a = np.zeros((pitch, 2, args.m), "<u2")
        scale_b = np.zeros((pitch, 2, args.n), "<u2")
    bias = None
    if args.bias_dtype != "none":
        bias = (rng.integers(-4, 5, size=(args.groups, args.n)) * 0.125).astype(
            output_dtype
        )
        bias.tofile(out / "bias.bin")

    offset = 0
    with (
        (out / "input_a.bin").open("wb") as af,
        (out / "input_b.bin").open("wb") as bf,
        (out / "scale_a.bin").open("wb") as saf,
        (out / "scale_b.bin").open("wb") as sbf,
    ):
        for group, length in enumerate(lengths):
            rows, k = (args.m, int(length)) if split_k else (int(length), args.k)
            s = (k + 63) // 64
            ai = rng.integers(0, 4 if mixed else HIF4_CODES.size, size=(rows, k))
            bi = rng.integers(0, HIF4_CODES.size, size=(k, args.n))
            sb = make_hif4_scale(rng, args.n, s)
            if mixed:
                av, ac, _ = TYPE_INFO["mxfp8_e4m3"]
                ac[ai].tofile(af)
                # Adjacent E8M0 scales are deliberately unequal within each K64 block.
                sa = np.empty((rows, s, 2), np.uint8)
                sa[:, :, 0] = rng.integers(126, 128, size=(rows, s), dtype=np.uint8)
                sa[:, :, 1] = sa[:, :, 0] + 1
                sa.tofile(saf)
                a = av[ai] * np.repeat(
                    np.exp2(sa.reshape(rows, 2 * s).astype(np.int32) - 127), 32, axis=1
                )[:, :k].astype(np.float32)
            else:
                _pack_fp4(HIF4_CODES[ai].T if split_k else HIF4_CODES[ai]).tofile(af)
                sa = make_hif4_scale(rng, rows, s)
                a = HIF4_VALUES[ai] * expand_hif4_scale(sa, k)
                if not split_k:
                    serialize_hif4_scale(sa).tofile(saf)

            b = HIF4_VALUES[bi] * expand_hif4_scale(sb, k).T
            layout_b = "nd" if args.layout in ("nn", "tn") else "zn" if mixed else "dn"
            _pack_fp4(_format_weight(HIF4_CODES[bi], layout_b, k, args.n, 64)).tofile(
                bf
            )
            if split_k:
                start = offset // 64 + group
                scale_a[start : start + s] = serialize_hif4_scale(sa, True).reshape(
                    s, 2, rows
                )
                scale_b[start : start + s] = serialize_hif4_scale(sb, True).reshape(
                    s, 2, args.n
                )
                target = slice(group * args.m, (group + 1) * args.m)
            else:
                serialize_hif4_scale(sb, args.layout == "nn").tofile(sbf)
                target = slice(offset, offset + rows)
            golden[target] = a @ b
            if bias is not None:
                golden[target] += bias[group].astype(np.float32)
            offset += int(length)
        if split_k:
            scale_a.tofile(saf)
            scale_b.tofile(sbf)
    group_list.astype("<i8").tofile(out / "group_list.bin")
    golden.astype(output_dtype).tofile(out / "golden_c.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("hif4", "mxa8hif4"), required=True)
    for dim in ("groups", "m", "n", "k"):
        parser.add_argument(f"--{dim}", type=int, required=True)
    parser.add_argument("--layout", choices=("nn", "nt", "tn", "nz"), required=True)
    parser.add_argument(
        "--bias-dtype", choices=("none", "float16", "bfloat16"), required=True
    )
    parser.add_argument(
        "--output-dtype", choices=("float16", "bfloat16"), required=True
    )
    parser.add_argument("--list-type", type=int, choices=(0, 1), required=True)
    parser.add_argument("--group-list", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
