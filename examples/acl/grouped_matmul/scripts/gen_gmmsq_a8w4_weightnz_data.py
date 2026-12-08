#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prepare host-expanded INT4 weights and exact-dot/FP64 GMMSQ golden data."""

import argparse
from pathlib import Path

import numpy as np


K0 = 16
W4_N0 = 64
W8_N0 = 32
QUANT_MAX = 127.0
ROW_CHUNK = 128
MAX_GROUPS = 1024


def parse_groups(text, group_num, m):
    offsets = np.asarray([int(value) for value in text.split(";")], dtype=np.int64)
    if offsets.size != group_num:
        raise ValueError("group-list must contain group-num cumulative offsets")
    if np.any(offsets < 0) or np.any(offsets > m) or np.any(np.diff(offsets) < 0):
        raise ValueError("group-list must be nondecreasing and within [0, m]")
    if offsets[-1] != m:
        raise ValueError("group-list must end at m")
    return offsets


def pack_weight(w):
    """INT4 KN -> packed NZ: [E, N/64, K/16, 16, 32 bytes]."""
    e, k, n = w.shape
    nz = w.reshape(e, k // K0, K0, n // W4_N0, W4_N0).transpose(0, 3, 1, 2, 4)
    bits = nz.astype(np.uint8) & 0x0F
    return np.ascontiguousarray(bits[..., 0::2] | (bits[..., 1::2] << 4))


def expand_weight(packed, e, k, n):
    """Decode signed nibbles, then change C0=64 W4 NZ to C0=32 W8 NZ."""
    nz = np.empty((e, n // W4_N0, k // K0, K0, W4_N0), dtype=np.int8)
    for lane, shift in ((0, 0), (1, 4)):
        nibble = ((packed >> shift) & 0x0F).astype(np.int8)
        nz[..., lane::2] = np.where(nibble >= 8, nibble - 16, nibble)
    logical = np.ascontiguousarray(nz.transpose(0, 2, 3, 1, 4)).reshape(e, k, n)
    expanded = logical.reshape(e, k // K0, K0, n // W8_N0, W8_N0).transpose(
        0, 3, 1, 2, 4
    )
    return np.ascontiguousarray(expanded)


def mathematical_reference(x, w, weight_scale, x_scale, offsets, group_k):
    """Compute per-token INT8 output and FP32 scales from logical INT4 weights.

    Compute each K-group dot product in INT64 and accumulate the scaled results
    in FP64. Apply the token scale and SwiGLU, then quantize each row using
    its absolute maximum and round to nearest even.
    """
    m, k = x.shape
    n = w.shape[-1]
    y = np.zeros((m, n // 2), dtype=np.int8)
    y_scale = np.zeros(m, dtype=np.float32)
    start = 0
    for expert, end in enumerate(offsets):
        for row in range(start, int(end), ROW_CHUNK):
            stop = min(row + ROW_CHUNK, int(end))
            accum = np.zeros((stop - row, n), dtype=np.float64)
            for q, begin_k in enumerate(range(0, k, group_k)):
                end_k = begin_k + group_k
                dot = x[row:stop, begin_k:end_k].astype(np.int64) @ w[
                    expert, begin_k:end_k
                ].astype(np.int64)
                accum += dot.astype(np.float64) * weight_scale[expert, q].astype(
                    np.float64
                )
            accum *= x_scale[row:stop, None].astype(np.float64)
            act, gate = np.split(accum, 2, axis=1)
            # Stable sigmoid; the expression preserves act * sigmoid(act) * gate order.
            exponential = np.exp(-np.abs(act))
            sigmoid = np.where(
                act >= 0, 1.0 / (1.0 + exponential), exponential / (1.0 + exponential)
            )
            value = (act * sigmoid) * gate
            scale64 = np.max(np.abs(value), axis=1) / QUANT_MAX
            normalized = np.divide(
                value,
                scale64[:, None],
                out=np.zeros_like(value),
                where=scale64[:, None] != 0,
            )
            y[row:stop] = np.rint(normalized).astype(np.int8)
            y_scale[row:stop] = scale64.astype(np.float32)
        start = int(end)
    return y, y_scale


def generate(args):
    if not 1 <= args.group_num <= MAX_GROUPS or args.m <= 0:
        raise ValueError(f"requires 1<=group-num<={MAX_GROUPS} and m>0")
    if not 16 <= args.k < 20000 or args.k % K0:
        raise ValueError("requires 16<=k<20000 and k divisible by 16")
    if not 64 <= args.n <= 10240 or args.n % W4_N0:
        raise ValueError("requires 64<=n<=10240 and n divisible by 64")
    if args.group_k <= 0 or args.k % args.group_k:
        raise ValueError("group-k must be positive and divide k")
    if args.pattern not in ("random", "zeros"):
        raise ValueError("pattern must be random or zeros")
    offsets = parse_groups(args.group_list, args.group_num, args.m)
    rng = np.random.default_rng(args.seed)
    x = rng.integers(-128, 128, (args.m, args.k), dtype=np.int16).astype(np.int8)
    w = rng.integers(-8, 8, (args.group_num, args.k, args.n), dtype=np.int8)
    # Small, nonuniform binary-exact scales distinguish rows, experts, K groups
    # and both N halves without saturating sigmoid on most samples.
    scale_shape = (args.group_num, args.k // args.group_k, args.n)
    ws = rng.integers(1, 9, scale_shape).astype(np.float32) / 1024.0
    xs = rng.integers(1, 9, args.m).astype(np.float32) / 256.0
    x[::17] = 0  # True zero rows coexist with ordinary data.
    if args.pattern == "zeros":
        x.fill(0)

    packed = pack_weight(w)
    expanded = expand_weight(packed, args.group_num, args.k, args.n)
    y, y_scale = mathematical_reference(x, w, ws, xs, offsets, args.group_k)
    if not np.all(np.isfinite(y_scale)):
        raise ValueError("generated golden scale is not finite")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    x.tofile(output / "input_x.bin")
    packed.tofile(output / "input_weight_w4.bin")
    expanded.tofile(output / "input_weight.bin")
    ws.view(np.uint32).astype("<u8").tofile(output / "weight_scale.bin")
    xs.astype("<f4").tofile(output / "x_scale.bin")
    offsets.astype("<i8").tofile(output / "group_list.bin")
    y.tofile(output / "golden_y.bin")
    y_scale.astype("<f4").tofile(output / "golden_y_scale.bin")
    print(
        f"Generated A8W4: M={args.m}, N={args.n}, K={args.k}, groupK={args.group_k}, E={args.group_num}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("group-num", "m", "n", "k", "group-k", "seed"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--group-list", required=True)
    parser.add_argument("--pattern", choices=("random", "zeros"), default="random")
    parser.add_argument("--output-dir", required=True)
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
