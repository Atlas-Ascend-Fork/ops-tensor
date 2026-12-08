#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Deterministic finite-input accuracy examples; golden is derived from serialized input bytes."""

import argparse
import tempfile
from pathlib import Path
import numpy as np
import ml_dtypes

INT4_BITS = 4
INT4_MASK = (1 << INT4_BITS) - 1
INT4_SIGN_BIT = 1 << (INT4_BITS - 1)

OUTPUT_DTYPES = {"float16": np.float16, "bfloat16": ml_dtypes.bfloat16}


def weight_dtype(name):
    if name == "hifloat8":
        from en_dtypes import hifloat8

        return hifloat8
    return {
        "int8": np.int8,
        "int4": np.int8,
        "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
        "float8_e5m2": ml_dtypes.float8_e5m2,
    }[name]


def pack_int4(values):
    values = np.asarray(values)
    if values.shape[-1] % 2 or np.any(values < -8) or np.any(values > 7):
        raise ValueError(
            "INT4 requires an even physical inner dimension and values in [-8, 7]"
        )
    # Adjacent physical elements share one byte, with the first in the low nibble.
    bits = values.astype(np.uint8) & INT4_MASK
    return bits[..., ::2] | (bits[..., 1::2] << INT4_BITS)


def unpack_int4(packed, shape):
    packed = np.asarray(packed, dtype=np.uint8)
    bits = np.stack((packed & INT4_MASK, packed >> INT4_BITS), axis=-1).reshape(shape)
    # Flip and subtract the INT4 sign bit to sign-extend each nibble.
    return ((bits.astype(np.int16) ^ INT4_SIGN_BIT) - INT4_SIGN_BIT).astype(np.int8)


def cast_weight(weight, name, out_dtype):
    # Preserve the two-step INT8/HiFloat8 -> half -> BF16 path.
    if out_dtype == ml_dtypes.bfloat16 and name in ("int8", "hifloat8"):
        return weight.astype(np.float16).astype(out_dtype)
    if name in ("float8_e4m3fn", "float8_e5m2"):
        return weight.astype(np.float32).astype(out_dtype)
    return weight.astype(out_dtype)


def dequantize(weight, scale, offset, name, out_dtype):
    value = cast_weight(weight, name, out_dtype)
    if offset is not None:
        value = (
            value.astype(np.float32) + offset.astype(np.float32)[:, None, :]
        ).astype(out_dtype)
    return (value.astype(np.float32) * scale.astype(np.float32)[:, None, :]).astype(
        out_dtype
    )


def parse_groups(text, groups, total_m, list_type):
    values = np.asarray([int(x) for x in text.split(";")], dtype=np.int64)
    if values.size != groups or np.any(values < 0):
        raise ValueError("group list must contain E nonnegative values")
    counts = np.diff(np.r_[np.int64(0), values]) if list_type == 0 else values.copy()
    if np.any(counts < 0) or int(counts.sum()) != total_m:
        raise ValueError("invalid group list order or total M")
    return values, counts


def parse_dimensions(m, n, k, groups=None):
    """Scalar M/N/K select one tensor; equal-length lists select tensor lists."""
    values, modes = [], []
    for value in (m, n, k):
        text = str(value).strip()
        listed = ";" in text or text.startswith("[")
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        tokens = text.split(";")
        if any(
            not token.strip().isascii() or not token.strip().isdecimal()
            for token in tokens
        ):
            raise ValueError(
                "M/N/K require nonnegative integers separated by semicolons"
            )
        values.append([int(token) for token in tokens])
        modes.append(listed)
    if any(modes) and not all(modes):
        raise ValueError("M/N/K must all be scalars or all be lists")
    ms, ns, ks = values
    if (
        len(ms) != len(ns)
        or len(ms) != len(ks)
        or (all(modes) and groups is not None and len(ms) != groups)
    ):
        raise ValueError("M/N/K lists must have E entries")
    if (
        (groups is not None and not 0 < groups <= 1024)
        or len(ms) > 1024
        or sum(ms) > 1048576
        or any(not 0 < x <= 4096 for x in ns + ks)
    ):
        raise ValueError("invalid E/M/N/K")
    shapes = list(zip(ms, ks, ns)) if all(modes) else None
    return shapes, (sum(ms), max(ns), max(ks))


def generate(args):
    shapes, dimensions = parse_dimensions(args.m, args.n, args.k, args.groups)
    args = argparse.Namespace(**vars(args))
    args.m, args.n, args.k = dimensions
    if shapes is not None:
        return generate_tensor_list(args, shapes)
    if min(args.groups, args.n, args.k) <= 0 or args.m < 0 or args.groups > 1024:
        raise ValueError("invalid E/M/N/K")
    if args.offset and args.weight_dtype not in ("int8", "int4"):
        raise ValueError("offset requires integer weight")
    if args.bias_dtype not in ("none", args.x_dtype) and not (
        args.x_dtype == "bfloat16" and args.bias_dtype == "float32"
    ):
        raise ValueError("unsupported bias dtype")
    if args.weight_dtype == "int4" and (args.k if args.trans else args.n) % 2:
        raise ValueError("INT4 physical inner dimension must be even")
    out_dtype = OUTPUT_DTYPES[args.x_dtype]
    wdtype = weight_dtype(args.weight_dtype)
    bdtype = np.float32 if args.bias_dtype == "float32" else out_dtype
    groups, counts = parse_groups(args.group_list, args.groups, args.m, args.list_type)
    rng = np.random.default_rng(args.seed)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    shape = (args.groups, args.k, args.n)
    x = rng.uniform(-0.5, 0.5, (args.m, args.k)).astype(out_dtype)
    raw_weight = (
        rng.integers(-8, 8, shape)
        if args.weight_dtype == "int4"
        else rng.integers(-16, 17, shape)
        if args.weight_dtype == "int8"
        else rng.uniform(-4, 4, shape)
    )
    weight = raw_weight.astype(wdtype)
    scale = rng.uniform(0.03, 0.12, (args.groups, args.n)).astype(out_dtype)
    offset = rng.uniform(-0.5, 0.5, (args.groups, args.n)).astype(out_dtype)
    bias = rng.uniform(-0.125, 0.125, (args.groups, args.n)).astype(bdtype)
    x.tofile(directory / "x.bin")
    physical_weight = np.ascontiguousarray(
        weight.transpose(0, 2, 1) if args.trans else weight
    )
    (
        pack_int4(physical_weight) if args.weight_dtype == "int4" else physical_weight
    ).tofile(directory / "weight.bin")
    scale.tofile(directory / "scale.bin")
    if args.offset:
        offset.tofile(directory / "offset.bin")
    if args.bias_dtype != "none":
        bias.tofile(directory / "bias.bin")
    groups.tofile(directory / "group_list.bin")
    # Read the actual H2D bytes back, including physical NT storage; transpose exactly once.
    x = np.fromfile(directory / "x.bin", dtype=out_dtype).reshape(args.m, args.k)
    physical_shape = (args.groups, args.n, args.k) if args.trans else shape
    if args.weight_dtype == "int4":
        weight = unpack_int4(
            np.fromfile(directory / "weight.bin", dtype=np.uint8), physical_shape
        )
    else:
        weight = np.fromfile(directory / "weight.bin", dtype=wdtype).reshape(
            physical_shape
        )
    weight = weight.transpose(0, 2, 1) if args.trans else weight
    scale = np.fromfile(directory / "scale.bin", dtype=out_dtype).reshape(
        args.groups, args.n
    )
    offset = (
        np.fromfile(directory / "offset.bin", dtype=out_dtype).reshape(
            args.groups, args.n
        )
        if args.offset
        else None
    )
    converted = dequantize(weight, scale, offset, args.weight_dtype, out_dtype)
    converted.tofile(
        directory / "golden_weight.bin"
    )  # Diagnostic stages, not a second device kernel.
    y = np.empty((args.m, args.n), dtype=out_dtype)
    start = 0
    for expert, count in enumerate(counts):
        end = start + int(count)
        if count:
            acc = x[start:end].astype(np.float32) @ converted[expert].astype(np.float32)
            if args.bias_dtype != "none":
                # Output-column bias; an independent FP32 reference, not the MMAD accumulation order.
                stored_bias = np.fromfile(directory / "bias.bin", dtype=bdtype).reshape(
                    args.groups, args.n
                )
                acc = acc + stored_bias[expert].astype(np.float32)
            y[start:end] = acc.astype(out_dtype)
        start = end
    if not np.isfinite(y.astype(np.float32)).all():
        raise ValueError("finite-input example produced a nonfinite golden")
    y.tofile(directory / "golden_y.bin")


def generate_tensor_list(args, shapes):
    # Payload files concatenate independently shaped tensors in group order.
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    names = ["x", "weight", "scale", "golden_weight", "golden_y"]
    if args.offset:
        names.append("offset")
    if args.bias_dtype != "none":
        names.append("bias")
    payloads = {name: bytearray() for name in names}
    with tempfile.TemporaryDirectory() as temp:
        for i, (m, k, n) in enumerate(shapes):
            child = argparse.Namespace(**vars(args))
            child.groups, child.m, child.k, child.n = 1, m, k, n
            child.group_list = str(m)
            child.seed = args.seed + i
            child.output_dir = str(Path(temp) / str(i))
            generate(child)
            for name in names:
                payloads[name].extend(
                    (Path(child.output_dir) / (name + ".bin")).read_bytes()
                )
    for name, payload in payloads.items():
        (directory / (name + ".bin")).write_bytes(payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", type=int, required=True)
    for key in ("m", "n", "k"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--x-dtype", choices=tuple(OUTPUT_DTYPES), required=True)
    p.add_argument(
        "--weight-dtype",
        choices=("int4", "int8", "float8_e4m3fn", "float8_e5m2", "hifloat8"),
        required=True,
    )
    p.add_argument(
        "--bias-dtype",
        choices=("none", "float16", "bfloat16", "float32"),
        required=True,
    )
    p.add_argument("--trans", type=int, choices=(0, 1), required=True)
    p.add_argument("--offset", type=int, choices=(0, 1), required=True)
    p.add_argument("--list-type", type=int, choices=(0, 1), required=True)
    p.add_argument("--group-list", required=True)
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--output-dir", required=True)
    generate(p.parse_args())


if __name__ == "__main__":
    main()
