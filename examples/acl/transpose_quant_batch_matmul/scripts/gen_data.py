#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------

"""Generate deterministic TQBMM inputs and a NumPy golden result."""

import argparse
import os
from dataclasses import dataclass

import ml_dtypes
import numpy as np


FP8_E4M3FN = ml_dtypes.float8_e4m3fn
FP8_E8M0 = ml_dtypes.float8_e8m0fnu
FP4_E2M1_TO_FP32 = (
    np.arange(16, dtype=np.int8).view(ml_dtypes.float4_e2m1fn).astype(np.float32)
)

GROUP_SIZE = 32
X1_SCALE_VALUES = np.array([0.5, 1.0, 2.0, 0.25], dtype=np.float32)
X2_SCALE_VALUES = np.array([2.0, 0.5, 0.25, 1.0, 4.0], dtype=np.float32)
FIXPIPE_DEQ_SCALE_MASK = 0xFFFFE000
FIXPIPE_DEQ_SCALE_FLAG = 1 << 46

_DTYPE_MAP = {
    "fp8_e4m3": FP8_E4M3FN,
    "fp4_e2m1": None,
    "float16": np.float16,
    "bfloat16": ml_dtypes.bfloat16,
}


def align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def pack_fp4(codes):
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape[-1] % 2 != 0:
        raise ValueError("FP4 packing axis must have an even length")
    low = np.bitwise_and(codes[..., 0::2], 0x0F)
    high = np.bitwise_and(codes[..., 1::2], 0x0F)
    return np.bitwise_or(low, np.left_shift(high, 4)).astype(np.uint8)


def make_scale(shape):
    """Create valid non-1 E8M0 values (same pattern as qbmm gen_data_mx.py)."""
    exponents = np.indices(shape, dtype=np.int64).sum(axis=0) % 4 - 1
    values = np.exp2(exponents.astype(np.float32))
    return values.astype(FP8_E8M0)


def generate_quantized_data(shape, dtype, rng):
    if dtype in ("fp8", "fp8_e4m3"):
        values = rng.choice(
            np.array([0.5, 1.0, -1.0, 2.0], dtype=np.float32), size=shape
        )
        return values.astype(FP8_E4M3FN), values.astype(np.float32)
    if dtype == "fp4_e2m1":
        codes = rng.integers(0, 16, size=shape, dtype=np.uint8)
        fp32_values = FP4_E2M1_TO_FP32[codes]
        cols = shape[-1]
        rows = int(np.prod(shape[:-1]))
        padded_cols = cols + (cols % 2)
        padded = np.zeros((rows, padded_cols), dtype=np.uint8)
        padded[:, :cols] = codes.reshape(rows, cols)
        return pack_fp4(padded.reshape(-1)), fp32_values
    raise ValueError(f"Unsupported quantized dtype: {dtype}")


@dataclass
class TqbmmGeneratedData:
    """Container for generated TQBMM data artifacts."""

    a_raw: np.ndarray
    b_raw: np.ndarray
    scale_files: dict
    golden: np.ndarray


def _prepare_mx(args):
    """Prepare fp8_e4m3/fp4_e2m1 MX data (qbmm gen_data_mx.py alignment)."""
    m, n, k, batch = args.M, args.N, args.K, args.Batch
    scale_k = align(k, 64) // GROUP_SIZE
    rng = np.random.default_rng(20260727)
    a_raw, a_fp32 = generate_quantized_data((m, batch, k), args.dtype, rng)
    b_raw, b_fp32 = generate_quantized_data((batch, k, n), args.dtype, rng)
    scale_a_2d = make_scale((m, scale_k))
    scale_b_2d = make_scale((scale_k, n))
    scale_a = np.broadcast_to(scale_a_2d[:, None, :], (m, batch, scale_k)).copy()
    scale_b = np.broadcast_to(scale_b_2d[None, :, :], (batch, scale_k, n)).copy()
    sa_b = np.repeat(scale_a.astype(np.float32), GROUP_SIZE, axis=2)[:, :, :k]
    sb_b = np.repeat(scale_b.astype(np.float32), GROUP_SIZE, axis=1)[:, :k, :]
    golden = np.einsum(
        "mbk,bkn->mbn", a_fp32 * sa_b, b_fp32 * sb_b, optimize=True
    ).astype(_DTYPE_MAP[args.c_dtype])
    # scaleb_nd_layout_ptn C0=2 interleave along N: [batch, scale_k/2, n, 2]
    scale_b_file = (
        scale_b.reshape(batch, scale_k // 2, 2, n).transpose(0, 1, 3, 2).copy()
    )
    return a_raw, b_raw, {"scale_a.bin": scale_a, "scale_b.bin": scale_b_file}, golden


def _prepare_fp8_mix(args):
    """Prepare fp8 MIX data (qbmm gen_data_mix.py scale pattern)."""
    m, n, k, batch = args.M, args.N, args.K, args.Batch
    rng = np.random.default_rng(20260904)
    a_raw, a_fp32 = generate_quantized_data((m, batch, k), "fp8", rng)
    b_raw, b_fp32 = generate_quantized_data((batch, k, n), "fp8", rng)
    pertoken_scale = X1_SCALE_VALUES[np.arange(m) % X1_SCALE_VALUES.size]
    scale = X2_SCALE_VALUES[np.arange(n) % X2_SCALE_VALUES.size]
    acc = np.einsum("mbk,bkn->mbn", a_fp32, b_fp32, optimize=True).astype(np.float32)
    golden = (acc * pertoken_scale.reshape(m, 1, 1) * scale.reshape(1, 1, n)).astype(
        _DTYPE_MAP[args.c_dtype]
    )
    return (
        a_raw,
        b_raw,
        {"scale.bin": scale, "pertoken_scale.bin": pertoken_scale},
        golden,
    )


def _prepare_hifp8(args):
    """Prepare hifp8 fixpipe data (qbmm gen_data_cube.py alignment)."""
    from en_dtypes import hifloat8

    m, n, k, batch = args.M, args.N, args.K, args.Batch
    rng = np.random.default_rng(20260803)
    a_codes = rng.integers(8, 30, size=(m, batch, k), dtype=np.uint8)
    b_codes = rng.integers(8, 30, size=(batch, k, n), dtype=np.uint8)
    a_fp32 = a_codes.view(hifloat8).astype(np.float32)
    b_fp32 = b_codes.view(hifloat8).astype(np.float32)
    scale_fp32_raw = rng.uniform(0.01, 2.0, size=n).astype(np.float32)
    scale_bits = scale_fp32_raw.view(np.uint32) & np.uint32(FIXPIPE_DEQ_SCALE_MASK)
    scale_effective = scale_bits.view(np.float32)
    scale_u64 = scale_bits.astype(np.uint64) | np.uint64(FIXPIPE_DEQ_SCALE_FLAG)
    acc = np.einsum("mbk,bkn->mbn", a_fp32, b_fp32, optimize=True).astype(np.float32)
    golden = (acc * scale_effective.reshape(1, 1, n)).astype(_DTYPE_MAP[args.c_dtype])
    return a_codes, b_codes, {"scale.bin": scale_u64}, golden


def _prepare_data(args):
    """Generate quantized data, scales, and golden result in one place."""
    if args.dtype in ("fp8_e4m3", "fp4_e2m1"):
        a_raw, b_raw, scale_files, golden = _prepare_mx(args)
    elif args.dtype == "fp8":
        a_raw, b_raw, scale_files, golden = _prepare_fp8_mix(args)
    elif args.dtype == "hifp8":
        a_raw, b_raw, scale_files, golden = _prepare_hifp8(args)
    else:
        raise ValueError(f"Unsupported dtype: {args.dtype}")
    return TqbmmGeneratedData(a_raw, b_raw, scale_files, golden)


def _write_bin(path, arr):
    """Write an array to a .bin file, using view(np.uint8) for typed dtypes."""
    if hasattr(arr, "view"):
        arr.view(np.uint8).tofile(path)
    else:
        arr.tofile(path)


def _join_path(d, name):
    return os.path.join(d, name)


def _write_data(args, data):
    """Write all .bin artifacts to output_dir."""
    d = args.output_dir
    _write_bin(_join_path(d, "input_a.bin"), data.a_raw)
    _write_bin(_join_path(d, "input_b.bin"), data.b_raw)
    for name, arr in data.scale_files.items():
        _write_bin(_join_path(d, name), arr)
    np.zeros(args.M * args.Batch * args.N, dtype=_DTYPE_MAP[args.c_dtype]).tofile(
        _join_path(d, "initial_c.bin")
    )
    data.golden.tofile(_join_path(d, "golden_c.bin"))


def generate(args):
    if min(args.M, args.N, args.K, args.Batch) <= 0:
        raise ValueError("M/N/K/Batch must be positive")
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(args.output_dir), "output"), exist_ok=True)
    data = _prepare_data(args)
    _write_data(args, data)


def main():
    parser = argparse.ArgumentParser(
        description="Generate transpose_quant_batch_matmul input and golden data."
    )
    parser.add_argument("M", type=int)
    parser.add_argument("N", type=int)
    parser.add_argument("K", type=int)
    parser.add_argument("Batch", type=int)
    parser.add_argument(
        "--dtype",
        type=str,
        default="fp8_e4m3",
        choices=["fp8_e4m3", "fp4_e2m1", "hifp8", "fp8"],
    )
    parser.add_argument(
        "--c-dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16"],
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Directory to write .bin files"
    )
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = os.path.dirname(os.path.abspath(__file__))
    generate(args)


if __name__ == "__main__":
    main()
