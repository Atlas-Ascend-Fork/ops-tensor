#!/usr/bin/env python3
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

import numpy as np


def _fp32_to_bf16_u16(arr_fp32):
    u32 = arr_fp32.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def _bf16_u16_to_fp32(arr_bf16):
    return (arr_bf16.astype(np.uint32) << 16).view(np.float32)


def _cast_input(arr_fp32, dtype):
    if dtype == "float16":
        storage = arr_fp32.astype(np.float16)
        return storage, storage.astype(np.float32)
    storage = _fp32_to_bf16_u16(arr_fp32)
    return storage, _bf16_u16_to_fp32(storage)


def _symmetrize(a_fp32, fill):
    if fill == "up":
        tri = np.triu(a_fp32)
        return tri + np.triu(a_fp32, 1).swapaxes(-1, -2)
    tri = np.tril(a_fp32)
    return tri + np.tril(a_fp32, -1).swapaxes(-1, -2)


def gen_gemm_symm_data(m, n, batch, alpha, beta, dtype, fill, seed=42):
    input_dir = "./input"
    output_dir = "./output"
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    mask = (
        np.tril(np.ones((m, m), dtype=bool), -1)
        if fill == "up"
        else np.triu(np.ones((m, m), dtype=bool), 1)
    )
    a_dirty = np.where(
        mask,
        np.float32(999.0),
        rng.uniform(-1.0, 1.0, (batch, m, m)).astype(np.float32),
    )
    a, a_fp32 = _cast_input(a_dirty.astype(np.float32), dtype)
    a_sym = _symmetrize(a_fp32, fill)

    b, b_fp32 = _cast_input(
        rng.uniform(-1.0, 1.0, (batch, m, n)).astype(np.float32), dtype
    )
    c, c_fp32 = _cast_input(
        rng.uniform(-1.0, 1.0, (batch, m, n)).astype(np.float32), dtype
    )

    prod = np.matmul(a_sym, b_fp32)
    golden_fp32 = alpha * prod if beta == 0 else alpha * prod + beta * c_fp32
    golden = (
        golden_fp32.astype(np.float16)
        if dtype == "float16"
        else _fp32_to_bf16_u16(golden_fp32)
    )

    a.tofile(os.path.join(input_dir, "input_a.bin"))
    b.tofile(os.path.join(input_dir, "input_b.bin"))
    c.tofile(os.path.join(input_dir, "input_c.bin"))
    golden.tofile(os.path.join(output_dir, "golden_c.bin"))
    print(
        f"[INFO] Generated gemm_symm data: batch={batch}, m={m}, n={n}, dtype={dtype}, "
        f"fill={fill}, alpha={alpha}, beta={beta}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate gemm_symm inplace test data")
    parser.add_argument("m", type=int, help="M dimension (= reduction K)")
    parser.add_argument("n", type=int, help="N dimension")
    parser.add_argument("batch", type=int, help="Batch dimension")
    parser.add_argument("alpha", type=float, help="A_sym @ B scale")
    parser.add_argument("beta", type=float, help="C scale")
    parser.add_argument("dtype", type=str, choices=["float16", "bfloat16"])
    parser.add_argument("fill", type=str, choices=["up", "low"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    gen_gemm_symm_data(
        args.m,
        args.n,
        args.batch,
        args.alpha,
        args.beta,
        args.dtype,
        args.fill,
        args.seed,
    )
