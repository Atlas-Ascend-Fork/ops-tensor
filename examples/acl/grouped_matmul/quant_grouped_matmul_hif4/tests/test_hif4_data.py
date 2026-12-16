#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Round-trip both examples' CSV/CONF inputs and recompute golden from serialized bytes."""

import argparse
import contextlib
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
import gen_qgmm_hif4_data as data
from run_case import build_args, get_section_entries, load_conf
from verify_grouped_weight_antiquant import OUTPUT_DTYPES, verify

GROUPED = Path(__file__).resolve().parents[2]
NZ_N_BLOCK_SIZE = 16
MX_K_BLOCK_SIZE = 64


def unpack_hif4(path):
    packed = np.fromfile(path, np.uint8)
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(-1)
    return (codes & 7).astype(np.float32) / 4 * np.where(codes & 8, -1, 1)


def read_scale(path, rows, slots, split_halves):
    raw = np.fromfile(path, "<u2")
    halves = (
        raw.reshape(slots, 2, rows).transpose(2, 0, 1)
        if split_halves
        else raw.reshape(rows, slots, 2)
    )
    return halves[:, :, 0].astype(np.uint32) | (halves[:, :, 1].astype(np.uint32) << 16)


def dequant_hif4(values, scale):
    # Independent scalar bit decoding of the on-disk scale, including Ea's mantissa.
    result = values.astype(np.float32).copy()
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            word = int(scale[row, col // 64])
            ea = word & 255
            factor = (1 + (ea & 3) / 4) * 2.0 ** ((ea >> 2) - 48)
            exponent = ((word >> (8 + col % 64 // 8)) & 1) + (
                (word >> (16 + col % 64 // 4)) & 1
            )
            result[row, col] *= factor * 2**exponent
    return result


def reconstruct(row, folder):
    e, m, n, k = (int(row[key]) for key in ("groups", "m", "n", "k"))
    split_k, mixed = row["layout"] == "tn", row["layout"] == "nz"
    lengths = np.fromfile(folder / "group_list.bin", "<i8")
    if row["listType"] == "0":
        lengths = np.diff(np.r_[0, lengths])
    np.testing.assert_equal(lengths.size, e)
    np.testing.assert_equal(lengths.sum(), k if split_k else m)
    s = (k + 63) // 64
    pitch = k // 64 + e if split_k else s
    a = (
        np.fromfile(folder / "input_a.bin", ml_dtypes.float8_e4m3fn)
        .astype(np.float32)
        .reshape(m, k)
        if mixed
        else unpack_hif4(folder / "input_a.bin").reshape((k, m) if split_k else (m, k))
    )
    if split_k:
        a = a.T
    b = unpack_hif4(folder / "input_b.bin")
    if mixed:
        b = (
            b.reshape(
                e,
                s,
                (n + NZ_N_BLOCK_SIZE - 1) // NZ_N_BLOCK_SIZE,
                NZ_N_BLOCK_SIZE,
                MX_K_BLOCK_SIZE,
            )
            .transpose(0, 2, 3, 1, 4)
            .reshape(
                e,
                ((n + NZ_N_BLOCK_SIZE - 1) // NZ_N_BLOCK_SIZE) * NZ_N_BLOCK_SIZE,
                s * MX_K_BLOCK_SIZE,
            )[:, :n, :k]
            .transpose(0, 2, 1)
        )
    elif split_k:
        b = b.reshape(k, n)
    elif row["layout"] == "nt":
        b = b.reshape(e, n, k).transpose(0, 2, 1)
    else:
        b = b.reshape(e, k, n)
    sa = (
        np.fromfile(folder / "scale_a.bin", np.uint8).reshape(m, 2 * s)
        if mixed
        else read_scale(folder / "scale_a.bin", m, pitch, split_k)
    )
    sb = read_scale(folder / "scale_b.bin", n, pitch, True) if split_k else None
    # NN stores one independent [S,2,N] block per expert.
    raw_b_scale = np.fromfile(folder / "scale_b.bin", "<u2")
    if not split_k:
        h = (
            raw_b_scale.reshape(e, s, 2, n).transpose(0, 3, 1, 2)
            if row["layout"] == "nn"
            else raw_b_scale.reshape(e, n, s, 2)
        )
        sb = h[..., 0].astype(np.uint32) | (h[..., 1].astype(np.uint32) << 16)
    dtype = OUTPUT_DTYPES[row["outputDtype"]]
    bias = (
        np.fromfile(folder / "bias.bin", dtype).astype(np.float32).reshape(e, n)
        if row["biasDtype"] != "none"
        else None
    )
    result = np.zeros((int(row["outputRows"]), n), np.float32)
    offset = 0
    for group, size in enumerate(lengths):
        size = int(size)
        if split_k:
            start = offset // 64 + group
            slots = (size + 63) // 64
            ag = dequant_hif4(
                a[:, offset : offset + size], sa[:, start : start + slots]
            )
            bg = dequant_hif4(
                b[offset : offset + size].T, sb[:, start : start + slots]
            ).T
            target = slice(group * m, (group + 1) * m)
        else:
            target = slice(offset, offset + size)
            ag = a[target]
            if mixed:
                factors = np.repeat(
                    2.0 ** (sa[target].astype(np.int32) - 127), 32, axis=1
                )[:, :k]
                ag = ag * factors.astype(np.float32)
            else:
                ag = dequant_hif4(ag, sa[target])
            bg = dequant_hif4(b[group].T, sb[group]).T
        result[target] = ag @ bg
        if bias is not None:
            result[target] += bias[group]
        offset += size
    return result.astype(dtype)


class Hif4DataTest(unittest.TestCase):
    def test_all_csv_cases_and_conf_mapping(self):
        for target in ("quant_grouped_matmul_hif4", "grouped_matmul_mxa8hif4"):
            folder = GROUPED / target
            conf = load_conf(folder / f"{target}.conf")
            with (folder / f"{target}.csv").open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                with (
                    self.subTest(target=target, case=row["caseName"]),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    output = Path(tmp)
                    runtime = {"$OUTPUT_DIR": tmp}
                    args = build_args(
                        get_section_entries(conf, "gen_data")[0], row, runtime
                    )
                    subprocess.run(
                        [
                            sys.executable,
                            str(GROUPED / "scripts" / conf["scripts"]["gen_data"]),
                            *args,
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    kernel_args = build_args(
                        get_section_entries(conf, "kernel")[0], row, runtime
                    )
                    self.assertEqual(len(kernel_args), 12)
                    self.assertEqual(
                        kernel_args[4:7],
                        [row["biasDtype"], row["outputDtype"], row["layout"]],
                    )
                    actual = reconstruct(row, output)
                    expected = np.fromfile(
                        output / "golden_c.bin", OUTPUT_DTYPES[row["outputDtype"]]
                    ).reshape(actual.shape)
                    np.testing.assert_array_equal(
                        actual.astype(np.float32), expected.astype(np.float32)
                    )
                    actual.tofile(output / "roundtrip.bin")
                    verify_args = build_args(
                        get_section_entries(conf, "verify")[0], row, runtime
                    )
                    verify_args[1] = str(output / "roundtrip.bin")
                    subprocess.run(
                        [
                            sys.executable,
                            str(GROUPED / "scripts" / conf["scripts"]["verify"]),
                            *verify_args,
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )

    def test_known_scale_bytes_and_k4_k8_boundaries(self):
        word = np.array([[0x000101C0, 0x000000C4]], np.uint32)
        decoded = data.expand_hif4_scale(word, 68)[0]
        np.testing.assert_array_equal(decoded[:12], [4] * 4 + [2] * 4 + [1] * 4)
        np.testing.assert_array_equal(decoded[64:], [2] * 4)
        words = np.array([[0x12345678], [0x90ABCDEF]], np.uint32)
        np.testing.assert_array_equal(
            data.serialize_hif4_scale(words, True), [0x5678, 0xCDEF, 0x1234, 0x90AB]
        )

    def test_invalid_configurations(self):
        base = dict(
            groups=2,
            m=17,
            n=64,
            k=64,
            mode="hif4",
            layout="nn",
            bias_dtype="none",
            output_dtype="float16",
            list_type=1,
            group_list="8;9",
        )
        for changes in (
            {"k": 2},
            {"n": 63},
            {"layout": "tn"},
            {"group_list": "8;-1"},
            {"group_list": "8;8"},
            {"bias_dtype": "float16"},
            {"mode": "mxa8hif4"},
            {"mode": "mxa8hif4", "layout": "nz", "k": 129},
            {"mode": "mxa8hif4", "layout": "nz", "k": 0},
            {"mode": "mxa8hif4", "layout": "nz", "n": 0},
            {"mode": "mxa8hif4", "layout": "nz", "k": 2, "n": 1},
            {"mode": "mxa8hif4", "layout": "nz", "bias_dtype": "bfloat16"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                data.validate(argparse.Namespace(**(base | changes)))

    def test_verifier_rejects_corruption_and_truncation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            golden, actual = Path(tmp) / "golden", Path(tmp) / "actual"
            np.ones(4, np.float16).tofile(golden)
            for values in ([1, 1, 1, 2], [1, 1, 1, np.nan], [1, 1, 1]):
                np.array(values, np.float16).tofile(actual)
                with self.assertRaises(ValueError):
                    verify(golden, actual, 2, 2, "float16", 0.002, 0.002)


if __name__ == "__main__":
    unittest.main()
