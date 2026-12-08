#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-only tests of example serialization, staged golden and failure reporting; no NPU execution."""

import argparse
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from gen_grouped_weight_antiquant import (
    generate,
    dequantize,
    weight_dtype,
    pack_int4,
    unpack_int4,
)
from verify_grouped_weight_antiquant import verify
import gen_grouped_weight_antiquant
import verify_grouped_weight_antiquant


class WeightAntiquantExampleData(unittest.TestCase):
    def test_int4_csv_entries_use_generator_kernel_and_verifier_routes(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))
        import run_case

        example = Path(__file__).resolve().parents[1]
        conf = run_case.load_conf(example / "grouped_matmul_weight_antiquant.conf")
        with (example / "grouped_matmul_weight_antiquant.csv").open(
            newline=""
        ) as stream:
            rows = [
                row for row in csv.DictReader(stream) if row["weightDtype"] == "int4"
            ]
        self.assertEqual(len(rows), 16)
        with tempfile.TemporaryDirectory() as temp:
            for row in rows:
                directory = Path(temp) / row["caseName"]
                runtime = {"$OUTPUT_DIR": str(directory)}
                gen_args = run_case.build_args(
                    run_case.get_section_entries(conf, "gen_data")[0], row, runtime
                )
                with patch.object(sys, "argv", ["gen_data", *gen_args]):
                    gen_grouped_weight_antiquant.main()
                kernel_args = run_case.build_args(
                    run_case.get_section_entries(conf, "kernel")[0], row, runtime
                )
                self.assertEqual(len(kernel_args), 13)
                self.assertEqual(
                    kernel_args[1:4], [row[key] for key in ("m", "n", "k")]
                )
                golden = (directory / "golden_y.bin").read_bytes()
                (directory / "npu_out.bin").write_bytes(golden)
                verify_args = run_case.build_args(
                    run_case.get_section_entries(conf, "verify")[0], row, runtime
                )
                with (
                    patch.object(sys, "argv", ["verify", *verify_args]),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    verify_grouped_weight_antiquant.main()

    def test_dimension_lists_and_invalid_configurations(self):
        parse = gen_grouped_weight_antiquant.parse_dimensions
        self.assertEqual(parse("5", "32", "64", 3), (None, (5, 32, 64)))
        self.assertEqual(parse("[3]", "[20]", "[18]", 1), ([(3, 18, 20)], (3, 20, 18)))
        self.assertEqual(
            parse("3;0;2", "20;18;36", "18;34;22", 3),
            ([(3, 18, 20), (0, 34, 18), (2, 22, 36)], (5, 36, 34)),
        )
        for m, n, k, groups in (
            ("3;2", "20", "18;22", 2),
            ("3;2", "20;36", "18", 2),
            ("3;2", "20;36", "18;22", 3),
            ("3;2", "20;36;18", "18;22", 2),
            ("3;", "20;36", "18;22", 2),
            ("-1;2", "20;36", "18;22", 2),
            ("3;2", "0;36", "18;22", 2),
            ("3;2", "20;36", "18;0", 2),
            ("3;2", "20;4097", "18;22", 2),
            ("1048576;1", "20;36", "18;22", 2),
            ("3junk", "20", "18", 1),
            ("[]", "[]", "[]", 1),
        ):
            with (
                self.subTest(m=m, n=n, k=k, groups=groups),
                self.assertRaises(ValueError),
            ):
                parse(m, n, k, groups)

    def test_int4_tensor_list_variable_shapes(self):
        shapes = [(3, 18, 20), (0, 34, 18), (2, 22, 36)]
        with tempfile.TemporaryDirectory() as temp:
            for dtype in ("float16", "bfloat16"):
                for offset in (0, 1):
                    outputs = []
                    for trans in (0, 1):
                        directory = Path(temp) / f"{dtype}_{offset}_{trans}"
                        args = argparse.Namespace(
                            groups=3,
                            m="3;0;2",
                            k="18;34;22",
                            n="20;18;36",
                            x_dtype=dtype,
                            weight_dtype="int4",
                            bias_dtype=dtype,
                            trans=trans,
                            offset=offset,
                            list_type=0,
                            group_list="3;3;5",
                            seed=73,
                            output_dir=str(directory),
                        )
                        generate(args)
                        expected = {
                            name: bytearray()
                            for name in ("x", "weight", "scale", "bias", "golden_y")
                        }
                        if offset:
                            expected["offset"] = bytearray()
                        for i, (m, k, n) in enumerate(shapes):
                            child = argparse.Namespace(**vars(args))
                            child.groups, child.m, child.k, child.n = 1, m, k, n
                            child.group_list, child.seed = str(m), 73 + i
                            child.output_dir = str(directory / str(i))
                            generate(child)
                            for name in expected:
                                expected[name].extend(
                                    (
                                        Path(child.output_dir) / (name + ".bin")
                                    ).read_bytes()
                                )
                        for name, payload in expected.items():
                            self.assertEqual(
                                (directory / (name + ".bin")).read_bytes(), payload
                            )
                        self.assertEqual(
                            (directory / "weight.bin").stat().st_size,
                            sum(k * n // 2 for _, k, n in shapes),
                        )
                        self.assertEqual(
                            (directory / "golden_y.bin").stat().st_size,
                            sum(m * n * 2 for m, _, n in shapes),
                        )
                        outputs.append((directory / "golden_y.bin").read_bytes())
                    self.assertEqual(outputs[0], outputs[1])
            args.k = "18;34"
            with self.assertRaises(ValueError):
                generate(args)

    def test_all_supported_configs_and_physical_transpose(self):
        configs = 0
        with tempfile.TemporaryDirectory() as temp:
            for x in ("float16", "bfloat16"):
                for w in ("int8", "float8_e4m3fn", "float8_e5m2", "hifloat8"):
                    for offset in (0, 1) if w == "int8" else (0,):
                        for bias in ("none", x) + (
                            ("float32",) if x == "bfloat16" else ()
                        ):
                            outputs = []
                            weights = []
                            for trans in (0, 1):
                                directory = Path(temp) / str(trans)
                                args = argparse.Namespace(
                                    groups=3,
                                    m=6,
                                    k=17,
                                    n=19,
                                    x_dtype=x,
                                    weight_dtype=w,
                                    bias_dtype=bias,
                                    trans=trans,
                                    offset=offset,
                                    list_type=trans,
                                    group_list="0;2;4" if trans else "0;2;6",
                                    seed=73,
                                    output_dir=str(directory),
                                )
                                generate(args)
                                outputs.append(
                                    (directory / "golden_y.bin").read_bytes()
                                )
                                dtype = weight_dtype(w)
                                shape = (3, 19, 17) if trans else (3, 17, 19)
                                physical = np.fromfile(
                                    directory / "weight.bin", dtype=dtype
                                ).reshape(shape)
                                weights.append(
                                    np.ascontiguousarray(
                                        physical.transpose(0, 2, 1)
                                        if trans
                                        else physical
                                    ).tobytes()
                                )
                                self.assertEqual(len(outputs[-1]), 6 * 19 * 2)
                                self.assertEqual(
                                    (directory / "golden_weight.bin").stat().st_size,
                                    3 * 17 * 19 * 2,
                                )
                                with contextlib.redirect_stdout(io.StringIO()):
                                    verify(
                                        directory / "golden_y.bin",
                                        directory / "golden_y.bin",
                                        6,
                                        19,
                                        x,
                                        0,
                                        0,
                                    )
                                configs += 1
                            self.assertEqual(outputs[0], outputs[1])
                            self.assertEqual(weights[0], weights[1])
        self.assertEqual(configs, 50)

    def test_signed_int4_roundtrip_and_nibble_order(self):
        values = np.arange(-8, 8, dtype=np.int8)
        packed = pack_int4(values)
        self.assertEqual(packed[0], 0x98)
        self.assertEqual(packed[-1], 0x76)
        np.testing.assert_array_equal(unpack_int4(packed, values.shape), values)
        for bad in (np.array([0, 8]), np.array([-9, 0]), np.array([1])):
            with self.assertRaises(ValueError):
                pack_int4(bad)

    def test_int4_transpose_offset_bias_and_empty_expert(self):
        with tempfile.TemporaryDirectory() as temp:
            for dtype in ("float16", "bfloat16"):
                for offset in (0, 1):
                    for bias in ("none", dtype) + (
                        ("float32",) if dtype == "bfloat16" else ()
                    ):
                        golden = []
                        for trans in (0, 1):
                            args = argparse.Namespace(
                                groups=3,
                                m=6,
                                k=18,
                                n=20,
                                x_dtype=dtype,
                                weight_dtype="int4",
                                bias_dtype=bias,
                                trans=trans,
                                offset=offset,
                                list_type=1,
                                group_list="2;0;4",
                                seed=73,
                                output_dir=temp,
                            )
                            generate(args)
                            directory = Path(temp)
                            self.assertEqual(
                                (directory / "weight.bin").stat().st_size,
                                3 * 18 * 20 // 2,
                            )
                            golden.append((directory / "golden_y.bin").read_bytes())
                        self.assertEqual(golden[0], golden[1])
            args.k, args.n, args.trans = 17, 19, 0
            with self.assertRaises(ValueError):
                generate(args)
            args.trans = 1
            with self.assertRaises(ValueError):
                generate(args)

    def test_add_and_mul_round_independently(self):
        # Broad finite grid includes values for which fused FP32 affine is different.
        for dtype in (np.float16, ml_dtypes.bfloat16):
            w = np.arange(-128, 128, dtype=np.int16).astype(np.int8).reshape(1, 256, 1)
            offsets = np.linspace(-0.49, 0.49, 31).astype(dtype).reshape(1, 31)
            scales = np.linspace(0.03, 0.12, 31).astype(dtype).reshape(1, 31)
            staged = dequantize(w, scales, offsets, "int8", dtype)
            fused = (
                (w.astype(np.float32) + offsets.astype(np.float32)[:, None, :])
                * scales.astype(np.float32)[:, None, :]
            ).astype(dtype)
            self.assertTrue(
                np.any(staged.astype(np.float32) != fused.astype(np.float32))
            )

    def test_verifier_rejects_single_element_corruption_nonfinite_and_size(self):
        with tempfile.TemporaryDirectory() as temp:
            golden, actual = Path(temp) / "golden.bin", Path(temp) / "actual.bin"
            np.ones((3, 5), dtype=np.float16).tofile(golden)
            for bad in (2.0, float("nan"), float("inf")):
                values = np.ones(15, dtype=np.float16)
                values[7] = bad
                values.tofile(actual)
                with (
                    self.assertRaises(ValueError),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    verify(golden, actual, 3, 5, "float16", 0.003, 0.003)
            actual.write_bytes(golden.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                verify(golden, actual, 3, 5, "float16", 0.003, 0.003)

    def test_invalid_groups_and_fp8_offset_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args = argparse.Namespace(
                groups=3,
                m=6,
                k=17,
                n=19,
                x_dtype="float16",
                weight_dtype="int8",
                bias_dtype="none",
                trans=0,
                offset=0,
                list_type=0,
                group_list="0;4;3",
                seed=73,
                output_dir=temp,
            )
            with self.assertRaises(ValueError):
                generate(args)
            args.weight_dtype, args.offset = "float8_e4m3fn", 1
            with self.assertRaises(ValueError):
                generate(args)


if __name__ == "__main__":
    unittest.main()
