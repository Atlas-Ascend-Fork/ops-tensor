#!/usr/bin/env python3

# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
"""Byte-exact verification for the deterministic GMMAQ MX example."""

import argparse


def compare(expected_path, actual_path, name):
    with open(expected_path, "rb") as expected_file:
        expected = expected_file.read()
    with open(actual_path, "rb") as actual_file:
        actual = actual_file.read()
    if expected != actual:
        limit = min(len(expected), len(actual))
        first = next((i for i in range(limit) if expected[i] != actual[i]), limit)
        raise ValueError(
            f"{name} mismatch: expected={len(expected)} bytes, actual={len(actual)} bytes, "
            f"first_mismatch={first}"
        )
    print(f"[PASS] {name}: {len(actual)} bytes are identical")


def main():
    parser = argparse.ArgumentParser(description="Verify GMMAQ MX output")
    parser.add_argument("golden_y")
    parser.add_argument("actual_y")
    parser.add_argument("golden_scale")
    parser.add_argument("actual_scale")
    args = parser.parse_args()
    compare(args.golden_y, args.actual_y, "Y")
    compare(args.golden_scale, args.actual_scale, "YScale")


if __name__ == "__main__":
    main()
