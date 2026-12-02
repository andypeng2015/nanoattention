#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "safetensors"]
# ///
"""Verify every weight in a converted Parakeet Q8_0 checkpoint against its GGUF.

    uv run tools/parakeet_check_q8_gguf.py MODEL.gguf CHECKPOINT_DIR

Dense tensors and Q8_0 scales are compared as raw bits. Each unsigned code
must recover the original signed code, and every affine bias must be exactly
-128 times the original scale. These checks cover all groups and coefficients.
"""

import argparse
from collections import Counter
import json
from math import prod
import mmap
from pathlib import Path

import numpy as np
from safetensors import safe_open

from parakeet_convert import F16, F32, GROUP, Q8_0, read_gguf, rename, shape_of


def verify(gguf, weights):
    metadata, tensors, start = read_gguf(gguf)
    if metadata.get("general.architecture") != "parakeet":
        raise ValueError("expected a Parakeet GGUF")
    remaining = set(weights.keys())
    totals = Counter()

    def weight(name, shape, dtype):
        if name not in remaining:
            raise ValueError(f"missing or repeated tensor: {name}")
        remaining.remove(name)
        value = weights.get_tensor(name)
        if value.shape != tuple(shape) or value.dtype != np.dtype(dtype):
            raise ValueError(f"{name}: expected {shape} {dtype}, found {value.shape} {value.dtype}")
        return value.reshape(-1)

    def check(name, actual, expected):
        if not np.array_equal(actual, expected):
            mismatches = int(np.count_nonzero(actual != expected))
            raise ValueError(f"{name}: {mismatches} elements differ")

    block_dtype = np.dtype([("scale_bits", "<u2"), ("codes", "i1", (GROUP,))])
    for source_name, dims, kind, offset in tensors:
        name = rename(source_name)
        count = prod(dims)
        offset += start
        if kind in (F16, F32):
            precision = 2 if kind == F16 else 4
            bits = f"<u{precision}"
            dense = weight(name, shape_of(source_name, dims), f"<f{precision}")
            original = np.frombuffer(gguf, bits, count, offset)
            check(name, dense.view(bits), original)
            totals[f"f{precision * 8}_tensors"] += 1
            totals[f"f{precision * 8}_elements"] += count
            continue

        if kind != Q8_0 or len(dims) != 2 or dims[0] % GROUP or not name.endswith(".weight"):
            raise ValueError(f"{source_name}: unsupported GGUF type {kind} or dimensions {dims}")
        cols, rows = dims
        groups = count // GROUP
        blocks = np.frombuffer(gguf, block_dtype, groups, offset)
        codes = weight(name, [rows, cols], "u1").reshape(groups, GROUP)
        # Flipping the sign bit undoes the unsigned affine zero point of 128.
        check(name, np.bitwise_xor(codes, 128).view("i1"), blocks["codes"])
        prefix = name.removesuffix(".weight")
        group_shape = [rows, cols // GROUP]
        scales = weight(prefix + ".scales", group_shape, "<f2")
        check(prefix + ".scales", scales.view("<u2"), blocks["scale_bits"])
        biases = weight(prefix + ".biases", group_shape, "<f2")
        # f32 represents every f16 multiplied by 2^7 exactly. Compare there
        # before any f16 rounding could hide an inexact or overflowing bias.
        expected = blocks["scale_bits"].view("<f2").astype("<f4") * np.float32(-128)
        check(prefix + ".biases", biases.astype("<f4").view("<u4"), expected.view("<u4"))
        totals["q8_0_tensors"] += 1
        totals["q8_0_groups"] += groups
        totals["q8_0_codes"] += count

    if remaining or not totals["q8_0_tensors"]:
        raise ValueError(f"expected a Q8_0 checkpoint with no extra tensors; unmatched: {sorted(remaining)}")
    return {"verified": True, "gguf_tensors": len(tensors), "safetensors_tensors": len(weights.keys()), **totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("checkpoint", type=Path, help="directory containing model.safetensors")
    args = parser.parse_args()
    with args.gguf.open("rb") as src:
        gguf = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ)
    with safe_open(args.checkpoint / "model.safetensors", framework="numpy") as weights:
        try:
            result = verify(gguf, weights)
        except ValueError as error:
            parser.exit(1, f"Verification failed: {error}\n")
    gguf.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
