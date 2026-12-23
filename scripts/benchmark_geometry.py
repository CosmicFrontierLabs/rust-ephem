"""Time the public geometry calls against the original NumPy implementation.

Build a release extension, then run from the repository root, for example

    python scripts/benchmark_geometry.py
    python scripts/benchmark_geometry.py --backends cpu wgpu metal

The native Rust CPU baseline always runs. The cpu backend runs the CubeCL
kernels on the host and requires the cubecl-cpu feature.
Use --dtype float32 for single-precision inputs and outputs. The NumPy
reference always computes in double precision with the same input values.
Each table shows median time per call. An asterisk marks the fastest result
for each helper. Use --jsonl for individual samples and maximum errors.
The reference file is executed as Python. Use a trusted copy. Warmed wall
times include input handling, host/device transfers, and NumPy result creation.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np

import rust_ephem as re

LABELS = {
    "numpy": "NumPy",
    "rust": "Rust CPU",
    "cpu": "CubeCL CPU",
    "wgpu": "wgpu",
    "metal": "Metal",
    "cuda": "CUDA",
    "hip": "HIP",
}


def benchmark(n: int, reference: dict[str, Any], options: argparse.Namespace) -> None:
    rng = np.random.default_rng(42)
    shape = n if n > 1 else None
    ra = rng.uniform(0, 360, shape)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, shape)))
    roll = rng.uniform(0, 360, shape)
    pair = (
        ra,
        dec,
        rng.uniform(0, 360, shape),
        np.degrees(np.arcsin(rng.uniform(-1, 1, shape))),
    )
    mounting = reference["attitude_matrix"](13, -9, 31)

    def composed(ra: Any, dec: Any, roll: Any, mounting: Any) -> Any:
        return reference["attitude_from_matrix"](
            reference["attitude_matrix"](ra, dec, roll) @ mounting
        )

    cases = {
        "radec_to_unit_vector": (ra, dec),
        "unit_vector_to_radec": (reference["radec_to_unit_vector"](ra, dec),),
        "angular_separation": pair,
        "position_angle": pair,
        "attitude_matrix": (ra, dec, roll),
        "attitude_from_matrix": (reference["attitude_matrix"](ra, dec, roll),),
        "instrument_attitude": (ra, dec, roll, mounting),
    }
    loops = max(1, 1000 // n)
    # Below the dispatch threshold CubeCL requests run native Rust.
    backends = ["numpy", "rust"]
    if n >= 131_072:
        backends.extend(dict.fromkeys(options.backends))
    scale, unit = (1000, "µs") if n < 1000 else (1, "ms")
    if not options.jsonl:
        size = "Scalar" if n == 1 else f"{n:,} rows"
        print(f"\n{size}  ·  {unit} per call")
        header = f"{'Helper':<20}" + "".join(f"  {LABELS[b]:>10}" for b in backends)
        header += "  Best vs NumPy"
        print(header)
        print("─" * len(header), flush=True)

    for name, inputs in cases.items():
        if options.dtype == "float32":
            inputs = tuple(np.asarray(x, dtype=np.float32) for x in inputs)
        baseline = composed if name == "instrument_attitude" else reference[name]
        expected = np.asarray(baseline(*inputs))
        medians = []
        for backend in backends:
            if backend in ("numpy", "rust"):
                os.environ["RUST_EPHEM_GPU"] = "0"
            else:
                os.environ["RUST_EPHEM_GPU"] = "1"
                os.environ["RUST_EPHEM_CUBECL_BACKEND"] = backend
            call = baseline if backend == "numpy" else getattr(re, name)
            if options.dtype == "float32" and backend != "numpy":
                call = partial(call, dtype=np.float32)
            actual = np.asarray(call(*inputs))
            if actual.shape != expected.shape or not np.isfinite(actual).all():
                raise ValueError(f"Invalid result from {backend} {name}")
            diff = np.abs(actual - expected)
            if name in {
                "unit_vector_to_radec",
                "attitude_from_matrix",
                "position_angle",
                "instrument_attitude",
            }:
                diff = np.minimum(diff, np.abs(360 - diff))
            times = []
            for _ in range(options.repeats):
                start = perf_counter_ns()
                for _ in range(loops):
                    call(*inputs)
                times.append((perf_counter_ns() - start) / loops / 1e6)
            medians.append(median(times))
            if not options.jsonl:
                continue
            print(
                json.dumps(
                    {
                        "rows": n,
                        "dtype": options.dtype,
                        "helper": name,
                        "backend": backend,
                        "median_ms": medians[-1],
                        "max_abs_error": float(np.max(diff)),
                        "samples_ms": times,
                    }
                ),
                flush=True,
            )
        if not options.jsonl:
            best = min(medians)
            cells = "".join(
                f"  {ms * scale:9.3f}{'*' if ms == best else ' '}" for ms in medians
            )
            print(f"{name:<20}{cells}  {medians[0] / best:12.2f}×", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "reference",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("numpy_geometry.py"),
        help="optional path to a trusted NumPy reference implementation",
    )
    parser.add_argument(
        "--backends",
        "--gpu",
        nargs="+",
        choices=["cpu", "wgpu", "metal", "cuda", "hip"],
        default=[],
    )
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[1, 4096, 131072, 1000000]
    )
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="emit one JSON record per helper and backend",
    )
    options = parser.parse_args()
    if options.repeats < 1 or min(options.rows) < 1:
        parser.error("rows and repeats must be positive")
    reference = runpy.run_path(str(options.reference))
    if not options.jsonl:
        print(
            f"Median time after warmup  ·  {options.dtype}  ·  {options.repeats} runs  ·  * fastest per helper"
        )
        if options.backends and min(options.rows) < 131_072:
            print(
                "CubeCL columns appear from 131,072 rows. Smaller batches use Rust CPU."
            )
    for n in options.rows:
        benchmark(n, reference, options)


if __name__ == "__main__":
    main()
