"""Compares JAX-LLVM with XLA, NumPy, Numba and Rust, see ``shooting_problem.py``.

    python benchmarks/run_shooting.py [--all-cores] [--seconds 2] [--skip-numpy] [--json FILE]

By default, all implementations use one core.  With ``--all-cores``, the versions
of Numba and Rust are written with ``prange`` and rayon, whereas the JAX program
remains the same.

Compilation is excluded: every function is called once before it is timed.  This
reports the best and the median of repeated runs, and the average number of busy
cores (processor time divided by elapsed time).  All implementations have to
agree on the energies.
"""

import argparse
import ctypes
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import shooting_numba
import shooting_numpy
from shooting_problem import BISECTION_COUNT, STEP_COUNT, VARIANTS, Measurement, measure, problems

DIRECTORY = pathlib.Path(__file__).resolve().parent


def rust_function(name):
    library = ctypes.CDLL(str(DIRECTORY / "rust_shooting" / "target" / "release" / "librust_shooting.so"))
    function = getattr(library, name)
    function.restype = None

    def call(levels, couplings):
        energies = np.empty(len(levels))
        pointers = [ctypes.c_void_p(array.ctypes.data) for array in (levels, couplings, energies)]
        function(*pointers, ctypes.c_size_t(len(levels)))
        return energies

    return call


def measure_jax(variant, options) -> dict[str, Measurement]:
    """The compiler is chosen by environment variables, so each version needs a process of its own."""
    versions = {"jax": {"JAX_LLVM": "0"}, "jax-llvm": {"JAX_LLVM": "1"}}
    if not options.all_cores:
        versions["jax-llvm"]["JAX_LLVM_NUM_THREADS"] = "1"
    command = [sys.executable, DIRECTORY / "shooting_jax.py", variant, str(options.all_cores), str(options.seconds)]
    outputs = {
        label: subprocess.run(command, env=os.environ | variables, capture_output=True, text=True, check=True).stdout
        for label, variables in versions.items()
    }
    return {label: Measurement(*json.loads(output)) for label, output in outputs.items()}


def implementations(variant, all_cores):
    """Pairs of a label and a function."""
    position = VARIANTS.index(variant)
    if all_cores:
        return {
            "numba prange": shooting_numba.compile_functions(parallel=True)[position],
            "  with fastmath": shooting_numba.compile_functions(fastmath=True, parallel=True)[position],
            "rust rayon": rust_function(f"shooting_{variant}_parallel"),
        }
    return {
        "numpy": getattr(shooting_numpy, variant),
        "numba": shooting_numba.compile_functions()[position],
        "numba (fastmath)": shooting_numba.compile_functions(fastmath=True)[position],
        "rust": rust_function(f"shooting_{variant}"),
        "rust (mul_add)": rust_function(f"shooting_{variant}_fused"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all-cores", action="store_true", help="compare versions that use all cores")
    parser.add_argument("--seconds", type=float, default=2.0, help="time spent on measuring each function")
    parser.add_argument("--skip-numpy", action="store_true")
    parser.add_argument("--json", type=pathlib.Path)
    options = parser.parse_args()
    subprocess.run(["cargo", "build", "--release", "--offline", "--quiet"], cwd=DIRECTORY / "rust_shooting", check=True)
    report = {}
    for variant in VARIANTS:
        arguments = problems(variant, options.all_cores)
        shots = BISECTION_COUNT * len(arguments[0])
        print(f"\n{variant}: {shots} shots of {STEP_COUNT} Runge-Kutta steps")
        print(
            f"{'':18}{'best [ms]':>12}{'median [ms]':>13}{'busy cores':>12}{'ns/step':>10}{'vs. numba':>11}"
            f"{'max. deviation':>16}"
        )
        numba, rust = ("numba prange", "rust rayon") if options.all_cores else ("numba", "rust")
        measurements = measure_jax(variant, options)
        for label, function in implementations(variant, options.all_cores).items():
            if not (label == "numpy" and options.skip_numpy):
                measurements[label] = measure(function, arguments, options.seconds)
        reference, reference_time = measurements[rust].energies, measurements[numba].best
        report[variant] = {}
        for label, (energies, best, median, busy_cores) in measurements.items():
            deviation = np.max(np.abs(energies - reference))
            assert deviation < 1e-8, f"{label} computes different energies"
            print(
                f"{label:18}{best * 1e3:12.3f}{median * 1e3:13.3f}{busy_cores:12.1f}"
                f"{best / (shots * STEP_COUNT) * 1e9:10.3f}{reference_time / best:10.2f}x{deviation:16.1e}"
            )
            report[variant][label] = {"best": best, "median": median, "busy_cores": busy_cores}
    if options.json:
        options.json.parent.mkdir(parents=True, exist_ok=True)
        options.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
