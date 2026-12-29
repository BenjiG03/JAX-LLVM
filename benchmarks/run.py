"""Compares JAX-LLVM with XLA on the programs of a suite.

    python benchmarks/run.py SUITE [--only WORDS] [--seconds 0.5] [--rounds 2] [--json FILE] [--baseline FILE]

Nothing but the environment variables distinguishes the versions.  Besides the best run times, this reports the
average number of busy cores (processor time divided by elapsed time), the time of the first call, which compiles
the program, and the peak memory of a process that executes nothing else.

Other processes on the computer disturb the measurements.  Therefore the versions take turns for some rounds, and
there is a warning if others were busy during the best one.
"""

import argparse
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DIRECTORY = pathlib.Path(__file__).resolve().parent
VERSIONS = {
    "jax": {"JAX_LLVM": "0"},
    "one thread": {"JAX_LLVM": "1", "JAX_LLVM_NUM_THREADS": "1"},
    "jax-llvm": {"JAX_LLVM": "1"},
}
MEMORY_VERSIONS = "jax", "jax-llvm"
TOLERANCE = 2e-5  # relative difference between results; some programs use single precision
NOTICEABLE_LOAD = 1.0  # processor cores that others use
PROCESSES_FOR_MEMORY = 4  # at the same time, since they do not disturb each other's measurements


def measure(options, variables: dict[str, str], output: pathlib.Path) -> dict[str, dict]:
    command = [sys.executable, DIRECTORY / "measure.py", options.suite, "--output", output]
    command += ["--only", options.only, "--seconds", str(options.seconds)]
    subprocess.run(command, env=os.environ | variables, stdout=subprocess.DEVNULL, check=True)
    return json.loads((output / "measurements.json").read_text())


def measure_peak_memory(options, report: dict[str, dict]) -> None:
    def measure_one(name: str, version: str) -> None:
        with tempfile.TemporaryDirectory() as output:
            command = [sys.executable, DIRECTORY / "measure.py", options.suite, "--peak-memory-of", name]
            subprocess.run(
                [*command, "--output", output],
                env=os.environ | VERSIONS[version],
                stdout=subprocess.DEVNULL,
                check=True,
            )
            report[name][version]["peak_memory"] = json.loads(pathlib.Path(output, "peak_memory.json").read_text())

    with ThreadPoolExecutor(PROCESSES_FOR_MEMORY) as executor:
        list(executor.map(lambda task: measure_one(*task), [(name, v) for name in report for v in MEMORY_VERSIONS]))


def check(name: str, file: str, versions: dict[str, pathlib.Path]) -> None:
    """Small elements may result from cancellation, so differences are compared with the largest one."""
    expected = np.load(versions["jax"] / file)
    for version, directory in versions.items():
        actual = np.load(directory / file)
        for key in expected.files:
            scale = max(1, np.max(np.abs(expected[key]), initial=0))
            difference = np.max(np.abs(actual[key].astype(complex) - expected[key]), initial=0)
            assert difference <= TOLERANCE * scale, f"{version} has different results for {name}: {difference}"


def warn_about_other_processes(report: dict[str, dict]) -> None:
    loads = {
        name: max(measured["cores_of_others"] for measured in versions.values()) for name, versions in report.items()
    }
    disturbed = {name: load for name, load in loads.items() if load > NOTICEABLE_LOAD}
    if disturbed:
        print("\nOther processes were busy during these measurements, which should be repeated (number of cores):")
        print("\n".join(f"  {name}: {load:.1f}" for name, load in disturbed.items()))


def geometric_mean(numbers) -> float:
    return math.exp(np.mean(np.log(list(numbers))))


def print_table(report: dict[str, dict]) -> None:
    width = max(map(len, report)) + 1
    print(
        f"{'':{width}}{'best run [ms]':^33}{'speedup vs.':^18}{'busy cores':^16}{'1st call [s]':^16}{'peak [MB]':^16}"
    )
    print(
        f"{'':{width}}{'jax':>11}{'one thread':>11}{'jax-llvm':>11}{'jax':>9}{'1 thread':>9}"
        + f"{'jax':>8}{'ours':>8}" * 3
    )
    for name, versions in report.items():
        xla, one_thread, ours = (versions[version] for version in VERSIONS)
        pairs = [f"{xla[key]:8.{digits}f}{ours[key]:8.{digits}f}" for key, digits in
                 (("busy_cores", 1), ("first_call", 2), ("peak_memory", 0))]  # fmt: skip
        print(
            f"{name:{width}}{xla['best'] * 1e3:11.3f}{one_thread['best'] * 1e3:11.3f}{ours['best'] * 1e3:11.3f}"
            f"{xla['best'] / ours['best']:8.1f}x{one_thread['best'] / ours['best']:8.1f}x{''.join(pairs)}"
        )
    speedups = [versions["jax"]["best"] / versions["jax-llvm"]["best"] for versions in report.values()]
    print(f"\ngeometric mean of the speedups vs. jax: {geometric_mean(speedups):.2f}x")


def print_changes(report: dict[str, dict], baseline: dict[str, dict]) -> None:
    """Run times relative to earlier results."""
    print(f"\nrun time divided by that of the baseline:{'one thread':>12}{'jax-llvm':>10}")
    common = [name for name in report if name in baseline]
    ratios = {
        version: [report[name][version]["best"] / baseline[name][version]["best"] for name in common]
        for version in ("one thread", "jax-llvm")
    }
    for name, one_thread, ours in zip(common, *ratios.values()):
        print(f"{name:42}{one_thread:10.2f}{ours:10.2f}")
    print(f"{'geometric mean':42}" + "".join(f"{geometric_mean(numbers):10.2f}" for numbers in ratios.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=sorted(path.stem for path in (DIRECTORY / "suites").glob("*.py")))
    parser.add_argument("--only", default="", help="a part of the names of the programs to measure")
    parser.add_argument("--seconds", type=float, default=0.5, help="time spent on each program, version and round")
    parser.add_argument("--rounds", type=int, default=2, help="how often each version is measured")
    parser.add_argument("--json", type=pathlib.Path, help="where to store the measurements")
    parser.add_argument("--baseline", type=pathlib.Path, help="earlier measurements to compare with")
    options = parser.parse_args()
    report: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as directory:
        results = {version: pathlib.Path(directory, version) for version in VERSIONS}
        for version, variables in [*VERSIONS.items()] * options.rounds:
            results[version].mkdir(exist_ok=True)
            for name, measured in measure(options, variables, results[version]).items():
                versions = report.setdefault(name, {})
                versions[version] = min(versions.get(version, measured), measured, key=lambda run: run["best"])
        for name, versions in report.items():
            check(name, f"{versions['jax'].pop('number')}.npz", results)
    measure_peak_memory(options, report)
    print_table(report)
    warn_about_other_processes(report)
    if options.baseline:
        print_changes(report, json.loads(options.baseline.read_text()))
    if options.json:
        options.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
