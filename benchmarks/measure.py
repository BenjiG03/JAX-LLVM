"""Measures the programs of a suite in this process; ``run.py`` calls this for every version.

    python benchmarks/measure.py SUITE [--only WORDS] [--seconds 1] [--output DIRECTORY]
    python benchmarks/measure.py SUITE --peak-memory-of PROGRAM --output DIRECTORY

The directory receives the measurements and the results of the programs.
"""

import argparse
import importlib
import json
import math
import os
import pathlib
import sys
import time
from collections.abc import Callable, Iterator

os.environ.setdefault("UCX_TLS", "self")  # JAX-FEM loads PETSc, which starts MPI
DIRECTORY = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(DIRECTORY / "suites"), str(DIRECTORY.parent / "tests")]

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402

MEGABYTE = 1 << 20
MEASURES_MEMORY = sys.platform == "linux"


def measure_peak_memory(compiled, arguments) -> float:
    """The greatest size of this process in megabytes while it compiles the program and calls it some times.

    This includes Python and all packages.  No other program may have been executed before, because it would leave
    memory behind that this one can use.
    """
    if not MEASURES_MEMORY:
        return math.nan
    pathlib.Path("/proc/self/clear_refs").write_text("5")  # forgets how large the process was during the preparation
    for _ in range(3):
        jax.block_until_ready(compiled(*arguments))
    lines = pathlib.Path("/proc/self/status").read_text().splitlines()
    return next(int(line.split()[1]) for line in lines if line.startswith("VmHWM")) * 1024 / MEGABYTE


def processor_time_of_computer() -> float:
    """How many seconds all processors together have worked for all processes since the computer was started."""
    times = psutil.cpu_times()
    return times.user + times.system + getattr(times, "nice", 0)


def programs(suite: str, words: str = "", exactly: bool = False) -> Iterator[tuple[str, Callable, list]]:
    """Names, functions and arguments of the programs in a suite whose names contain or are these words."""
    for name, program in importlib.import_module(suite).programs().items():
        if words == name if exactly else words in name:
            try:
                # Functions prepare the programs that need more time or memory for this.
                function, *arguments = program() if callable(program) else program
            except ImportError as error:
                print(f"skipping {name}: {error}", file=sys.stderr)
            else:
                yield name, function, jax.tree.map(jnp.asarray, arguments)


def measure(compiled, arguments, seconds: float) -> tuple:
    """The first call compiles the program."""
    start = time.perf_counter()
    result = jax.block_until_ready(compiled(*arguments))
    first_call = time.perf_counter() - start
    time.sleep(0.3)  # idle threads of other libraries spin for a while
    durations, start = [], time.perf_counter()
    processor_start, computer_start = time.process_time(), processor_time_of_computer()
    while len(durations) < 3 or time.perf_counter() - start < seconds:
        call_start = time.perf_counter()
        jax.block_until_ready(compiled(*arguments))
        durations.append(time.perf_counter() - call_start)
    elapsed = time.perf_counter() - start
    busy_cores = (time.process_time() - processor_start) / elapsed
    all_busy_cores = (processor_time_of_computer() - computer_start) / elapsed
    return result, {
        "first_call": first_call,
        "best": min(durations),
        "median": sorted(durations)[len(durations) // 2],
        "busy_cores": busy_cores,
        "cores_of_others": max(0, all_busy_cores - busy_cores),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=sorted(path.stem for path in (DIRECTORY / "suites").glob("*.py")))
    parser.add_argument("--only", default="", help="a part of the names of the programs to measure")
    parser.add_argument("--seconds", type=float, default=1.0, help="time spent on each program")
    parser.add_argument("--peak-memory-of", metavar="PROGRAM", help="measure nothing but the memory of this program")
    parser.add_argument("--output", type=pathlib.Path)
    options = parser.parse_args()
    if options.peak_memory_of:
        (program,) = (rest for name, *rest in programs(options.suite, options.peak_memory_of, exactly=True))
        function, arguments = program
        peak = measure_peak_memory(jax.jit(function), arguments)
        (options.output / "peak_memory.json").write_text(json.dumps(peak))
        return
    reports = {}
    for number, (name, function, arguments) in enumerate(programs(options.suite, options.only)):
        result, report = measure(jax.jit(function), arguments, options.seconds)
        print(name, report, flush=True)
        reports[name] = {"number": number, **report}
        if options.output:
            leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(result)]
            np.savez(options.output / f"{number}.npz", *leaves)
    if options.output:
        (options.output / "measurements.json").write_text(json.dumps(reports))


if __name__ == "__main__":
    main()
