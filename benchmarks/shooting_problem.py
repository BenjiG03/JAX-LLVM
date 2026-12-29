"""The benchmark problem: energy levels of a quartic oscillator by the shooting method.

The Schroedinger equation ``psi'' = 2 (V(x) - E) psi`` with the potential
``V(x) = x^2 / 2 + coupling x^4`` is integrated from the left to the right end
of an interval with the classical Runge-Kutta method.  The number of zeros of
``psi`` tells whether the trial energy ``E`` lies above or below the wanted
level, which is then located by bisection.

Every implementation provides two functions that take arrays of levels and
couplings and return the energy for each pair:

* ``sequential`` shoots for one energy at a time (scalar code),
* ``batched`` shoots for all energies simultaneously (SIMD code).

All pairs are treated as independent problems, so that every implementation
performs the same arithmetic.
"""

import statistics
import time
from typing import NamedTuple

import numpy as np

LEFT_END, RIGHT_END = -6.0, 6.0
STEP_COUNT = 2000
STEP_SIZE = (RIGHT_END - LEFT_END) / STEP_COUNT
BISECTION_COUNT = 50
MAXIMUM_ENERGY = 60.0
INITIAL_SLOPE = 1e-6
VARIANTS = ("sequential", "batched")


class Measurement(NamedTuple):
    energies: np.ndarray
    best: float  # run time in seconds
    median: float
    busy_cores: float  # processor time divided by elapsed time


def problems(variant: str, all_cores: bool) -> tuple[np.ndarray, np.ndarray]:
    """Levels and couplings."""
    if variant == "sequential" and not all_cores:
        return np.arange(8), np.full(8, 0.1)
    count = 1024 if all_cores else 256
    return np.arange(count) % 8, np.linspace(0.01, 1.0, count)


def measure(function, arguments, seconds: float) -> Measurement:
    """Calls a function repeatedly; the first call may compile it."""
    start = time.perf_counter()
    energies = np.asarray(function(*arguments))
    first_call = time.perf_counter() - start
    if first_call > 2 * seconds:  # NumPy, where nothing is compiled and repetitions take too long
        return Measurement(energies, first_call, first_call, 1)
    durations, begin, processor_begin = [], time.perf_counter(), time.process_time()
    while time.perf_counter() < begin + seconds or len(durations) < 5:
        start = time.perf_counter()
        function(*arguments)
        durations.append(time.perf_counter() - start)
    busy_cores = (time.process_time() - processor_begin) / (time.perf_counter() - begin)
    return Measurement(energies, min(durations), statistics.median(durations), busy_cores)
