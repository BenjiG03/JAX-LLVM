"""Finds better values for one constant after the other by measuring programs.

Constants only influence decisions, so different values often result in the same
code.  Therefore a program is first translated to LLVM IR with values from the
whole range of a constant, which takes some milliseconds and happens in several
processes.  Only versions whose code differs are compiled and measured.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import math
import multiprocessing
import re
import signal
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, NamedTuple

import jax
import numpy as np
from jax._src.interpreters import mlir
from jaxlib.mlir import ir

from ..compiler.lowering import LONG_TIME, lower_program
from ..constants import Constant, observe_constants
from ..interception import WAKING_TIME, Interceptor, configure_runtime
from ..processor import core_count
from ..settings import OPTIONS, Fallback, Settings
from .selection import Range

POINTS = 9  # values that are distributed over a range at first
POINTS_NEARBY = 3  # on each side of the best one
LARGE_CODE, LARGEST_GROWTH = 2_000_000, 3.0  # characters of LLVM IR, and times the usual ones
TURN = 0.01  # seconds that a version is executed before it is the turn of the next one
ROUNDS, ROUNDS_FOR_DECISIONS = 7, 21
NAMES_AT_ONCE = 8  # constants whose influence is examined before looking at the clock
PAUSE = 0.001  # seconds of other work between executions, which matters for the times that threads wait
# Small gains rarely apply to other programs than those that are measured, in contrast to the disadvantages of values
# that are far away from the default.
SMALLEST_GAIN = 0.01  # of the run time, on average over all programs
LARGEST_LOSS = 0.05  # of the run time of a single program
SHARE_FOR_PREPARATION, SHARE_FOR_FINAL_CHECK = 0.2, 0.1  # of the available time

Values = Mapping[str, Any]  # of all constants that differ from the default

# The estimated duration of a loop tells the thread pool whether to wake threads, but does not change the code.
_ESTIMATED_TIME = re.compile(r"(call void @jax_llvm_parallel_for\(.*, i64 )(\d+)\)")
_SEVERAL_THREADS = re.compile("@jax_llvm_(parallel_for|run_team)")
# These matter while programs are executed, but not for their code.
MEMORY_CONSTANTS = frozenset({"runtime.cache_memory_share", "runtime.huge_pages_bytes", "runtime.largest_cache"})
THREAD_CONSTANTS = frozenset(
    {
        "runtime.active_waiting_time",
        "runtime.surplus_waiting_time",
        "runtime.team_waiting_time",
        "runtime.waking_time",
        "runtime.yielding_time",
    }
)
RUNTIME_CONSTANTS = MEMORY_CONSTANTS | THREAD_CONSTANTS


class OutOfTime(Exception):
    """The time that the user has granted is over."""


class Comparison(NamedTuple):
    """Durations relative to those with the first of several sets of values: 0.01 stands for 1 % more."""

    by_program: np.ndarray  # [program][values]
    errors: np.ndarray  # the same shape

    @property
    def mean(self) -> np.ndarray:
        return self.by_program.mean(axis=0)

    @property
    def error(self) -> np.ndarray:
        return np.sqrt((self.errors**2).sum(axis=0)) / len(self.errors)

    def is_faster(self, number: int) -> bool:
        """Whether that is certain and matters."""
        return self.mean[number] < -max(SMALLEST_GAIN, 2 * self.error[number])

    def slows_down_a_program(self, number: int) -> bool:
        return bool(np.any(self.by_program[:, number] - 2 * self.errors[:, number] > LARGEST_LOSS))


class Analysis(NamedTuple):
    """What is known about a program without compiling it."""

    identifier: str  # of the code
    names_read: frozenset[str]  # constants that the run time can depend on
    size: int  # of the LLVM IR in characters; the compile time is about proportional to it


def analyze(module: Any, settings: Settings, waking_time: float) -> Analysis:
    with observe_constants() as names:
        lowered = lower_program(module.operation.clone(ip=False), settings)
    text = "\n".join(lowered.llvm_texts)
    text = _ESTIMATED_TIME.sub(lambda match: f"{match[1]}{int(match[2]) >= 1000 * waking_time})", text)
    identifier = hashlib.sha1(f"{lowered.is_long} {lowered.layout} {text}".encode()).hexdigest()
    of_code = names | (OPTIONS.keys() - RUNTIME_CONSTANTS)
    of_runtime = RUNTIME_CONSTANTS if _SEVERAL_THREADS.search(text) else MEMORY_CONSTANTS
    return Analysis(identifier, frozenset(of_code | of_runtime), len(text))


_texts: Sequence[str] = ()  # the programs in a process that analyzes them


def _start_process(texts: Sequence[str]) -> None:
    global _texts
    _texts = texts
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # The first process reacts to it.
    jax.devices()  # registers functions that programs call


def _analyze_in_process(number: int, settings: Settings, waking_time: float) -> Analysis | None:
    try:
        with mlir.make_ir_context():
            return analyze(ir.Module.parse(_texts[number]), settings, waking_time)
    except Exception:  # for example because the user has registered a function in the first process only
        return None


class Program:
    """A program that can be compiled with different values of the constants."""

    def __init__(self, name: str, function: Callable, arguments: list, interceptor: Interceptor):
        self.name, self.function, self.arguments = name, function, arguments
        self.interceptor, self.settings = interceptor, interceptor.settings
        self._module: Any = jax.jit(function).lower(*arguments).compiler_ir("stablehlo")
        self.text = str(self._module)
        self.analyses: dict[frozenset, Analysis] = {}
        self._executables: dict[str, Callable] = {}

    def key(self, values: Values) -> frozenset:
        """The part of the values that the analysis depends on."""
        return frozenset(
            item for item in values.items() if item[0] == WAKING_TIME.name or item[0] not in RUNTIME_CONSTANTS
        )

    def analysis(self, values: Values) -> Analysis:
        key = self.key(values)
        if key not in self.analyses:
            self.analyses[key] = analyze(self._module, self.settings.with_constants(values), _waking_time(values))
        return self.analyses[key]

    def version(self, values: Values) -> tuple[str, frozenset]:
        """Equal for all values with which the program takes the same time."""
        identifier, names, _ = self.analysis(values)
        return identifier, frozenset(item for item in values.items() if item[0] in RUNTIME_CONSTANTS & names)

    def compile(self, values: Values, may_run_in_background: bool) -> None:
        """Several threads can compile programs with different values at the same time."""
        identifier = self.analysis(values).identifier
        # Another thread needs very different times to start, which would hide small differences.
        values = values if may_run_in_background else {**values, LONG_TIME.name: math.inf}
        # JAX does not compile the same function twice.
        copy = jax.jit(functools.wraps(self.function)(lambda *arguments: self.function(*arguments)))
        with self.interceptor.use_in_thread(self.settings.with_constants(values)):
            self._executables[identifier] = copy.lower(*self.arguments).compile()

    def is_compiled(self, values: Values) -> bool:
        return self.analysis(values).identifier in self._executables

    def executable(self, values: Values) -> Callable:
        return self._executables[self.analysis(values).identifier]

    def forget_executables(self) -> None:
        self._executables.clear()


def _waking_time(values: Values) -> float:
    return values.get(WAKING_TIME.name, WAKING_TIME.default)


class Tuner:
    """Searches for values with which some programs take less time on average (geometric mean)."""

    def __init__(self, interceptor: Interceptor, constants: Mapping[str, Constant], seconds: float):
        self.interceptor, self.constants = interceptor, constants
        interceptor.settings = interceptor.settings.model_copy(update={"fallback": Fallback.ERROR})
        self.programs: list[Program] = []
        self.start = time.perf_counter()
        self.seconds = seconds
        self.original: Values = interceptor.settings.constants
        self.best: Values = self.original
        self._processes: ProcessPoolExecutor | None = None
        self._varies_background_execution = False

    # -- programs -------------------------------------------------------------------

    def add_program(self, name: str, function: Callable, arguments: list) -> None:
        try:
            program = Program(name, function, arguments, self.interceptor)
            program.analysis(self.original)
        except NotImplementedError as error:
            print(f"skipping {name}, which JAX-LLVM does not support: {error}")
        else:
            self.programs.append(program)

    # -- search ---------------------------------------------------------------------

    def search(self, selected: Mapping[str, Range]) -> None:
        """Improve the selected constants, beginning with those that change most programs, until the time is over."""
        self._varies_background_execution = LONG_TIME.name in selected
        texts = [program.text for program in self.programs]
        with ProcessPoolExecutor(
            core_count(), multiprocessing.get_context("spawn"), _start_process, (texts,)
        ) as self._processes:
            try:
                self._search(selected)
            finally:
                self._processes.shutdown(cancel_futures=True)

    def _search(self, selected: Mapping[str, Range]) -> None:
        relevant = [name for name in selected if self._readers(name)]
        if len(relevant) < len(selected):
            print(f"\nNo program depends on: {', '.join(sorted(selected.keys() - relevant))}")
        print(f"\nPreparing the search for {len(relevant)} constants and {len(self.programs)} programs ...", flush=True)
        latest_values: dict[str, Values] = {}  # constant -> all values when it was examined
        try:
            relevant = self._sorted_by_influence({name: selected[name] for name in relevant})
            # Constants depend on each other, so all are examined again after a change.
            while waiting := [name for name in relevant if latest_values.get(name) != self.best]:
                for name in waiting:
                    if latest_values.get(name) != self.best:
                        self._improve(self.constants[name], selected[name])
                        latest_values[name] = self.best
        except (OutOfTime, KeyboardInterrupt) as reason:
            print("\nInterrupted." if isinstance(reason, KeyboardInterrupt) else "\nThe time is over.")
            missing = [name for name in relevant if name not in latest_values]
            if missing:
                print(f"Not examined: {', '.join(missing)}")

    def _readers(self, name: str) -> list[Program]:
        return [program for program in self.programs if name in program.analysis(self.best).names_read]

    def _sorted_by_influence(self, selected: Mapping[str, Range]) -> list[str]:
        """Most of the influence shows at the ends of a range.  If there is not enough time, readers are counted."""
        end = self.start + SHARE_FOR_PREPARATION * self.seconds
        by_readers = sorted(selected, key=lambda name: -len(self._readers(name)))
        # All values of the runtime's constants have to be measured, which takes long and rarely makes a difference.
        influence = {name: len(self._readers(name)) / 4 if name in RUNTIME_CONSTANTS else 0 for name in selected}
        for names in itertools.batched([name for name in by_readers if name not in RUNTIME_CONSTANTS], NAMES_AT_ONCE):
            if time.perf_counter() > end:
                break
            ends = {
                name: [self._with(self.constants[name], selected[name].values[place]) for place in (0, -1)]
                for name in names
            }
            readers = {name: self._readers(name) for name in names}
            self._analyze([(program, values) for name in names for program in readers[name] for values in ends[name]])
            for name in names:
                influence[name] = sum(
                    any(program.version(values) != program.version(self.best) for values in ends[name])
                    for program in readers[name]
                )
        return sorted(by_readers, key=lambda name: -influence[name])

    def _analyze(self, tasks: Iterable[tuple[Program, Values]]) -> None:
        """Let several processes analyze programs with different values, unless this has happened before."""
        assert self._processes is not None
        missing = {
            (program, program.key(values)): values
            for program, values in tasks
            if program.key(values) not in program.analyses
        }
        numbers = {program: number for number, program in enumerate(self.programs)}
        results = self._processes.map(
            _analyze_in_process,
            [numbers[program] for program, _ in missing],
            [program.settings.with_constants(values) for (program, _), values in missing.items()],
            [_waking_time(values) for values in missing.values()],
        )
        for (program, key), result in zip(missing, results):
            if result is not None:  # Otherwise this process will do it.
                program.analyses[key] = result

    def _improve(self, constant: Constant, candidates: Range) -> None:
        current = self.best.get(constant.name, constant.default)
        results = {current: 0.0}  # value -> time relative to the current one
        groups = self._groups(constant, [current, *candidates.points(constant, POINTS)])
        best = self._best_of(constant, groups, results)
        if candidates.is_interval and len(groups) > 1:
            nearby = [best, *self._points_nearby(constant, groups, best, candidates)]
            known = {self._versions(constant, group[0]) for group in groups}
            others = [g for g in self._groups(constant, nearby)[1:] if self._versions(constant, g[0]) not in known]
            if others:
                best = self._best_of(constant, [[current], [best], *others], results)
        is_better = best != current and self._is_better(constant, best)
        if is_better:
            self.best = self._with(constant, best)
        for program in self.programs:
            program.forget_executables()
        times = ", ".join(f"{constant.format(value)}: {change:+.1%}" for value, change in sorted(results.items()))
        conclusion = f"{constant.format(best)} is better" if is_better else "no change"
        minutes = (time.perf_counter() - self.start) / 60
        print(
            f"[{minutes:4.1f} min] {constant.name}: {conclusion}" + (f" ({times})" if len(results) > 1 else ""),
            flush=True,
        )

    def _with(self, constant: Constant, value: Any) -> Values:
        values = {**self.best, constant.name: value}
        return {name: value for name, value in values.items() if value != self.constants[name].default}

    def _versions(self, constant: Constant, value: Any) -> tuple:
        """Values are equivalent if this is the same."""
        values = self._with(constant, value)
        return tuple(program.version(values) for program in self._readers(constant.name))

    def _groups(self, constant: Constant, values: Sequence) -> list[list]:
        """Equivalent values belong to the same group; the first value of a group is the one next to the current one."""
        self._check_time()
        readers = self._readers(constant.name)
        self._analyze([(program, self._with(constant, value)) for value in values for program in readers])
        first = values[0]
        groups: dict[tuple, list] = {}
        for value in sorted(set(values), key=lambda value: _distance(value, first)):
            if value == first or not self._has_large_code(constant, value):
                groups.setdefault(self._versions(constant, value), []).append(value)
        return list(groups.values())

    def _has_large_code(self, constant: Constant, value: Any) -> bool:
        """Whether a program would become so large that it takes very long to compile."""
        values = self._with(constant, value)
        return any(
            program.analysis(values).size > max(LARGE_CODE, LARGEST_GROWTH * program.analysis(self.best).size)
            for program in self._readers(constant.name)
        )

    def _points_nearby(self, constant: Constant, groups: list[list], best: Any, candidates: Range) -> Iterator:
        """Values between the best ones and their neighbors that are not equivalent."""
        group = next(group for group in groups if best in group)
        others = [value for other in groups if other is not group for value in other]
        for neighbor, end in (
            (max((value for value in others if value < min(group)), default=None), min(group)),
            (min((value for value in others if value > max(group)), default=None), max(group)),
        ):
            if neighbor is not None:
                low, high = sorted((neighbor, end))
                for number in range(1, POINTS_NEARBY + 1):
                    value = constant.between(low, high, number / (POINTS_NEARBY + 1))
                    if low < value < high:
                        yield value

    def _best_of(self, constant: Constant, groups: list[list], results: dict) -> Any:
        """The best of the first values of all groups, or a similar one next to the current value, which comes first.

        Adds their times to the results.
        """
        if len(groups) == 1:
            return groups[0][0]
        candidates = [group[0] for group in groups]
        means = self.compare([self._with(constant, value) for value in candidates], ROUNDS).mean
        results |= {value: float(mean) for value, mean in zip(candidates, means)}
        good = [value for value, mean in zip(candidates, means) if mean <= means.min() + SMALLEST_GAIN / 2]
        return min(good, key=lambda value: _distance(value, candidates[0]))

    def _is_better(self, constant: Constant, value: Any) -> bool:
        """The best one of many measurements is often a coincidence, so it has to prove itself in others."""
        comparison = self.compare([self.best, self._with(constant, value)], ROUNDS_FOR_DECISIONS)
        return comparison.is_faster(1) and not comparison.slows_down_a_program(1)

    # -- measurements -----------------------------------------------------------------

    def compare(self, candidates: Sequence[Values], rounds: int, is_final: bool = False) -> Comparison:
        """Measure all programs with several sets of values."""
        if not is_final:
            self._check_time()
        self._compile(candidates, is_final)
        times = np.zeros((len(self.programs), len(candidates)))
        errors = np.zeros_like(times)
        for number, program in enumerate(self.programs):
            versions = [program.version(values) for values in candidates]
            distinct = list(dict.fromkeys(versions))
            if len(distinct) > 1:
                if not is_final:
                    self._check_time()
                representatives = [candidates[versions.index(version)] for version in distinct]
                medians, deviations = self._measure(program, representatives, rounds)
                places = [distinct.index(version) for version in versions]
                times[number], errors[number] = medians[places], deviations[places]
        return Comparison(np.expm1(times), errors)

    def _compile(self, candidates: Sequence[Values], is_final: bool) -> None:
        """Compile the versions of all programs that have to be measured, several at the same time."""
        tasks = []
        for program in self.programs:
            versions = {program.version(values): values for values in candidates}
            if len(versions) > 1:
                missing = {
                    program.analysis(values).identifier: values
                    for values in versions.values()
                    if not program.is_compiled(values)
                }
                tasks += [(program, values) for values in missing.values()]

        def compile_one(task: tuple[Program, Values]) -> None:
            if not is_final:
                self._check_time()
            task[0].compile(task[1], self._varies_background_execution)

        with ThreadPoolExecutor(core_count()) as threads:
            for _ in threads.map(compile_one, tasks):
                pass

    def _measure(self, program: Program, candidates: list[Values], rounds: int) -> tuple[np.ndarray, np.ndarray]:
        """Logarithms of the times relative to the first candidate, and their standard errors.

        The versions take turns, so that other processes disturb all of them alike.
        """
        executables = [program.executable(values) for values in candidates]
        settings = [self.interceptor.settings.with_constants(values) for values in candidates]
        pause = PAUSE if len({program.version(values)[1] for values in candidates}) > 1 else 0
        for executable in executables:
            jax.block_until_ready(executable(*program.arguments))  # so that all of its memory exists
        logarithms = np.empty((rounds, len(candidates)))
        for turn in range(rounds):
            for place in range(len(candidates)):
                number = (place + turn) % len(candidates)
                configure_runtime(settings[number])
                logarithms[turn, number] = math.log(_typical_time(executables[number], program.arguments, pause))
        configure_runtime(self.interceptor.settings.with_constants(self.best))
        differences = logarithms - logarithms[:, :1]
        medians = np.median(differences, axis=0)
        spread = 1.4826 * np.median(np.abs(differences - medians), axis=0)
        return medians, 1.2533 * spread / math.sqrt(rounds)

    def _check_time(self) -> None:
        if time.perf_counter() - self.start > (1 - SHARE_FOR_FINAL_CHECK) * self.seconds:
            raise OutOfTime

    def final_comparison(self) -> Comparison:
        """New measurements of the original values and of the best ones."""
        return self.compare([self.original, self.best], ROUNDS_FOR_DECISIONS, is_final=True)


def _distance(value: float, other: float) -> float:
    return abs(math.log(value / other)) if value > 0 and other > 0 else abs(value - other)


def _typical_time(function: Callable, arguments: list, pause: float) -> float:
    """Median duration in seconds of the executions during a turn."""
    durations: list[float] = []
    end = time.perf_counter() + TURN
    while not durations or time.perf_counter() < end:
        start = time.perf_counter()
        jax.block_until_ready(function(*arguments))
        durations.append(time.perf_counter() - start)
        end_of_pause = time.perf_counter() + pause
        while time.perf_counter() < end_of_pause:
            pass
    return float(np.median(durations))
