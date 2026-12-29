"""The search for better values of the constants."""

import math
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import interceptor
from processes import run_python

from jax_llvm.compiler import batch_splitting
from jax_llvm.compiler.lowering import lower_program
from jax_llvm.constants import all_constants, observe_constants
from jax_llvm.profiles import Profile, format_tables
from jax_llvm.tune import search
from jax_llvm.tune.programs import load_programs
from jax_llvm.tune.search import Comparison, Tuner
from jax_llvm.tune.selection import Range, select

pytestmark = pytest.mark.structure  # The options of the tests change some of the constants.
CONSTANTS = all_constants()
# Only programs that are too large or too rare for the tuner depend on these.
RARELY_USED = {
    "convolution_methods.scattered_weights_overhead",
    "convolutions.scalar_product_time",
    "fourier.large_block_time",
    "linear_algebra.triangular_solve_time",
    "loop_invariants.reading_time_of_large_arrays",
    "solver_estimates.many_systems",
    "solver_estimates.other_cubic_time",
    "solver_estimates.other_quadratic_time",
    "tiles.waiting_share",
    "triangular_systems.largest_matrix_in_any_order",
}
# Older versions of JAX express some of the programs by other operations.
if jax.__version_info__ < (0, 10, 2):
    RARELY_USED.add("independent_iterations.maximum_depth")
if jax.__version_info__ < (0, 12, 1):
    RARELY_USED.add("foreign_calls.foreign_call_time")


@pytest.fixture
def restored_interceptor():
    settings = interceptor.settings
    interceptor.settings = settings.with_constants({})  # --parallelize-all changes one of them
    yield interceptor
    interceptor.settings = settings
    search.configure_runtime(settings)


# -- selection ---------------------------------------------------------------------------


def test_everything_is_selected_by_default():
    selected, kept = select(CONSTANTS, [], [], None)
    assert selected.keys() | set(kept) == CONSTANTS.keys()
    assert kept == [name for name, constant in CONSTANTS.items() if constant.also_affects]
    assert all(found == Range(CONSTANTS[name].search_range, True) for name, found in selected.items())


def test_includes_and_excludes():
    selected = select(
        CONSTANTS, ["tiles.*", "tiles.tile_time=0.5..5000"], ["tiles.smallest_*", "*.tile_size"], None
    ).ranges
    assert all(name.startswith("tiles.") for name in selected)
    assert "tiles.smallest_gain" not in selected and "tiles.tile_size" not in selected
    assert selected["tiles.tile_time"] == Range((0.5, 5000), True)
    assert selected["tiles.uncached_overhead"].is_interval


def test_constants_that_affect_more_than_the_run_time():
    """The tuner cannot see their disadvantages, so they are only varied if the user really wants it."""
    assert select(CONSTANTS, ["lowering.long_*"], [], None) == ({}, ["lowering.long_time"])
    assert select(CONSTANTS, ["lowering.long_*"], ["lowering.*"], None) == ({}, [])
    usual = Range(CONSTANTS["lowering.long_time"].search_range, True)
    assert select(CONSTANTS, ["*", "lowering.long_time"], [], None).ranges["lowering.long_time"] == usual


def test_last_range_counts_and_excludes_prevail():
    includes = ["tiles.tile_size=16KiB, 64KiB,1MiB", "tiles.tile_*=100"]
    assert select(CONSTANTS, includes, [], None).ranges["tiles.tile_size"] == Range((100,), False)
    assert select(CONSTANTS, includes[::-1], [], None).ranges["tiles.tile_size"] == Range(
        (16 << 10, 64 << 10, 1 << 20), False
    )
    assert not select(CONSTANTS, ["tiles.tile_size"], ["tiles.tile_size"], None).ranges


def test_files_with_ranges(tmp_path):
    file = tmp_path / "ranges.toml"
    file.write_text("[tiles]\ntile_time = '0.5..5000'\ntile_size = ['16KiB', 65536]\nserial_overhead = 0.3\n")
    selected = select(CONSTANTS, [], [], file).ranges
    assert selected == {
        "tiles.serial_overhead": Range((0.3,), False),
        "tiles.tile_size": Range((16 << 10, 64 << 10), False),
        "tiles.tile_time": Range((0.5, 5000), True),
    }
    selected = select(CONSTANTS, ["tiles.tile_time=1,2", "sorting.run_length"], ["tiles.tile_size"], file).ranges
    assert selected.keys() == {"tiles.serial_overhead", "tiles.tile_time", "sorting.run_length"}
    assert selected["tiles.tile_time"] == Range((1, 2), False)


def test_lists_can_be_used_as_files(tmp_path):
    selected = select(
        CONSTANTS, ["*", "tiles.tile_size=16KiB,64KiB", "tiles.tile_time=3..4"], ["fourier.*"], None
    ).ranges
    entries = [(CONSTANTS[name], found.as_toml(CONSTANTS[name])) for name, found in selected.items()]
    (tmp_path / "ranges.toml").write_text(format_tables(entries))
    assert select(CONSTANTS, [], [], tmp_path / "ranges.toml").ranges == selected


@pytest.mark.parametrize(
    "include, message",
    [
        ("tiles.tile_tme", "did you mean tiles.tile_time?"),
        ("tile.*", "there is no constant tile.*"),
        ("tiles.tile_time=5..1", "must not be greater"),
        ("tiles.tile_time=0..1", "must be greater than 0"),
        ("tiles.tile_time=", "must be a number"),
        ("sorting.run_length=8,12", "must be a power of two"),
    ],
)
def test_invalid_selections(include, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        select(CONSTANTS, [include], [], None)


# -- search ------------------------------------------------------------------------------


def test_constants_of_the_runtime_are_known():
    assert {name for name in CONSTANTS if name.startswith("runtime.")} == search.RUNTIME_CONSTANTS


def test_programs_cover_the_constants(monkeypatch):
    monkeypatch.setattr(batch_splitting.MAXIMUM_NESTING, "default", 8)  # --parallelize-all changes it
    read = set()
    for name, function, arguments in load_programs(None):
        module = search.jax.jit(function).lower(*arguments).compiler_ir("stablehlo")
        with observe_constants() as names:
            lower_program(module.operation.clone(ip=False), interceptor.settings.with_constants({}))
        assert names, name
        read |= names
    assert CONSTANTS.keys() - read - search.OPTIONS.keys() - search.RUNTIME_CONSTANTS <= RARELY_USED


def tune_with_known_times(monkeypatch, time_of, selected, seconds=60.0, program=lambda: (jnp.sin, jnp.arange(1e6))):
    """Replaces the measurements by a function of the values of constants that do not require compilation."""
    tuner = Tuner(interceptor, CONSTANTS, seconds)
    function, *arguments = program()  # by default one that several threads execute
    tuner.add_program("program", function, arguments)

    def measure(program, candidates, rounds):
        values = [{name: item.get(name, CONSTANTS[name].default) for name in CONSTANTS} for item in candidates]
        logarithms = np.log([time_of(item) for item in values])
        return logarithms - logarithms[0], np.zeros(len(candidates))

    monkeypatch.setattr(tuner, "_measure", measure)
    monkeypatch.setattr(tuner, "_compile", lambda candidates, is_final: None)
    tuner.search(select(CONSTANTS, selected, [], None).ranges)
    return tuner


@pytest.mark.parametrize("optimum", [2, 70, 3000])
def test_best_value_is_found_anywhere_in_the_range(optimum, monkeypatch, restored_interceptor):
    tuner = tune_with_known_times(
        monkeypatch, lambda values: 1 + abs(math.log(values["runtime.waking_time"] / optimum)), ["runtime.waking_time"]
    )
    assert optimum / 1.4 < tuner.best["runtime.waking_time"] < optimum * 1.4
    comparison = tuner.final_comparison()
    assert comparison.is_faster(1) and comparison.mean[1] < 0


def test_constants_that_depend_on_each_other(monkeypatch, restored_interceptor):
    """The best value of the first one is different after the second one has changed."""

    def time_of(values):
        waking, team = values["runtime.waking_time"], values["runtime.team_waiting_time"]
        return 1 + abs(math.log(waking / team)) + 2 * abs(math.log(team / 1000))

    names = ["runtime.team_waiting_time", "runtime.waking_time"]
    best = tune_with_known_times(monkeypatch, time_of, names).best
    assert 700 < best["runtime.team_waiting_time"] < 1400 and 500 < best["runtime.waking_time"] < 2000


def test_lists_of_values_are_not_extended(monkeypatch, restored_interceptor):
    tuner = tune_with_known_times(
        monkeypatch, lambda values: values["runtime.waking_time"], ["runtime.waking_time=20,300,40"]
    )
    assert tuner.best == {"runtime.waking_time": 20}


def test_values_with_too_much_code_are_skipped(monkeypatch, restored_interceptor):
    """Unrolling loops with 64 iterations is possible, but takes very long to compile for some programs."""
    monkeypatch.setattr(search, "LARGE_CODE", 0)
    monkeypatch.setattr(search, "LARGEST_GROWTH", 1.5)
    table = jnp.ones((60, 60))
    limits = "ir_builder.unroll_limit"
    tuner = tune_with_known_times(
        monkeypatch, lambda values: 1 / values[limits], [limits + "=8,9,64"], program=lambda: (jnp.cumsum, table)
    )
    assert tuner.best.get(limits, 8) < 64


def test_programs_are_not_measured_in_the_background(restored_interceptor):
    """The time until another thread starts would hide the differences."""
    for may_run_in_background in (False, True):
        program = search.Program("sine", jnp.sin, [jnp.arange(1e6)], interceptor)
        program.compile({}, may_run_in_background)
        assert ("conditional(" in program.executable({}).as_text()) == may_run_in_background  # see shell.py


def test_nothing_changes_without_a_gain(monkeypatch, restored_interceptor):
    tuner = tune_with_known_times(monkeypatch, lambda values: 1, ["runtime.*"])
    assert tuner.best == tuner.original


def test_end_of_the_time(monkeypatch, restored_interceptor, capsys):
    tune_with_known_times(monkeypatch, lambda values: 1, ["runtime.waking_time"], seconds=0)
    assert "Not examined: runtime.waking_time" in capsys.readouterr().out


def test_uncertain_gains_do_not_count():
    changes, errors = np.array([[0, -0.2], [0, 0]]), np.array([[0, 0.01], [0, 0]])
    assert Comparison(changes, errors).is_faster(1)
    assert not Comparison(changes, 20 * errors).is_faster(1)
    assert not Comparison(changes / 50, errors / 50).is_faster(1)  # too small


def test_values_that_slow_down_a_program():
    changes, errors = np.array([[0, -0.5], [0, 0.2]]), np.array([[0, 0.01], [0, 0.01]])
    assert Comparison(changes, errors).is_faster(1) and Comparison(changes, errors).slows_down_a_program(1)
    assert not Comparison(changes, 10 * errors).slows_down_a_program(1)  # not certain


def test_similar_values_are_as_close_to_the_default_as_possible(monkeypatch, restored_interceptor):
    def time_of(values):
        return 1 - 0.0001 * math.log(values["runtime.waking_time"]) if values["runtime.waking_time"] > 60 else 1.1

    best = tune_with_known_times(monkeypatch, time_of, ["runtime.waking_time=10,70,500,5000"]).best
    assert best == {"runtime.waking_time": 70}


# -- command line ------------------------------------------------------------------------

RUN = "import sys; sys.argv[0] = 'tune'; import runpy; runpy.run_module('jax_llvm.tune', run_name='__main__')"
PROGRAMS = """
import jax.numpy as jnp
def programs():
    x = jnp.linspace(0, 1, 300_000)
    def missing():
        import a_package_that_does_not_exist
    return {"tiles": (lambda x: jnp.sin(x) * jnp.cos(x) + x, x), "missing": missing}
"""


@pytest.fixture
def programs(tmp_path):
    (tmp_path / "programs.py").write_text(PROGRAMS)
    return str(tmp_path / "programs.py")


def test_command_stores_better_values(programs, tmp_path):
    """The search begins with a profile that prevents parallel execution."""
    (tmp_path / "slow.toml").write_text("[parallel]\nthread_start_time = 1e6\n")
    output = tmp_path / "profile.toml"
    arguments = [programs, "--include", "parallel.thread_start_time=1,1e6", "--minutes", "0.5", "--output", str(output)]
    result = run_python(
        RUN, arguments=arguments, JAX_LLVM_PROFILE=str(tmp_path / "slow.toml"), JAX_LLVM_NUM_THREADS="4"
    )
    assert "skipping missing" in result.stderr
    if output.exists():  # Another process may occupy all cores.
        assert Profile.read(output).values == {}  # 1 is the default
        assert "run time on average" in output.read_text()
    else:
        assert "no new profile" in result.stdout


def test_command_lists_constants():
    result = run_python(RUN, arguments=["--include", "tiles.tile_size=16KiB..1MiB", "--list"]).stdout
    assert result.startswith('[tiles]\ntile_size = "16KiB..1MiB"  # ') and "default 64KiB" in result


def test_command_explains_invalid_options():
    arguments = ["--output", "p.toml", "--include", "tiles.tile_time"]
    result = run_python(RUN, is_expected_to_fail=True, arguments=arguments, JAX_LLVM_PROFILE="/missing.toml")
    assert f"{Path('/missing.toml')} cannot be read" in result.stderr


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--include", "tiles.*"], "--output is missing"),
        (["--output", "/missing/profile.toml"], "does not exist"),
        (["--output", "p.toml", "--include", "tiles.tile_time=x"], "must be a number"),
        (["--output", "p.toml", "--include", "tiles.tile_time", "--exclude", "tiles.*"], "no constant is selected"),
        (["--output", "p.toml", "--include", "tiles.tile_size"], "JAX_LLVM_TILE_SIZE is set"),
        (["missing.py", "--output", "p.toml", "--include", "tiles.tile_time"], "missing.py is not a Python file"),
    ],
)
def test_invalid_commands(arguments, message):
    result = run_python(RUN, is_expected_to_fail=True, arguments=arguments, JAX_LLVM_TILE_SIZE="32KiB")
    assert message in result.stdout + result.stderr
