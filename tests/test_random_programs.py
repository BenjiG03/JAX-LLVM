"""Random programs, compared with XLA.

They combine operations in ways that no other test does.  The options
``--first-program`` and ``--random-programs`` select other programs than usual.
"""

import random

import jax
import numpy as np
import pytest
from comparison import change_every_layout, interceptor, jit, jit_with_xla, random_constants, xla
from random_programs import random_program

from jax_llvm.compiler import batch_splitting, function_splitting, llvm_module
from jax_llvm.profiles import Profile

SETTINGS = [
    {"num_threads": 1},
    {"num_threads": 1, "tile_size": 1024},
    {"num_threads": 4},
    {"num_threads": 4, "thread_start_time": 0},
    {"num_threads": 3, "thread_start_time": 0, "tile_size": 512},
    {"num_threads": 2, "thread_start_time": 0.05, "tile_size": 4096},
]


def divide_functions(set_attribute):
    set_attribute(function_splitting.LARGEST_PART, "default", 5)
    set_attribute(function_splitting.SMALLEST_PART, "default", 1)
    set_attribute(function_splitting.SMALLEST_WORK, "default", 0)
    set_attribute(llvm_module.SMALLEST_MODULE, "default", 1)


COMPILERS = [
    *[lambda set_attribute: None] * 5,
    lambda set_attribute: set_attribute(batch_splitting.MAXIMUM_NESTING, "default", 0),
    divide_functions,
    change_every_layout,
]


def pytest_generate_tests(metafunc):
    if "number" in metafunc.fixturenames:
        first, count = (metafunc.config.getoption(name) for name in ("--first-program", "--random-programs"))
        metafunc.parametrize("number", range(first, first + count))


def differences(actual, expected):
    """How much some results differ, or whether they do if they are integers."""
    if expected.dtype.kind in "biu":
        return (actual != expected).astype(float)
    both_nan, equal = np.isnan(actual) & np.isnan(expected), actual == expected  # infinities can be equal
    return np.where(both_nan | equal, 0, np.nan_to_num(np.abs(actual - expected), nan=np.inf))


def sensitivity(program, arguments, results, random_numbers):
    """How much the results of XLA change because of rounding errors: some in the arguments, or other ones within."""
    # Integers as arguments have no rounding errors, but XLA makes other ones if it does not simplify the program.
    with xla():
        compiled = jit(program).lower(*arguments).compile({"xla_disable_hlo_passes": "algsimp"})
        changes = [differences(np.asarray(other), result) for other, result in zip(compiled(*arguments), results)]
    for _ in range(4):
        changed = [
            (x * (1 + 4 * np.finfo(x.dtype).eps * random_numbers.uniform(-1, 1, x.shape))).astype(x.dtype)
            if x.dtype.kind == "f"
            else x
            for x in map(np.asarray, arguments)
        ]
        others = map(np.asarray, jit_with_xla(program)(*changed))
        changes = [np.maximum(change, differences(*pair)) for change, pair in zip(changes, zip(others, results))]
    return changes


@pytest.mark.filterwarnings("ignore:Some donated buffers were not usable")
def test_random_programs(number, monkeypatch):
    choice = random.Random(number)
    float_type = choice.choice([np.float64, np.float64, np.float32])
    options = dict(choice.choice(SETTINGS))
    change_compiler = choice.choice(COMPILERS)
    if change_compiler is change_every_layout:
        options["num_threads"] = 1
    donated = (0,) if choice.random() < 0.2 else ()
    program, arguments = random_program(choice.randrange, float_type)
    if choice.random() < 0.4:
        options["profile"] = Profile(random_constants(number))
    try:
        expected = [np.asarray(result) for result in jit_with_xla(program)(*arguments)]
    except Exception as error:
        pytest.skip(f"not a valid program: {type(error).__name__}")
    with interceptor.override(**options), monkeypatch.context() as patch:
        change_compiler(patch.setattr)
        compiled = jit(program, donate_argnums=donated)
        for _ in range(2):  # The second execution must not depend on what the first one has left in memory.
            actual = [np.asarray(result) for result in compiled(*[x.copy() for x in arguments])]
    tolerance, wrong = 1e-6 if float_type == np.float64 else 2e-2, []
    for result, other in zip(actual, expected):
        assert (result.dtype, result.shape) == (other.dtype, other.shape)
        size = np.max(np.abs(other[np.isfinite(other)]), initial=0) if other.dtype.kind in "fc" else 0
        wrong.append(differences(result, other) > tolerance * (1 + size))
    if any(places.any() for places in wrong):
        changes = sensitivity(program, arguments, expected, np.random.default_rng(0))
        for result, other, places, change in zip(actual, expected, wrong, changes):
            is_rounding = differences(result, other) <= 300 * change
            assert np.all(is_rounding | ~places), jax.make_jaxpr(program)(*arguments)
