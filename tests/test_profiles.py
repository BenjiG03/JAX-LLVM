"""Constants with other values than usual, which come from a file."""

import re
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compile_only, interceptor, random_constants
from processes import run_python

from jax_llvm.compiler.tiles import TILE_TIME
from jax_llvm.constants import all_constants, observe_constants, use_values
from jax_llvm.profiles import Profile
from jax_llvm.settings import OPTIONS

CONSTANTS = all_constants()


@pytest.mark.structure  # because --divide-all changes some defaults
@pytest.mark.parametrize("name", CONSTANTS)
def test_definitions(name):
    constant = CONSTANTS[name]
    low, high = map(constant.parse, constant.search_range)
    assert low <= constant.parse(constant.default) <= high
    assert constant.parse(constant.format(constant.default)) == pytest.approx(constant.default, rel=1e-11)
    assert constant.description and constant.name == name and re.fullmatch(r"[a-z0-9_]+\.[a-z0-9_]+", name)


@pytest.mark.parametrize("name", CONSTANTS)
def test_values_between_others_are_allowed(name):
    constant = CONSTANTS[name]
    values = [constant.between(*constant.search_range, share) for share in np.linspace(0, 1, 30)]
    assert values == sorted(values) == [constant.parse(value) for value in values]


def test_values_are_distributed_over_all_orders_of_magnitude():
    time = CONSTANTS["parallel.thread_start_time"]
    assert [time.between(0.01, 100, number / 4) for number in range(5)] == [0.01, 0.1, 1, 10, 100]


@pytest.mark.parametrize("seed", range(5))
def test_files_contain_what_was_stored(seed, tmp_path):
    values = random_constants(seed)
    Profile(values).write(tmp_path / "profile.toml", "a comment\nwith two lines")
    changed = {name: value for name, value in values.items() if value != CONSTANTS[name].default}
    assert Profile.read(tmp_path / "profile.toml").values == pytest.approx(changed)


@pytest.mark.parametrize(
    "text, message",
    [
        ("[tiles]\ntile_tme = 3", "there is no constant tiles.tile_tme, did you mean tiles.tile_time?"),
        ("[tiles]\ntile_time = 0", "must be greater than 0"),
        ("[tiles]\ntile_time = 'long'", "must be a number"),
        ("[tiles]\ntile_time = true", "must be a number"),
        ("[tiles]\ntile_time = nan", "must be a number"),
        ("[tiles]\nsmallest_gain = 2", "must be at most 1"),
        ("[tiles]\ntile_size = '64 apples'", "must be a size such as 64KiB"),
        ("[parallel]\nchunks_per_thread = 2.5", "must be an integer"),
        ("[sorting]\nrun_length = 12", "must be a power of two"),
        ("[large_matrices]\nsmallest_block = 20", "must be a multiple of 8"),
        ("tile_time = 3", "does not belong to a table"),
        ("[tiles", "not a valid TOML file"),
    ],
)
def test_invalid_files(text, message, tmp_path):
    (tmp_path / "profile.toml").write_text(text)
    with pytest.raises(ValueError, match=re.escape(message)):
        Profile.read(tmp_path / "profile.toml")


def test_missing_file_stops_the_program():
    code = "import jax; jax.numpy.ones(3) + 1"
    result = run_python(code, is_expected_to_fail=True, JAX_LLVM="1", JAX_LLVM_PROFILE="/missing.toml")
    assert f"{Path('/missing.toml')} cannot be read" in result.stderr


def test_options_take_precedence(tmp_path):
    (tmp_path / "profile.toml").write_text(
        "[tiles]\ntile_size = '128KiB'\ntile_time = 25\n[parallel]\nthread_start_time = 2.5\n"
    )
    code = """
        from jax_llvm.interception import install
        settings = install().settings
        print(settings.tile_size, settings.thread_start_time, settings.active_waiting_time, settings.profile.values)
        print(sorted(settings.constants.items()))
    """
    result = run_python(
        code, JAX_LLVM="1", JAX_LLVM_PROFILE=str(tmp_path / "profile.toml"), JAX_LLVM_THREAD_START_TIME="1"
    ).stdout.splitlines()
    assert result[0].startswith("131072 1.0 5000.0")
    assert result[1] == "[('tiles.tile_size', 131072), ('tiles.tile_time', 25.0)]"


def test_values_apply_to_the_program_that_is_compiled():
    def program(x):
        return jnp.sin(x) * 2 + jnp.cos(x)

    x = np.linspace(0, 1, 100_000)
    settings, code = interceptor.settings, set()
    for value in (0.01, 100.0):
        with interceptor.override(**dict(settings.with_constants({"elementwise.vector_function_time": value}))):
            code.add(compile_only(program, x).llvm_texts)
            assert_matches_jax(program, x)
    assert len(code) == 2


def test_values_are_only_used_within_the_context():
    default = TILE_TIME.value
    with use_values({TILE_TIME.name: 7.0}):
        with observe_constants() as names:
            assert TILE_TIME.value == 7
        with use_values({}):
            assert TILE_TIME.value == default
    assert TILE_TIME.value == default
    assert names == {TILE_TIME.name}


def test_programs_in_the_persistent_cache_belong_to_constants():
    """Unless these only matter while programs are executed."""

    def key(**values):
        constants = {name.replace("__", "."): value for name, value in values.items()}
        with interceptor.override(**dict(interceptor.settings.with_constants(constants))):
            return interceptor.cache_key()

    assert key() != key(tiles__tile_time=1.0) != key(tiles__tile_time=2.0)
    assert key(tiles__tile_size=1 << 12) != key()
    assert key(runtime__waking_time=1.0, runtime__active_waiting_time=1.0) == key()


def test_options_have_the_defaults_of_their_constants():
    for name, option in OPTIONS.items():
        assert type(interceptor.settings).model_fields[option].default == CONSTANTS[name].default
