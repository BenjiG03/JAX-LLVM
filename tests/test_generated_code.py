"""Properties of the code for loops that LLVM needs in order to optimize it well."""

import re

import jax
import jax.numpy as jnp
import llvmlite.binding as llvm
import numpy as np
import pytest
from comparison import assert_matches_jax, compile_only, interceptor, jit, optimized_code
from jax import lax

from jax_llvm.compiler import compile_program, ir_builder, llvm_module, machine_code

RANDOM = np.random.default_rng(0)
INTERLEAVING = "llvm.loop.interleave.count"
DIVISION = re.compile(r" = [us](?:div|rem) [^,]+, (\S+)")

pytestmark = pytest.mark.structure


@pytest.fixture(autouse=True)
def without_observed_accesses(pytestconfig):
    if pytestconfig.getoption("--detect-races"):
        pytest.skip("loops with observed accesses are not optimized")


def loops_with_option(code, option):
    """The number of loops whose metadata contain an option."""
    definitions = dict(re.findall(r"^(!\d+) = (.*)$", code, re.MULTILINE))

    def contains(name):
        text = definitions[name]
        return option in text or any(contains(other) for other in re.findall(r"!\d+", text) if other != name)

    return sum(contains(name) for name in re.findall(r"!llvm\.loop (!\d+)", code))


def chain(x):
    """Every number is needed for the next one, so a SIMD unit would have to wait for most results."""
    for _ in range(8):
        x = x * x + 0.1
    return x


@pytest.mark.parametrize(
    "program, size, is_interleaved",
    [
        (chain, 10_000, True),
        (chain, 40, False),  # too few iterations
        (lambda x: jax.jvp(lambda x: sum(chain(x + shift) for shift in range(8)), (x,), (x,))[1], 10_000, False),
    ],
)
def test_long_loops_with_short_bodies_are_interleaved(program, size, is_interleaved):
    x = RANDOM.uniform(size=size)
    assert_matches_jax(program, x)
    with interceptor.override(num_threads=1):
        (text,) = compile_only(program, x).llvm_texts
    assert bool(loops_with_option(text, INTERLEAVING)) == is_interleaved


def rows_of_maxima(x):
    return jnp.max(x, axis=1, where=x < 1, initial=-jnp.inf)


def rows_of_minima(x):
    return jnp.nanmin(x, axis=1)


@pytest.mark.parametrize("program", [rows_of_maxima, rows_of_minima])
@pytest.mark.parametrize("data_type", [np.float32, np.float64])
def test_extrema_of_selected_numbers_are_vectorized(program, data_type):
    """LLVM would prefer to exchange the selection and the maximum, and not recognize the reduction any more."""
    x = RANDOM.normal(size=(50, 1000)).astype(data_type)
    x[3, 5:900] = np.nan
    x[4] = np.nan
    assert_matches_jax(program, x)
    assert re.search(r"llvm\.vector\.reduce\.f(maxi|mini)mum", optimized_code(program, x))


def test_loops_over_the_units_of_a_tile_are_kept():
    """LLVM would not always combine the equal instructions for several units again if there were no loop."""

    def program(x):
        return lax.fori_loop(0, 100, lambda _, y: jnp.where(y > 0.5, jnp.sin(y), 0.3 * y + x), x)

    x = RANDOM.normal(size=(8, 3))
    assert_matches_jax(jax.vmap(program), x)
    with interceptor.override(num_threads=1):
        (text,) = compile_only(jax.vmap(program), x).llvm_texts
    assert text.count("@single_sin(double") <= 4  # the definition and a call for each of the three numbers


@pytest.mark.parametrize("threads", [1, 4])
def test_other_threads_know_constants(threads):
    """Divisions by constants become multiplications.  ``randint`` calculates its divisor from several constants."""

    def program(key):
        return jnp.sum(jax.random.randint(key, (200_000,), 0, 2000))

    key = jax.random.key(0)
    assert_matches_jax(program, key)
    with interceptor.override(num_threads=threads):
        divisors = DIVISION.findall(optimized_code(program, key))
    assert not [divisor for divisor in divisors if divisor.startswith("%")]


@pytest.mark.parametrize("register_bytes", [16, 32])
def test_loops_on_arm_use_registers_of_a_fixed_size(register_bytes, monkeypatch):
    """LLVM would prefer SVE, whose registers have an unknown size, even if they are not larger than others."""

    def program(x, count):
        total = lax.fori_loop(0, count, lambda i, total: total + 1 / (i + 1.0) ** 2, 0.0)
        return total + jnp.sum(x * x, axis=1), jax.random.randint(jax.random.key(0), (20_000,), 0, 2000)

    module = jit(program).lower(np.ones((200, 12)), 1000).compiler_ir("stablehlo")
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    target = llvm.Target.from_triple("aarch64-unknown-linux-gnu")
    options = {"cpu": "neoverse-n2", "features": "+sve,+sve2", "reloc": "pic", "codemodel": "small"}
    monkeypatch.setattr(machine_code, "target_machine", lambda: target.create_target_machine(opt=3, **options))
    monkeypatch.setattr(llvm_module, "vector_register_bytes", lambda: 16)
    monkeypatch.setattr(llvm_module, "scalable_register_bytes", lambda: register_bytes)
    compiled = compile_program(module, interceptor.settings)  # It cannot be executed.
    code = "\n".join(str(module.optimized) for module in compiled.modules)
    assert ("<vscale x " in code) == (register_bytes != 16)


@pytest.mark.parametrize("data_type", [np.int32, np.int16, np.uint8])
def test_single_integers_left_over(data_type, monkeypatch):
    """For AVX-512, LLVM 22 stores the ninth one like a longer integer, and overwrites what follows."""
    monkeypatch.setattr(ir_builder.VECTOR_LENGTH, "default", 3)  # LLVM vectorizes loops with nine iterations
    program = lambda x, y: y.at[:9].set(x.astype(data_type))
    x, y = np.arange(9), np.full(18, 7, data_type)
    assert_matches_jax(program, x, y)

    module = jit(program).lower(x, y).compiler_ir("stablehlo")
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    target = llvm.Target.from_triple("x86_64-unknown-linux-gnu")
    options = {"cpu": "znver4", "reloc": "pic", "codemodel": "small"}
    monkeypatch.setattr(machine_code, "target_machine", lambda: target.create_target_machine(opt=3, **options))
    monkeypatch.setattr(machine_code, "processor_features", lambda: ("avx512f",))
    monkeypatch.setattr(llvm_module, "vector_register_bytes", lambda: 64)
    compiled = compile_program(module, interceptor.settings)  # This processor may not be able to execute it.
    code = "\n".join(str(module.optimized) for module in compiled.modules)
    assert ".value = extractelement" in code
    assert not re.search(r"@llvm\.masked\.store.*<i1 true(, i1 false)+>", code)


def test_vectors_on_the_stack():
    """LLVM 22 makes the code for this program invalid unless the lifetime of arrays on the stack is marked."""
    dimension_numbers = lax.ConvDimensionNumbers((1, 0), (1, 0), (0, 1))
    options = {"window_strides": (), "padding": (), "batch_group_count": 3, "dimension_numbers": dimension_numbers}
    convolve = lambda x, kernel: lax.conv_general_dilated(x, kernel, **options)
    gradients = lambda x, kernel, y: jax.vjp(convolve, x, kernel)[1](y)
    assert_matches_jax(gradients, *(np.ones(shape, np.complex64) for shape in ((3, 3), (3, 6), (1, 6))))
