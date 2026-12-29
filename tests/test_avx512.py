"""Programs for which LLVM 22 generates wrong code for processors with AVX-512, or stops the process.

All processors can generate this code, but not all of them can execute it.
"""

import ctypes
import re

import jax
import jax.numpy as jnp
import llvmlite.binding as llvm
import numpy as np
import pytest
from comparison import assert_matches_jax, interceptor
from jax import lax

from jax_llvm.compiler import compile_program, ir_builder, llvm_errors, llvm_module, machine_code

RANDOM = np.random.default_rng(0)
REGISTER_BYTES = {"graniterapids": 32, "znver4": 64}

pytestmark = pytest.mark.structure


@pytest.fixture(autouse=True)
def without_observed_accesses(pytestconfig):
    if pytestconfig.getoption("--detect-races"):
        pytest.skip("loops with observed accesses are not optimized")


@pytest.fixture(params=REGISTER_BYTES)
def compile_for_avx512(request, monkeypatch):
    """A function that returns the original, optimized and machine code of a program for a certain processor."""
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    target = llvm.Target.from_triple("x86_64-unknown-linux-gnu")
    options = {"cpu": request.param, "reloc": "pic", "codemodel": "small"}

    def compile_for_avx512(program, *args):
        module = jax.jit(program).lower(*args).compiler_ir("stablehlo")
        with monkeypatch.context() as patch:
            patch.setattr(machine_code, "target_machine", lambda: target.create_target_machine(opt=3, **options))
            patch.setattr(llvm_module, "vector_register_bytes", lambda: REGISTER_BYTES[request.param])
            for user in (machine_code, ir_builder):
                patch.setattr(user, "has_avx512", lambda: True)
            compiled = compile_program(module, interceptor.settings)
            optimized = [compiled_module.optimized for compiled_module in compiled.modules]
            assembly = [machine_code.target_machine().emit_assembly(module) for module in optimized]
        return "\n".join(compiled.llvm_texts), "\n".join(map(str, optimized)), "\n".join(assembly)

    return compile_for_avx512


@pytest.mark.parametrize("data_type", [np.int32, np.int16, np.uint8])
def test_single_integers_left_over(data_type, compile_for_avx512, monkeypatch):
    """LLVM stores the ninth one like a longer integer, and overwrites what follows."""
    monkeypatch.setattr(ir_builder.VECTOR_LENGTH, "default", 3)  # LLVM vectorizes loops with nine iterations.
    program = lambda x, y: y.at[:9].set(x.astype(data_type))
    args = np.arange(9), np.full(18, 7, data_type)
    assert_matches_jax(program, *args)
    _, optimized, _ = compile_for_avx512(program, *args)
    assert ".value = extractelement" in optimized
    assert not re.search(r"@llvm\.masked\.store.*<i1 true(, i1 false)+>", optimized)


@pytest.mark.parametrize("data_type", [np.float32, np.float64])
def test_signs(data_type, compile_for_avx512):
    """LLVM copies signs with an instruction that can only read the first 16 registers, but uses others, too."""
    program = lambda x: jnp.sort_complex(jnp.linalg.eigvals(x))
    x = RANDOM.normal(size=(2, 3, 5, 5)).astype(data_type)
    assert_matches_jax(program, x, tolerance=1e-3 if data_type is np.float32 else 1e-8)
    _, _, assembly = compile_for_avx512(program, x)
    assert not re.search(r"movmsk\w+\s+%[xyz]mm(1[6-9]|2\d|3[01])\b", assembly)


INTEGERS = {"i8": 8, "i32": 32, "i64": 64}


@pytest.mark.parametrize("length", [2, 3, 4, 8, 16, 32])
@pytest.mark.parametrize("element_type", INTEGERS)
def test_copies_of_signs(element_type, length):
    """The correction must not change what a program calculates."""
    bits, vector_type = INTEGERS[element_type], f"<{length} x {element_type}>"
    module = f"""
define void @signs(ptr %input, ptr %output) {{
  %1 = load {vector_type}, ptr %input, align 1
  %2 = icmp slt {vector_type} %1, zeroinitializer
  %odd = trunc {vector_type} %1 to <{length} x i1>
  %frozen = freeze <{length} x i1> %odd
  %3 = bitcast <{length} x i1> %2 to i{length}
  %4 = bitcast <{length} x i1> %frozen to i{length}
  %5 = extractelement <{length} x i1> %2, i64 1
  %6 = extractelement <{length} x i1> %frozen, i64 0
  %7 = zext i{length} %3 to i64
  %8 = zext i{length} %4 to i64
  %9 = zext i1 %5 to i64
  %10 = zext i1 %6 to i64
  store i64 %7, ptr %output, align 8
  %second = getelementptr i64, ptr %output, i64 1
  store i64 %8, ptr %second, align 8
  %third = getelementptr i64, ptr %output, i64 2
  store i64 %9, ptr %third, align 8
  %fourth = getelementptr i64, ptr %output, i64 3
  store i64 %10, ptr %fourth, align 8
  ret void
}}
"""
    corrected = llvm_errors.without_errors_for_avx512(module)
    assert ("movmsk" in corrected) == (length * bits <= 256)
    llvm.parse_assembly(corrected).verify()
    if not llvm.get_host_cpu_features().get("avx2"):
        return
    x = RANDOM.integers(-(2 ** (bits - 1)), 2 ** (bits - 1), length, f"i{bits // 8}")
    results = np.zeros(4, np.int64)
    linker = machine_code.linker()
    library = llvm.JITLibraryBuilder().add_ir(corrected).export_symbol("signs").link(linker, f"signs {vector_type}")
    ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(library["signs"])(x.ctypes.data, results.ctypes.data)
    signs, odd = (sum(int(bit) << index for index, bit in enumerate(values)) for values in (x < 0, x & 1))
    np.testing.assert_array_equal(results, [signs, odd, x[1] < 0, x[0] & 1])


def quotients_of_quotients(x, y):
    whole = jnp.floor(jnp.clip(x, -100, 100) * 3.3 + 0.17).astype(y.dtype)
    return lax.rem(lax.div(whole, jnp.where(whole == 0, 3, whole)), jnp.broadcast_to(y, x.shape))


def test_repeated_division(compile_for_avx512):
    """LLVM's estimates of the time for this contradict each other, which stops the process."""
    x, y = RANDOM.normal(size=(13, 5)), np.arange(5) - 2
    assert_matches_jax(quotients_of_quotients, x, y)
    text, _, _ = compile_for_avx512(quotients_of_quotients, x, y)
    assert " = freeze i64 " in text


def test_vectorized_repeated_division(compile_for_avx512):
    """The other calculations in such loops still use SIMD registers."""
    divide = lambda x, y, z: lax.rem(lax.div(x, jnp.broadcast_to(y, x.shape)), jnp.broadcast_to(z, x.shape))
    program = lambda x, y, z: divide(x, y, z) + jnp.sqrt(x * 0.3)
    x, y, z = RANDOM.integers(1, 1000, (300, 15)), RANDOM.integers(1, 9, 15), RANDOM.integers(1, 9, 15)
    assert_matches_jax(program, x, y, z)
    _, optimized, _ = compile_for_avx512(program, x, y, z)
    assert re.search(r"@llvm\.sqrt\.v\d+f64", optimized)


def test_selected_truth_values(compile_for_avx512):
    """LLVM's estimates may also contradict each other for selections between them."""
    constants = lambda x: (jnp.zeros(x.shape, bool), jnp.ones(x.shape, bool))

    def program(x, y):
        false, true = constants(x)
        pairs = (y > 0, false), (false, y > 0), (true, y > 0), (y > 0, true), (false, true), (true, false)
        return [lax.select(x > y, *pair) for pair in pairs]

    x, y = RANDOM.normal(size=(2, 100))
    assert_matches_jax(program, x, y)
    text, _, _ = compile_for_avx512(program, x, y)
    assert "select i1" not in text
