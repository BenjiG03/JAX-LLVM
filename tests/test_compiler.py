"""How the compiler works, no matter what the programs compute."""

import gc
import threading

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import interceptor
from jax import lax
from processes import run_python
from random_programs import random_program

from jax_llvm.compiler import dimensions
from jax_llvm.compiler import mlir_reader as reader
from jax_llvm.compiler.garbage_collection import paused_garbage_collection
from jax_llvm.compiler.lowering import lower_program


def lower(function, *arguments):
    module = jax.jit(function).lower(*arguments).compiler_ir("stablehlo")
    return lower_program(module.operation.clone(ip=False), interceptor.settings)


def branches(x):
    """Every branch keeps several arrays in memory, which later ones can use again."""

    def branch(factor):
        return lambda x: [jnp.cumsum(jnp.sin(k * factor * x)) for k in range(1, 6)]

    for _ in range(3):
        x = sum(lax.switch(jnp.argmax(x[:3]), [branch(1.5), branch(2.5)], x))
    return x


def overlapping_tiles(x):
    """The last tile needs extra memory for several arrays."""
    return lax.fori_loop(0, 50, lambda _, s: (jnp.sin(s[1]), jnp.cos(s[2]), jnp.tanh(s[0])), (x, x + 1, x + 2))


@pytest.mark.parametrize("thread_count", [1, 4])
@pytest.mark.parametrize("program, shape", [(branches, (1000,)), (overlapping_tiles, (1003, 7))])
def test_same_code_every_time(program, shape, thread_count):
    """The code must not depend on the addresses of Python's objects, which are different every time."""
    x, others = np.ones(shape), []
    with interceptor.override(num_threads=thread_count):
        texts = set()
        for number in range(12):
            others.append([object() for _ in range(997 * number)])
            texts.add(lower(program, x).llvm_texts)
    assert len(texts) == 1


def test_shared_facts(monkeypatch):
    """Operations share what is known about them only if it is really the same."""
    find_facts, shared_count = dimensions.FunctionAnalyses.facts, 0

    def checked_facts(self, entry):
        nonlocal shared_count
        is_new, known_count = entry not in self._facts, len(self._shared_facts)
        found = find_facts(self, entry)
        if is_new:
            assert found == dimensions.OperationFacts.of(entry, self.costs, self._strides_of), str(entry.operation)
            shared_count += self._signature(entry) is not None and len(self._shared_facts) == known_count
        return found

    monkeypatch.setattr(dimensions.FunctionAnalyses, "facts", checked_facts)
    with interceptor.override(num_threads=4, thread_start_time=0):
        for seed in range(40):
            random = np.random.default_rng(seed)
            try:
                program, arguments = random_program(lambda count: int(random.integers(count)), np.float64)
                jax.eval_shape(program, *arguments)
            except Exception:
                continue  # not a valid program
            lower(program, *arguments)
    assert shared_count > 100


def test_garbage_collection_is_only_paused():
    with paused_garbage_collection():
        assert not gc.isenabled()
        with paused_garbage_collection():
            pass
        assert not gc.isenabled()
    assert gc.isenabled()
    with pytest.raises(NotImplementedError), paused_garbage_collection():
        raise NotImplementedError
    assert gc.isenabled()


def test_garbage_collection_stays_disabled():
    """If the user has disabled it, this must not change."""
    gc.disable()
    try:
        with paused_garbage_collection():
            pass
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_garbage_collection_with_several_threads():
    """It begins again as soon as the last one of several threads has finished, in whatever order they do so."""
    first_has_begun, second_has_begun = threading.Event(), threading.Event()

    def first():
        with paused_garbage_collection():
            first_has_begun.set()
            second_has_begun.wait()

    thread = threading.Thread(target=first)
    thread.start()
    first_has_begun.wait()
    with paused_garbage_collection():
        second_has_begun.set()
        thread.join()
        assert not gc.isenabled()
    assert gc.isenabled()


def test_types_are_forgotten():
    """They would keep the memory of all programs that have ever been compiled."""
    lower(jnp.sin, np.ones(5))
    assert reader._known_types.arrays is None
    with pytest.raises(NotImplementedError):
        lower(lambda x: jax.ffi.ffi_call("unknown_function", jax.ShapeDtypeStruct((5,), x.dtype))(x), np.ones(5))
    assert reader._known_types.arrays is None
    assert gc.isenabled()


def test_memory_of_the_compiler():
    """What LLVM needs in order to compile a program is released afterwards."""
    result = run_python(
        """
        import jax, jax.numpy as jnp, numpy as np, psutil

        def compile_programs(count):
            for _ in range(count):
                jax.jit(lambda x: jnp.sort(jnp.sin(x) @ x.T, axis=0).cumsum(1)).lower(np.ones((7, 8))).compile()
            return psutil.Process().memory_info().rss

        before = compile_programs(20)
        print(compile_programs(40) - before)
        """,
        JAX_LLVM="1",
        JAX_LLVM_FALLBACK="error",
    )
    assert int(result.stdout) < 40 * 150_000  # bytes
