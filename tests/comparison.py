"""Compares programs compiled by JAX-LLVM with the results of XLA."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export
from jax.sharding import AbstractMesh, AxisType
from jax.sharding import PartitionSpec as P
from jaxlib.mlir.dialects import stablehlo

from jax_llvm.compiler import CompiledProgram, batch_splitting, compile_program, tiles
from jax_llvm.compiler.execution_estimates import Loops
from jax_llvm.constants import all_constants
from jax_llvm.interception import Interceptor

interceptor: Interceptor | None = None  # the one that JAX uses; conftest.py sets it
COPIES = 5  # executions of a program within ``lax.map`` or ``shard_map``
surroundings = None  # see SURROUNDINGS
hand_on_arguments = False  # whether while loops have the arguments of the program among their variables


def jit(function, **options):
    """Like ``jax.jit``, but every program is compiled anew, because tests modify the compiler."""
    return jax.jit(functools.wraps(function)(lambda *args, **kwargs: function(*args, **kwargs)), **options)


def xla():
    """Within this context, programs are compiled by XLA."""
    return interceptor.override(enabled=False)


def jit_with_xla(function, **options):
    compiled = jit(function, **options)

    def call(*args, **kwargs):
        with xla():
            return compiled(*args, **kwargs)

    return call


def with_program(text, function, *args):
    """A function like the given one that executes another StableHLO program, which JAX may have no function for."""
    exported = export.export(jax.jit(function))(*args)
    module = stablehlo.serialize_portable_artifact_str(text, stablehlo.get_current_version())
    arguments = tuple(range(len(args)))
    return dataclasses.replace(exported, mlir_module_serialized=module, module_kept_var_idx=arguments).call


def compile_only(function, *args) -> CompiledProgram:
    """How JAX-LLVM translates a program."""
    return compile_program(jit(function).lower(*args).compiler_ir("stablehlo"), interceptor.settings)


def optimized_code(function, *args) -> str:
    """The LLVM IR of a program after all optimizations."""
    return "\n".join(str(module.optimized) for module in compile_only(function, *args).modules)


def change_every_layout(set_attribute=setattr):
    """A single thread stores batches as the last dimension of arrays even if this is not worthwhile."""
    set_attribute(batch_splitting, "is_too_short_for_tiles", lambda time: False)
    set_attribute(batch_splitting, "may_need_tiles", lambda *arguments: True)
    set_attribute(Loops, "is_single", False)
    set_attribute(tiles, "gain_of_layout", lambda analysis, divided: 0.0 if analysis.has_batch_last else 1e9)


def random_constants(seed):
    """Values from anywhere in the ranges of about half of the constants, which must not change any result."""
    rng = np.random.default_rng(seed)
    return {
        name: constant.between(*constant.search_range, rng.uniform())
        for name, constant in all_constants().items()
        if rng.uniform() < 0.5
    }


def is_key(array):
    return isinstance(array, jax.Array) and jax.dtypes.issubdtype(array.dtype, jax.dtypes.prng_key)


def without_keys(tree):
    return jax.tree.map(lambda leaf: jax.random.key_data(leaf) if is_key(leaf) else jnp.asarray(leaf), tree)


# Each of the following functions returns another program that executes ``fun(*args)``, and its arguments.


def within_while(fun, args):
    """Several threads share the work if the operations of the program can be adapted to parts of the arrays."""

    def program(count, args):
        def step(state):
            count, args, _ = state
            results = jax.tree.map(lambda leaf: leaf.astype(leaf.dtype), without_keys(fun(*args)))
            if hand_on_arguments:
                args = jax.tree.map(
                    lambda leaf: leaf if is_key(leaf) else jnp.where(count > 9, jnp.zeros_like(leaf), leaf), args
                )
            return count - 1, args, results

        shapes = jax.eval_shape(lambda args: without_keys(fun(*args)), args)
        empty = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), shapes)
        return jax.lax.while_loop(lambda state: state[0] > 0, step, (count, args, empty))[2]

    return program, (2, args)


def within_map(fun, args):
    """Every thread executes some of the iterations."""
    return lambda args: jax.lax.map(lambda args: without_keys(fun(*args)), args), (copies(args),)


def within_shard_map(fun, args):
    """Every thread takes the part of a device."""
    mesh = AbstractMesh((COPIES,), ("copy",), (AxisType.Auto,))

    def program(args):
        results = without_keys(fun(*jax.tree.map(lambda leaf: leaf[0], args)))
        return jax.tree.map(lambda leaf: leaf[None], results)

    distributed = jax.shard_map(program, mesh=mesh, in_specs=P("copy"), out_specs=P("copy"), check_vma=False)
    return distributed, (copies(args),)


def within_vmap(fun, args):
    """Groups of operations are executed for parts of a batch."""
    return jax.vmap(lambda args: without_keys(fun(*args))), (different_copies(args),)


def copies(tree):
    return jax.tree.map(lambda leaf: jnp.stack([jnp.asarray(leaf)] * COPIES), tree)


def different_copies(tree):
    """Copies with different numbers unless they are integers."""

    def scale(leaf):
        is_number = not is_key(leaf) and jnp.issubdtype(leaf.dtype, jnp.inexact)
        factors = 1 + jnp.arange(COPIES).reshape(-1, *[1] * (leaf.ndim - 1)) / 64
        return (leaf * factors).astype(leaf.dtype) if is_number else leaf

    return jax.tree.map(scale, copies(tree))


SURROUNDINGS = {"while": within_while, "map": within_map, "shard_map": within_shard_map, "vmap": within_vmap}


def assert_trees_match(actual, expected, tolerance=1e-10):
    actual_leaves, actual_tree = jax.tree.flatten(actual)
    expected_leaves, expected_tree = jax.tree.flatten(expected)
    assert actual_tree == expected_tree
    for actual_leaf, expected_leaf in zip(actual_leaves, expected_leaves):
        if is_key(expected_leaf):
            actual_leaf, expected_leaf = jax.random.key_data(actual_leaf), jax.random.key_data(expected_leaf)
        actual_leaf, expected_leaf = np.asarray(actual_leaf), np.asarray(expected_leaf)
        assert actual_leaf.dtype == expected_leaf.dtype
        assert actual_leaf.shape == expected_leaf.shape
        if expected_leaf.dtype.kind in "biu":
            np.testing.assert_array_equal(actual_leaf, expected_leaf)
        else:
            if expected_leaf.dtype.itemsize // (2 if expected_leaf.dtype.kind == "c" else 1) < 8:
                tolerance = max(tolerance, 2e-5 if expected_leaf.dtype != np.float16 else 5e-3)
            if expected_leaf.dtype.kind not in "fc":  # bfloat16
                actual_leaf, expected_leaf = actual_leaf.astype(np.float32), expected_leaf.astype(np.float32)
                tolerance = max(tolerance, 2e-2)
            np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=tolerance, atol=tolerance)


def compare_repeatedly(function, *args, tolerance=1e-10):
    """Compare with XLA several times, because mistakes may depend on the timing; returns how loops are executed."""
    compiled, expected = jit(function), jit_with_xla(function)(*args)
    for _ in range(5):
        assert_trees_match(compiled(*args), expected, tolerance)
    return [loop.split(": ")[-1] for loop in compile_only(function, *args).loops]


def assert_matches_jax(function, *args, tolerance=1e-10):
    compiled = jit(function)
    actual = compiled(*args)
    expected = jit_with_xla(function)(*args)
    assert_trees_match(actual, expected, tolerance)
    if surroundings is not None:
        compare_within_surroundings(function, args, expected, tolerance)
    return compiled


def compare_within_surroundings(fun, args, expected, tolerance):
    program, arguments = SURROUNDINGS[surroundings](fun, args)
    try:
        jax.eval_shape(program, *arguments)
    except Exception as error:
        pytest.skip(f"JAX does not support this program within {surroundings}: {type(error).__name__}")
    if surroundings == "vmap":
        expected = jit_with_xla(program)(*arguments)
    elif surroundings != "while":
        expected = copies(without_keys(expected))
    assert_trees_match(jit(program)(*arguments), without_keys(expected), tolerance)
