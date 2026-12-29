"""Single operations on which several threads work, with sizes at which their strategies differ."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_trees_match, compare_repeatedly, interceptor, jit, jit_with_xla, with_program
from jax import lax

from jax_llvm.compiler import batch_splitting
from jax_llvm.compiler.operations.convolution_methods import MethodSearch

RANDOM = np.random.default_rng(0)


@pytest.fixture(autouse=True)
def without_groups(monkeypatch, parallelize_all):
    monkeypatch.setattr(batch_splitting.MAXIMUM_NESTING, "default", 0)


# -- convolutions -----------------------------------------------------------------------------

CHANNELS_FIRST, CHANNELS_LAST = ("NCHW", "OIHW", "NCHW"), ("NHWC", "HWIO", "NHWC")
CONVOLUTIONS = {
    # shapes of the input and of the kernel, options
    "many channels": ((2, 5, 12, 20), (9, 5, 3, 3), {}),
    "channels last": ((2, 12, 20, 5), (3, 3, 5, 9), {"dimension_numbers": CHANNELS_LAST}),
    "without padding": ((2, 5, 12, 20), (9, 5, 3, 3), {"padding": "VALID"}),
    "large padding": ((1, 2, 9, 9), (3, 2, 4, 3), {"padding": [(5, 0), (6, 7)]}),
    "negative padding": ((1, 2, 14, 19), (3, 2, 4, 3), {"padding": [(-2, 1), (-3, -1)]}),
    "strides": ((2, 5, 12, 40), (9, 5, 3, 3), {"window_strides": (2, 3)}),
    "strides with channels last": (
        (2, 12, 20, 5), (3, 3, 5, 9), {"window_strides": (2, 3), "dimension_numbers": CHANNELS_LAST},
    ),
    "dilated kernel": ((2, 5, 12, 40), (9, 5, 3, 4), {"rhs_dilation": (2, 3)}),
    "dilated input": ((2, 5, 12, 20), (9, 5, 3, 3), {"lhs_dilation": (2, 1)}),
    "dilated rows": ((2, 5, 12, 20), (9, 5, 3, 3), {"lhs_dilation": (1, 2)}),
    "very dilated input": ((1, 2, 5, 6), (3, 2, 7, 9), {"lhs_dilation": (5, 4)}),
    "both dilated": ((2, 5, 12, 20), (9, 5, 3, 3), {"lhs_dilation": (2, 1), "rhs_dilation": (2, 1)}),
    "wide kernel": ((2, 3, 9, 11), (3, 3, 5, 7), {}),
    "groups": ((2, 6, 12, 20), (4, 3, 3, 3), {"feature_group_count": 2}),
    "groups with channels last": (
        (2, 12, 20, 6), (3, 3, 3, 10), {"feature_group_count": 2, "dimension_numbers": CHANNELS_LAST},
    ),
    "separate channels": ((2, 12, 20, 9), (3, 3, 1, 9), {"feature_group_count": 9, "dimension_numbers": CHANNELS_LAST}),
    "large groups": ((2, 6, 12, 20), (20, 3, 3, 3), {"feature_group_count": 2}),
    "groups of the batch": ((6, 5, 12, 20), (4, 5, 3, 3), {"batch_group_count": 2}),
    "large groups of the batch": ((6, 5, 12, 20), (18, 5, 3, 3), {"batch_group_count": 2}),
    "large batch": ((40, 5, 3, 3), (9, 5, 3, 3), {"padding": "VALID"}),
    "single elements": ((2, 12, 20, 5), (1, 1, 5, 33), {"dimension_numbers": CHANNELS_LAST}),
    "kernel larger than the input": ((1, 1, 6, 9), (1, 1, 8, 12), {}),
    "transposed output": ((2, 5, 12, 20), (9, 5, 3, 3), {"dimension_numbers": ("NCHW", "OIHW", "CNWH")}),
    "scattered elements": ((20, 5, 2, 12), (9, 3, 5, 3), {"dimension_numbers": ("WCNH", "OHIW", "NCHW")}),
}  # fmt: skip


def convolution(name, dtype=np.float64):
    """A function, and its arguments."""
    input_shape, kernel_shape, options = CONVOLUTIONS[name]
    options = {"window_strides": (1, 1), "padding": "SAME", "dimension_numbers": CHANNELS_FIRST} | options
    if "lhs_dilation" in options:  # JAX needs numbers in this case
        options["padding"] = [(1, 2), (3, 0)]
    arrays = [(10 * RANDOM.normal(size=shape)).astype(dtype) for shape in (input_shape, kernel_shape)]
    return lambda x, kernel: lax.conv_general_dilated(x, kernel, **options), arrays


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
@pytest.mark.parametrize("name", CONVOLUTIONS)
def test_convolutions(name, dtype):
    convolve, arrays = convolution(name, dtype)
    compare_repeatedly(convolve, *arrays, tolerance=1e-9)
    if dtype == np.float64:
        gradient = jax.grad(lambda x, kernel: jnp.sum(jnp.sin(convolve(x, kernel) / 99)), (0, 1))
        compare_repeatedly(gradient, *arrays, tolerance=1e-9)


def random_convolution(random, dtype):
    """A function, and its arguments.  At some positions, the window may not contain any element of the input."""
    rank, groups, has_batch_groups = int(random.integers(4)), int(random.integers(1, 4)), bool(random.integers(2))
    batch, features, outputs = map(int, random.integers(1, 5, 3))
    sizes, window = random.integers(1, 9, rank), random.integers(1, 5, rank)
    strides, gaps, dilations = (random.choice([1, 1, 2, 3], rank).tolist() for _ in range(3))
    padding = np.maximum(random.choice([-1, 0, 0, 1, 2, 3], (rank, 2)), -(sizes // 3)[:, None]).tolist()
    layouts = [random.permutation(rank + 2) for _ in range(3)]
    batch_groups, feature_groups = (groups, 1) if has_batch_groups else (1, groups)
    counts = (batch * batch_groups, features * feature_groups, *sizes), (outputs * groups, features, *window)
    shapes = [np.array(numbers)[np.argsort(layout)] for numbers, layout in zip(counts, layouts)]
    arrays = [random.normal(size=shape).astype(dtype) for shape in shapes]
    dimension_numbers = lax.ConvDimensionNumbers(*(tuple(layout.tolist()) for layout in layouts))
    options = {"lhs_dilation": gaps, "rhs_dilation": dilations, "dimension_numbers": dimension_numbers}
    options |= {"feature_group_count": feature_groups, "batch_group_count": batch_groups}
    return lambda x, kernel: lax.conv_general_dilated(x, kernel, strides, padding, **options), arrays


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex64])
@pytest.mark.parametrize("seed", range(20))
def test_random_convolutions(seed, dtype):
    random = np.random.default_rng(seed)
    for _ in range(3):
        convolve, arrays = random_convolution(random, dtype)
        gradients = lambda x, kernel: jax.vjp(convolve, x, kernel)[1](1 + convolve(x, kernel))
        batch = lambda x, kernel: jax.vmap(convolve, (0, None))(jnp.stack([x, -x, 2 * x]), kernel)
        for program in (convolve, gradients, batch):
            assert_trees_match(jit(program)(*arrays), jit_with_xla(program)(*arrays), 1e-9)


@pytest.mark.parametrize("name", ["many channels", "strides", "dilated rows", "groups of the batch", "wide kernel"])
def test_methods_for_convolutions(name, monkeypatch):
    """All are correct for any sizes and layouts, not only those for which they are estimated to be the fastest."""
    convolve, (x, kernel) = convolution(name)
    x[0, 0, 3, 4], x[-1, -1, 2, 2] = np.inf, np.nan
    programs = [
        (convolve, (x, kernel)),
        (lambda x, kernel: convolve(x.T, kernel.T), (x.T.copy(), kernel.T.copy())),
        (lambda x, kernel: convolve(x[::-1, :, ::-1], kernel[:, ::-1, :, ::-1]), (x, kernel)),
    ]
    expected = [jit_with_xla(program)(*arguments) for program, arguments in programs]
    find_methods, method_counts = MethodSearch.methods, {1}
    number = 0
    while number < max(method_counts):

        def one_method(search, number=number):
            methods = list(find_methods(search))
            method_counts.add(len(methods))
            return [methods[number % len(methods)]]

        monkeypatch.setattr(MethodSearch, "methods", one_method)
        for (program, arguments), result in zip(programs, expected):
            assert_trees_match(jit(program)(*arguments), result, 1e-9)
        number += 1
    assert number >= 8  # for "strides" and registers of 64 bytes; there are more methods for smaller registers


def test_convolutions_with_the_registers_of_other_processors(other_processor):
    for name in ("many channels", "strides with channels last", "groups of the batch", "wide kernel"):
        convolve, arrays = convolution(name)
        gradient = jax.grad(lambda x, kernel: jnp.sum(jnp.sin(convolve(x, kernel) / 99)), (0, 1))
        for dtype in (np.float64, np.float32):
            arguments = [array.astype(dtype) for array in arrays]
            assert_trees_match(jit(gradient)(*arguments), jit_with_xla(gradient)(*arguments), 1e-9)


def test_reversed_windows():
    convolve, arrays = convolution("many channels")
    text = str(jax.jit(convolve).lower(*arrays).compiler_ir("stablehlo"))
    reversed_text = text.replace("reverse = [false, false]", "reverse = [false, true]")
    assert reversed_text != text
    compare_repeatedly(with_program(reversed_text, convolve, *arrays), *arrays, tolerance=1e-9)


@pytest.mark.parametrize("name", ["many channels", "strides with channels last", "large groups", "large batch"])
def test_convolutions_with_a_small_cache(name):
    """The sums over the elements of the window are computed in several parts."""
    with interceptor.override(tile_size=512):
        test_convolutions(name, np.float64)


@pytest.mark.parametrize("mode", ["same", "full", "valid"])
@pytest.mark.parametrize("kernel_length", [1, 2, 7, 8, 9, 40])
def test_convolutions_of_one_dimension(kernel_length, mode):
    kernel = RANDOM.normal(size=kernel_length)
    for length in (5, 128, 389):
        compare_repeatedly(lambda x, kernel: jnp.convolve(x, kernel, mode), RANDOM.normal(size=length), kernel)


# -- cumulative operations ----------------------------------------------------------------------

CUMULATIVE = {
    "sum": lax.cumsum,
    "product": lambda x, **options: lax.cumprod(1 + x / 100, **options),
    "maximum": lax.cummax,
    "minimum": lax.cummin,
    "logarithm of a sum": lax.cumlogsumexp,
    "integers": lambda x, **options: lax.cumsum((100 * x).astype(jnp.int32), **options),
    "expensive input": lambda x, **options: lax.cumsum(jnp.sin(x) * jnp.exp(x), **options),
}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shape, axis", [((1003,), 0), ((2, 501), 1), ((501, 2), 0), ((3, 200, 2), 1), ((40, 50), 0), ((1,), 0)])  # fmt: skip
@pytest.mark.parametrize("name", CUMULATIVE)
def test_cumulative_operations(name, shape, axis, reverse):
    compare_repeatedly(lambda x: CUMULATIVE[name](x, axis=axis, reverse=reverse), RANDOM.normal(size=shape))


# -- matrix products ------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("shape", [(2000, 3), (300, 40), (40, 300), (3, 2000), (1, 50), (50, 1)])
def test_products_of_matrices_and_vectors(shape, dtype):
    matrix = RANDOM.normal(size=shape).astype(dtype)
    left, right = RANDOM.normal(size=shape[0]), RANDOM.normal(size=shape[1]) + dtype(0)
    compare_repeatedly(lambda a, x, y: (a.T @ x, x @ a, a @ y, y @ a.T, jnp.sin(x) @ (a * 2)), matrix, left, right)


def test_batches_of_products():
    vectors, matrices = RANDOM.normal(size=(5, 60)), RANDOM.normal(size=(5, 60, 30))
    compare_repeatedly(jax.vmap(lambda x, a: (x @ a, a.T @ x, a @ (x @ a))), vectors, matrices)
    tensors = RANDOM.normal(size=(5, 6, 10, 7, 4))
    compare_repeatedly(lambda x, a: jnp.einsum("bij,bijkl->bkl", x.reshape(5, 6, 10), a), vectors, tensors)
