"""jax.numpy and jax.lax functions."""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, jit, jit_with_xla, optimized_code
from jax import lax

from jax_llvm.compiler.legalization import separate_constant_indices

RANDOM = np.random.default_rng(0)
VECTOR = RANDOM.normal(size=17)
POSITIVE = np.abs(VECTOR) + 0.1
UNIT = np.tanh(VECTOR)
MATRIX = RANDOM.normal(size=(5, 7))
SQUARE = RANDOM.normal(size=(6, 6))
CUBE = RANDOM.normal(size=(3, 4, 5))
INTEGERS = RANDOM.integers(-9, 10, size=17)
OTHER_INTEGERS = RANDOM.integers(-3, 4, size=17)
UNSIGNED = RANDOM.integers(0, 200, size=17).astype(np.uint8)
BOOLEANS = RANDOM.random(17) > 0.5
COMPLEX = VECTOR + 1j * RANDOM.normal(size=17)
SPECIAL = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 1e-300, -2.5, 3.5, 1e300])

UNARY = """abs absolute negative positive sign exp exp2 expm1 sin cos tan sinh cosh tanh arctan arcsinh square
    cbrt floor ceil rint trunc isfinite isinf isnan isposinf isneginf signbit reciprocal degrees radians sinc
    nan_to_num deg2rad rad2deg i0 spacing""".split()
UNARY_POSITIVE = "sqrt log log2 log10 log1p arccosh".split()
UNARY_UNIT = "arcsin arccos arctanh".split()
BINARY = """add subtract multiply divide true_divide maximum minimum fmax fmin arctan2 hypot logaddexp logaddexp2
    copysign nextafter remainder mod fmod floor_divide greater greater_equal less less_equal equal not_equal
    heaviside""".split()
REDUCTIONS = """sum prod max min mean var std any all argmax argmin nansum nanmax nanmin nanmean nanstd nanvar nanprod
    nanargmax nanargmin count_nonzero median ptp""".split()


@pytest.mark.parametrize("name", UNARY)
def test_unary(name):
    function = getattr(jnp, name)
    for argument in (VECTOR, MATRIX, VECTOR.astype(np.float32)):
        assert_matches_jax(function, argument)


@pytest.mark.parametrize("name", UNARY_POSITIVE)
def test_unary_positive(name):
    offset = 1.0 if name == "arccosh" else 0.0
    assert_matches_jax(getattr(jnp, name), POSITIVE + offset)
    assert_matches_jax(getattr(jnp, name), (POSITIVE + offset).astype(np.float32))


@pytest.mark.parametrize("name", UNARY_UNIT)
def test_unary_unit_interval(name):
    assert_matches_jax(getattr(jnp, name), UNIT)


@pytest.mark.parametrize(
    "name",
    "abs negative sign exp log sqrt sin cos tan sinh cosh tanh square reciprocal log1p expm1 real imag conj angle isfinite arcsin arccos arctan arcsinh arccosh arctanh".split(),
)
def test_unary_complex(name):
    assert_matches_jax(getattr(jnp, name), COMPLEX)
    assert_matches_jax(getattr(jnp, name), COMPLEX.astype(np.complex64), tolerance=1e-4)


@pytest.mark.parametrize(
    "name",
    "abs sign sqrt exp log floor ceil rint tanh isfinite isinf isnan negative square sin cos cbrt signbit".split(),
)
def test_special_values(name):
    assert_matches_jax(getattr(jnp, name), SPECIAL)


def test_combinations_of_special_values():
    """Infinite and undefined intermediate results have the same consequences as with XLA."""
    first, second = (numbers.ravel() for numbers in np.meshgrid([*SPECIAL, 800.0, -800.0], [*SPECIAL, 800.0, -800.0]))
    functions = [jnp.exp, jnp.log, jnp.sqrt, jnp.tanh, jnp.reciprocal, lambda x: x]
    has_exact_products = jax.__version_info__ >= (0, 11, 2)  # before, XLA replaced exp(x) * exp(y) by exp(x + y)

    def combine(x, y):
        pairs = [(f(x), g(y)) for f in functions for g in functions if has_exact_products or not f is g is jnp.exp]
        return [operation(*pair) for operation in (jnp.add, jnp.multiply, jnp.divide, jnp.maximum) for pair in pairs]

    assert_matches_jax(combine, first, second)


@pytest.mark.parametrize("name", BINARY)
def test_binary(name):
    function = getattr(jnp, name)
    assert_matches_jax(function, VECTOR, VECTOR[::-1].copy())
    assert_matches_jax(function, MATRIX, MATRIX[0])
    assert_matches_jax(function, VECTOR.astype(np.float32), 1.5)


@pytest.mark.parametrize("name", "maximum minimum fmax fmin greater equal not_equal less_equal divide power".split())
def test_binary_special_values(name):
    grid = np.meshgrid(SPECIAL, SPECIAL)
    assert_matches_jax(getattr(jnp, name), *grid)


@pytest.mark.parametrize(
    "name",
    "add subtract multiply divide floor_divide remainder fmod maximum minimum power bitwise_and bitwise_or bitwise_xor left_shift right_shift gcd lcm less equal".split(),
)
def test_binary_integers(name):
    right = np.abs(OTHER_INTEGERS) if name in ("power", "left_shift", "right_shift") else OTHER_INTEGERS
    for dtype in (np.int64, np.int32, np.int8):
        assert_matches_jax(getattr(jnp, name), INTEGERS.astype(dtype), right.astype(dtype))


def test_integer_edge_cases():
    extremes = np.array([-128, 127, 5, 0, -128], np.int8)
    divisors = np.array([-1, 0, 0, 0, 1], np.int8)
    assert_matches_jax(lax.div, extremes, divisors)
    assert_matches_jax(lax.rem, extremes, divisors)
    amounts = np.array([0, 7, 8, 9, 100], np.int8)
    assert_matches_jax(lax.shift_left, extremes, amounts)
    assert_matches_jax(lax.shift_right_arithmetic, extremes, amounts)
    assert_matches_jax(lax.shift_right_logical, extremes, amounts)
    assert_matches_jax(lax.population_count, extremes)
    assert_matches_jax(lax.clz, extremes)
    assert_matches_jax(lax.bitwise_not, extremes)


def test_unsigned_and_boolean():
    assert_matches_jax(lambda x: (x + x, x // 3, x % 7, x > 100, x.max(), x.sum(), -x), UNSIGNED)
    assert_matches_jax(lambda x: (~x, x & x[::-1], x | x[::-1], x ^ x[::-1], x.sum(), x.any(), x.all()), BOOLEANS)


MASKS = {
    "product": lambda mask, x: (mask * x, x * mask, 1.0 * mask * x, mask * x[1], jnp.sum(mask * x), mask * (mask * x)),
    "comparison": lambda mask, x: (jnp.isfinite(x) * x, (x > 0) * x),
    "quotient": lambda mask, x: (mask / jnp.sqrt(x), mask / x[3], mask / 0.0, mask / x, x / mask),
    "quotient with a column": lambda mask, x: jnp.eye(5, dtype=bool) / x[:, None],
    "scalar product": lambda mask, x: (jnp.dot(mask, x), jnp.vdot(x, mask), jnp.einsum("i,i->i", mask, x)),
    "matrix": lambda mask, x: (jnp.eye(5) * x, mask[:, None] * x, jnp.outer(mask, x), jnp.ones((2, 5)) * x @ mask),
    "function": lambda mask, x: (jax.nn.one_hot(1, 5) * x, weighted_mean(x, mask.astype(x.dtype))),
    "gradient": lambda mask, x: jax.grad(lambda x: jnp.sum(mask * jnp.sqrt(x)) + jnp.sum(mask * x**2))(x),
}


@jax.jit
def weighted_mean(x, weights):
    normalized = weights / jnp.sum(weights)
    return jnp.sum(x * weights) * jnp.sum(normalized) + jnp.max(weights) + jnp.min(jnp.sin(weights))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", MASKS)
def test_masks(name, dtype):
    """Zero times infinity is zero if the zero was a condition, although this is not what the standard says."""
    if name == "scalar product" and jax.__version_info__ < (0, 10, 2):
        pytest.skip("XLA followed the standard")
    x = np.array([2.0, np.inf, np.nan, 0.0, 3.0], dtype)
    assert_matches_jax(MASKS[name], np.array([True, False, False, False, True]), x)


def test_masks_of_other_types():
    mask, numbers = np.array([True, False, True]), np.array([3, 4, 5])
    products = lambda mask, *arrays: [mask * array for array in arrays] + [mask / (array + 1) for array in arrays]
    assert_matches_jax(
        products, mask, numbers, numbers.astype(np.uint8), numbers * (1 + 2j), numbers.astype(np.float16)
    )
    converted = lambda mask, x: (mask.astype(x.dtype) * x, x * mask.astype(x.dtype), mask.astype(x.dtype) / jnp.sqrt(x))
    for dtype in (np.complex64, np.complex128):
        assert_matches_jax(converted, mask, np.array([1 + 2j, complex(np.nan, 1), complex(1, np.inf)], dtype))


CONSTANT_DIVISORS = {
    "number": lambda x: x / 1.7,
    "expression": lambda x: x / jnp.sqrt(2 * jnp.pi),
    "column": lambda x: x[:, None] / jnp.array([[3.0], [0.0], [jnp.inf]], x.dtype),
    "limits": lambda x: (x / 0, x / jnp.finfo(x.dtype).max, x / jnp.nan),
    "subnormal number": lambda x: x / (jnp.finfo(x.dtype).tiny / 2),
}


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.complex128])
@pytest.mark.parametrize("name", CONSTANT_DIVISORS)
def test_quotients_by_constants(name, dtype):
    """They have to be rounded like those of XLA."""
    if name == "subnormal number" and jax.__version_info__ < (0, 11):
        pytest.skip("XLA returned infinity and NaN")
    x = RANDOM.normal(size=(3, 100)).astype(dtype)
    x[0, :4] = 0, -0.0, np.inf, np.nan
    expected, actual = (compiler(CONSTANT_DIVISORS[name])(x) for compiler in (jit_with_xla, jit))
    jax.tree.map(np.testing.assert_array_equal, actual, expected)


def test_number_just_below_limit():
    """Potentials with a cutoff divide by the distance to it, and here an exact quotient would reach it."""
    limit, unit = 3.77118, 2.0951
    below = np.nextafter(np.float32(limit), np.float32(0))
    assert jit(lambda x: x / unit - limit / unit)(below) < 0
    assert "fdiv" not in optimized_code(lambda x: x / unit - limit / unit, below)


def test_binary_complex():
    other = COMPLEX[::-1].copy()
    assert_matches_jax(lambda x, y: (x + y, x - y, x * y, x / y, x**y, x == y, x != y, x**2, x**-1.5), COMPLEX, other)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_quotients_and_powers_of_special_complex_numbers(dtype):
    zeros, infinities = [0.0, -0.0], [np.inf, -np.inf]
    numbers = np.array([complex(real, imag) for real in (1.0, -2.5, *zeros) for imag in (0.5, *zeros)], dtype)
    limits = np.array([complex(real, imag) for parts in (zeros, infinities) for real in parts for imag in parts], dtype)
    assert_matches_jax(lambda x, y: (x[:, None] / y, 1 / y, lax.rsqrt(y)), numbers, limits)
    assert_matches_jax(lambda x: (x[:, None] ** x, x**2), numbers)


@pytest.mark.parametrize(
    "target",
    "float16 bfloat16 float32 float64 int8 int16 int32 int64 uint8 uint16 uint32 uint64 bool complex64 complex128".split(),
)
def test_conversions(target):
    dtype = getattr(jnp, target)
    for source in (VECTOR * 20, INTEGERS, UNSIGNED, BOOLEANS, (VECTOR * 20).astype(np.float32)):
        if target.startswith("uint"):
            source = np.abs(source) if source.dtype != bool else source
        assert_matches_jax(lambda x: x.astype(dtype), source)
    if target.startswith("complex"):
        assert_matches_jax(lambda x: x.astype(dtype), COMPLEX)


def test_saturating_conversions():
    values = np.array([1e10, -1e10, np.inf, -np.inf, 300.0, -300.0])
    for dtype in (jnp.int32, jnp.int8, jnp.uint8):
        assert_matches_jax(lambda x: lax.convert_element_type(x, dtype), values)


@pytest.mark.parametrize("name", REDUCTIONS)
def test_reductions(name):
    function = getattr(jnp, name)
    assert_matches_jax(function, VECTOR)
    assert_matches_jax(function, VECTOR.astype(np.float32))
    for axis in (0, 1, -1) if "arg" in name else (0, 1, (0, 1), (0, 2), (1, 2), 2):
        assert_matches_jax(lambda x: function(x, axis=axis), CUBE)


def test_reductions_of_other_types():
    assert_matches_jax(lambda x: (x.sum(), x.prod(), x.max(), x.min(), x.argmax(), jnp.mean(x)), INTEGERS)
    assert_matches_jax(lambda x: (x.sum(), x.prod(), jnp.mean(x)), COMPLEX)
    assert_matches_jax(lambda x: jnp.sum(x, axis=0), np.zeros((0, 3)))
    assert_matches_jax(lambda x: jnp.max(x, axis=1, initial=-1.0), np.zeros((3, 0)))


@pytest.mark.parametrize("name", "cumsum cumprod nancumsum".split())
def test_cumulative(name):
    function = getattr(jnp, name)
    assert_matches_jax(function, VECTOR)
    for axis in (0, 1, 2):
        assert_matches_jax(lambda x: function(x, axis=axis), CUBE)


def test_cumulative_lax():
    assert_matches_jax(lambda x: (lax.cummax(x), lax.cummin(x, reverse=True), lax.cumlogsumexp(x)), VECTOR)
    assert_matches_jax(lambda x: lax.associative_scan(jnp.add, x), VECTOR)


SHAPE_FUNCTIONS = {
    "reshape": lambda x: (x.reshape(-1), x.reshape(4, 15), x.reshape(5, 4, 3)),
    "transpose": lambda x: (x.T, x.transpose(1, 0, 2), x.transpose(2, 0, 1) + 1),
    "transposed_reshape": lambda x: (x.T.reshape(-1), x.transpose(1, 0, 2).reshape(2, 30)),
    "flip": lambda x: (jnp.flip(x), jnp.flip(x, 1), x[::-1, :, ::-2]),
    "roll": lambda x: (jnp.roll(x, 2), jnp.roll(x, 1, axis=1)),
    "broadcast": lambda x: (jnp.broadcast_to(x[:, :1], (2, 3, 4, 5)), x[:, None] * x[None]),
    "slicing": lambda x: (x[1], x[:, 1:3], x[..., ::2], x[-1, 1:, -2], x[:, None, 2]),
    "concatenate": lambda x: (jnp.concatenate([x, x + 1], 0), jnp.concatenate([x, x[:, :2]], 1), jnp.stack([x, x], -1)),
    "split": lambda x: (jnp.split(x, 2, axis=1), jnp.array_split(x, 3, axis=2)),
    "pad": lambda x: (
        jnp.pad(x, 1),
        jnp.pad(x, ((0, 1), (2, 0), (1, 1)), constant_values=3),
        jnp.pad(x, 2, mode="reflect"),
    ),
    "tile_repeat": lambda x: (jnp.tile(x, (2, 1, 2)), jnp.repeat(x, 2, axis=1)),
    "expand_squeeze": lambda x: (jnp.expand_dims(x, 1), jnp.squeeze(x[:1], 0), jnp.atleast_2d(x[0, 0])),
    "moveaxis": lambda x: (jnp.moveaxis(x, 0, -1), jnp.swapaxes(x, 1, 2), jnp.rollaxis(x, 2)),
    "rot90": lambda x: (jnp.rot90(x), jnp.rot90(x, 3, axes=(1, 2))),
    "diff": lambda x: (jnp.diff(x), jnp.diff(x, 2, axis=1), jnp.gradient(x)),
    "tri": lambda x: (jnp.tril(x), jnp.triu(x, 1), jnp.diagonal(x), jnp.trace(x)),
    "take": lambda x: (
        jnp.take(x, jnp.array([2, 0, 1, 1]), axis=0),
        jnp.take(x, 7),
        jnp.take(x, jnp.array([[1, 2], [3, 0]]), axis=1),
    ),
    "take_along": lambda x: jnp.take_along_axis(x, jnp.argsort(x, axis=1), axis=1),
    "where": lambda x: (jnp.where(x > 0, x, -1), jnp.clip(x, -0.5, 0.5), jnp.select([x > 1, x < 0], [x, -x], 5)),
    "cross": lambda x: (jnp.cross(x[:, 0, :3], x[:, 1, :3]), jnp.outer(x[0, 0], x[0, 1]), jnp.kron(x[0], x[1, :2, :2])),
}


@pytest.mark.parametrize("name", SHAPE_FUNCTIONS)
def test_shapes(name):
    assert_matches_jax(SHAPE_FUNCTIONS[name], CUBE)


def test_creation():
    assert_matches_jax(
        lambda x: (
            jnp.arange(5) * x, jnp.linspace(0, x, 7), jnp.eye(3) * x, jnp.zeros((2, 3)), jnp.full((3,), x),
            jnp.logspace(0, 1, 4), jnp.meshgrid(jnp.arange(3), jnp.arange(2)), jnp.tri(3), jnp.vander(jnp.arange(3.0)),
            jnp.array([[1.0, x], [3.0, 4.0]]), jnp.diag(jnp.arange(3.0)), jnp.indices((2, 2)), jnp.hanning(5),
        ),
        2.0,
    )  # fmt: skip


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32, np.uint32, np.int64, np.uint64])
def test_indices_out_of_range(dtype):
    """They are moved into the range or ignored; those without a sign can be too large for an integer with a sign."""
    x, limits = np.arange(10.0), np.iinfo(dtype)
    numbers = np.array([limits.min, 3, limits.max // 2 + 1, limits.max - 1, limits.max], dtype)

    def access(x, indices):
        results = [x.at[indices].get(mode=mode) for mode in ("clip", "drop")]
        results += [jnp.take_along_axis(x, indices, axis=0, mode=mode) for mode in ("clip", "fill")]
        results += [x.at[indices].set(-1, mode=mode) for mode in ("clip", "drop")]
        for index in indices:
            results.append(lax.dynamic_slice(x, (index,), (2,)))
            results.append(lax.dynamic_update_slice(x, x[:3] + 0.5, (index,)))
        return results

    assert_matches_jax(access, x, numbers)
    # Older versions of XLA regard large constants without a sign as negative numbers.
    if numbers.dtype.kind == "i" or jax.__version_info__ >= (0, 12, 2):
        assert_matches_jax(lambda x: access(x, jnp.asarray(numbers)), x)


def test_indexed_updates():
    indices = jnp.array([1, 3, 3, 20, -1])

    def update(x):
        return (
            x.at[2].set(5.0), x.at[1:4].add(x[:3]), x.at[indices].add(1.0), x.at[indices].set(7.0, mode="clip"),
            x.at[indices].multiply(2.0), x.at[indices].min(0.0), x.at[indices].max(jnp.arange(5.0)), x.at[::2].set(x[::-1][::2]),
            x.at[indices].get(mode="fill", fill_value=9.0), x[indices], x.at[np.array([True, False] * 8 + [True])].set(0.0),
        )  # fmt: skip

    assert_matches_jax(update, VECTOR)


def test_multidimensional_updates():
    rows, columns = jnp.array([0, 2, 1]), jnp.array([3, 1, 1])

    def update(x):
        return (
            x[rows, columns], x[rows], x[:, columns], x[rows[:, None], columns], x.at[rows, columns].set(1.0),
            x.at[:, columns].add(2.0), x.at[rows].multiply(x[rows]), x.at[1].set(x[2]), x.at[:, 1].set(0.0),
        )  # fmt: skip

    assert_matches_jax(update, CUBE)


@pytest.mark.parametrize("mode", ["clip", "fill"])
def test_indices_and_slices(mode):
    """Dimensions with a constant range need no indices."""
    indices = np.array([[2, 0, -1], [1, 9, 1]])

    def select(x, i):
        return [
            x.at[index].get(mode=mode) for index in [np.s_[i, 1:3], np.s_[1:, i, :2], np.s_[:, 1:4, i], np.s_[i, 2:, i]]
        ]

    assert_matches_jax(select, CUBE, indices)
    module = jax.jit(select).lower(CUBE, indices).compiler_ir("stablehlo")
    separate_constant_indices(module)
    assert module.operation.verify()
    dimensions = re.findall(r"start_index_map = \[(.*?)\]", str(module))
    assert dimensions == ["0", "1", "2", "0, 2"]


def test_chained_updates():
    def update(x):
        y = x.at[0].set(1.0)
        z = y.at[1].set(x[0] + y[0])
        w = z.at[2:5].set(z[0:3])
        return x, y, z, w, w.at[::-1].set(w)

    assert_matches_jax(update, VECTOR)


SORTING = {
    "sort": lambda x: (jnp.sort(x), jnp.sort(x, axis=0) if x.ndim > 1 else x, jnp.sort(x, descending=True)),
    "argsort": lambda x: (jnp.argsort(x), jnp.argsort(x, axis=0)),
    "median": lambda x: (jnp.median(x), jnp.quantile(x, jnp.array([0.1, 0.7])), jnp.percentile(x, 30.0)),
    "top_k": lambda x: lax.top_k(x, 3),
    "approx_top_k": lambda x: lax.approx_max_k(x, 2)[0],
    "partition": lambda x: jnp.sort(jnp.partition(x, 2)[..., :2]),
}


@pytest.mark.parametrize("name", SORTING)
def test_sorting(name):
    assert_matches_jax(SORTING[name], VECTOR)
    assert_matches_jax(SORTING[name], np.round(MATRIX * 2))
    assert_matches_jax(SORTING[name], RANDOM.normal(size=1000))


def test_sorting_special():
    assert_matches_jax(lambda x: (jnp.sort(x), jnp.argsort(x), jnp.unique(x, size=8)), SPECIAL)
    assert_matches_jax(lambda x, y: jnp.lexsort((x, y)), INTEGERS, OTHER_INTEGERS)
    assert_matches_jax(
        lambda x: (jnp.sort(x), jnp.argsort(x, stable=True), jnp.unique(x, size=10, return_counts=True)), INTEGERS
    )
    assert_matches_jax(lambda x: jnp.sort(x), COMPLEX)
    assert_matches_jax(lambda x, y: lax.sort((x, y), num_keys=1), INTEGERS, VECTOR)


def test_searching():
    assert_matches_jax(
        lambda x: (
            jnp.searchsorted(jnp.sort(x), jnp.array([0.0, 0.5, -3.0])), jnp.nonzero(x > 0, size=10), jnp.digitize(x, jnp.array([-1.0, 0.0, 1.0])),
            jnp.interp(x, jnp.arange(5.0), jnp.arange(5.0) ** 2), jnp.histogram(x, bins=5), jnp.bincount(jnp.abs(x).astype(int), length=4),
        ),
        VECTOR,
    )  # fmt: skip


MATRIX_PRODUCTS = {
    "matmul": lambda a: (a @ a.T, a.T @ a, a @ a[0], a[0] @ a.T, a[0] @ a[1]),
    "dot": lambda a: (jnp.dot(a, a[1]), jnp.vdot(a, a), jnp.inner(a, a), jnp.tensordot(a, a, 2)),
    "einsum": lambda a: (
        jnp.einsum("ij,kj->ik", a, a),
        jnp.einsum("ij->j", a),
        jnp.einsum("ij,ij->i", a, a),
        jnp.einsum("ij,kl->ikjl", a, a),
    ),
    "batched": lambda a: jnp.einsum("bij,bjk->bik", jnp.stack([a, 2 * a]), jnp.stack([a.T, a.T])),
    "multi": lambda a: jnp.linalg.multi_dot([a, a.T, a]),
}


@pytest.mark.parametrize("name", MATRIX_PRODUCTS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32, np.complex128])
def test_matrix_products(name, dtype):
    assert_matches_jax(MATRIX_PRODUCTS[name], (MATRIX * 3).astype(dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64])
def test_large_matrix_products(dtype):
    a = RANDOM.normal(size=(60, 50)).astype(dtype)
    if np.dtype(dtype).kind == "c":
        a = a + 1j * RANDOM.normal(size=(60, 50)).astype(a.real.dtype)
    tolerance = 1e-3 if np.dtype(dtype).itemsize in (4,) or dtype == np.complex64 else 1e-10
    assert_matches_jax(
        lambda a: (a @ a.T, a.T @ a, a[::2] @ a[::2].T, a[:, ::-1] @ a.T, a @ a[0], a.T @ a[:, 0]),
        a,
        tolerance=tolerance,
    )
    batch = np.stack([a, a * 2])
    assert_matches_jax(
        lambda a: (a @ a.swapaxes(1, 2), jnp.einsum("bij,cij->bc", a, a)), batch, tolerance=tolerance * 10
    )


CONVOLUTIONS = {
    "convolve": lambda x: (jnp.convolve(x, x[:5]), jnp.convolve(x, x[:4], "same"), jnp.convolve(x, x[:3], "valid"), jnp.correlate(x, x[:3])),
    "strided": lambda x: lax.conv(x[None, None], x[None, None, :5], (2,), "SAME"),
    "dilated": lambda x: lax.conv_general_dilated(x[None, None], x[None, None, :3], (1,), ((2, 3),), lhs_dilation=(2,), rhs_dilation=(3,)),
    "two_dimensional": lambda x: lax.conv_general_dilated(
        x[:16].reshape(1, 4, 4, 1), x[:12].reshape(3, 2, 1, 2), (1, 2), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    ),
    "grouped": lambda x: lax.conv_general_dilated(x[:16].reshape(1, 4, 4), x[:8].reshape(4, 1, 2), (1,), "VALID", feature_group_count=4),
    "transposed": lambda x: lax.conv_transpose(x[None, :, None], x[:3].reshape(3, 1, 1), (2,), "SAME"),
}  # fmt: skip


@pytest.mark.parametrize("name", CONVOLUTIONS)
def test_convolutions(name):
    assert_matches_jax(CONVOLUTIONS[name], VECTOR)
    assert_matches_jax(
        jax.grad(lambda x: sum(jnp.sum(jnp.sin(y)) for y in jax.tree.leaves(CONVOLUTIONS[name](x)))), VECTOR
    )


def test_pooling():
    image = jnp.asarray(RANDOM.normal(size=(1, 6, 6, 2)))

    def pool(x):
        return (
            lax.reduce_window(x, -jnp.inf, lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID"),
            lax.reduce_window(x, 0.0, lax.add, (1, 3, 3, 1), (1, 1, 1, 1), "SAME"),
            lax.reduce_window(
                x,
                0.0,
                lax.add,
                (1, 2, 2, 1),
                (1, 1, 1, 1),
                "SAME",
                base_dilation=(1, 2, 1, 1),
                window_dilation=(1, 1, 2, 1),
            ),
        )

    assert_matches_jax(pool, image)
    assert_matches_jax(jax.grad(lambda x: sum(jnp.sum(y**2) for y in pool(x)[:2])), image)


FOURIER = {
    "fft": lambda x: (jnp.fft.fft(x), jnp.fft.ifft(x), jnp.fft.fft(x, n=20), jnp.fft.fft(x[:16]), jnp.fft.fft(x[:15]), jnp.fft.fft(x[:14])),
    "rfft": lambda x: (jnp.fft.rfft(x), jnp.fft.irfft(jnp.fft.rfft(x)), jnp.fft.irfft(jnp.fft.rfft(x), n=17), jnp.fft.rfft(x[:16])),
    "hfft": lambda x: (jnp.fft.hfft(x), jnp.fft.ihfft(x)),
    "fft2": lambda x: (jnp.fft.fft2(x[:12].reshape(3, 4)), jnp.fft.rfft2(x[:12].reshape(3, 4)), jnp.fft.irfft2(x[:12].reshape(4, 3))),
    "fftn": lambda x: (jnp.fft.fftn(x[:16].reshape(2, 2, 4)), jnp.fft.ifftn(x[:8].reshape(2, 2, 2)), jnp.fft.rfftn(x[:16].reshape(2, 2, 4))),
    "shift": lambda x: (jnp.fft.fftshift(x), jnp.fft.fftfreq(9), jnp.fft.rfftfreq(8)),
}  # fmt: skip


@pytest.mark.parametrize("name", FOURIER)
def test_fourier(name):
    assert_matches_jax(FOURIER[name], VECTOR)
    assert_matches_jax(FOURIER[name], VECTOR.astype(np.float32), tolerance=1e-4)


def test_polynomials():
    assert_matches_jax(
        lambda x: (
            jnp.polyval(x[:4], x),
            jnp.polyfit(jnp.arange(6.0), x[:6], 2),
            jnp.roots(x[:4], strip_zeros=False),
            jnp.polymul(x[:3], x[:4]),
        ),
        VECTOR,
        tolerance=1e-8,
    )


def test_statistics():
    assert_matches_jax(lambda x: (jnp.cov(x), jnp.corrcoef(x), jnp.average(x, weights=jnp.arange(5.0), axis=0)), MATRIX)


def test_apply_and_vectorize():
    assert_matches_jax(lambda x: jnp.apply_along_axis(lambda row: row / row.sum(), 1, x), MATRIX)
    assert_matches_jax(jnp.vectorize(lambda a, b: a + b.sum(), signature="(),(n)->()"), VECTOR[:5], MATRIX)


def test_random():
    key = jax.random.key(3)

    def sample(key):
        first, second = jax.random.split(key)
        return (
            jax.random.uniform(first, (5,)), jax.random.normal(second, (3, 2)), jax.random.randint(first, (4,), 0, 10),
            jax.random.permutation(second, 8), jax.random.gamma(first, 2.0, (3,)), jax.random.choice(first, 5, (3,), replace=False),
            jax.random.bernoulli(first, 0.3, (6,)), jax.random.exponential(first, (2,)), jax.random.categorical(first, jnp.zeros(4)),
            jax.random.truncated_normal(first, -1, 1, (3,)), jax.random.poisson(first, 3.0, (3,)), jax.random.beta(first, 1.0, 2.0),
        )  # fmt: skip

    assert_matches_jax(sample, key)


def test_miscellaneous_lax():
    assert_matches_jax(
        lambda x: (
            lax.reduce_precision(x, 8, 23), lax.reduce_precision(x, 5, 10), lax.round(x * 3, lax.RoundingMethod.AWAY_FROM_ZERO), lax.erf_inv(jnp.tanh(x)),
            lax.rsqrt(jnp.abs(x)), lax.bitcast_convert_type(x, jnp.int64), lax.bitcast_convert_type(x, jnp.int32), lax.clamp(-0.5, x, 0.5),
            lax.dynamic_slice(x, (3,), (4,)), lax.dynamic_update_slice(x, x[:3], (15,)), lax.is_finite(x), lax.integer_pow(x, 5),
        ),
        VECTOR,
    )  # fmt: skip
