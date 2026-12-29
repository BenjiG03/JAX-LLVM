"""Primitives of jax.lax and jax.random that the other tests do not reach."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, jit
from jax import lax
from jax.experimental import sparse

RANDOM = np.random.default_rng(4)
REAL = RANDOM.normal(size=(5, 4))
UNIT = RANDOM.uniform(-0.99, 0.99, size=(5, 4))
POSITIVE = np.abs(REAL) + 0.2
INTEGERS = RANDOM.integers(-1000, 1000, size=(5, 4))
BITS = RANDOM.integers(0, 2**32, size=(5, 4), dtype=np.uint32)

ELEMENTWISE = {
    "acos asin atanh": UNIT,
    "acosh": POSITIVE + 1,
    "asinh atan cos cosh sin sinh tan tanh exp exp2 expm1 cbrt sign square erf erfc logistic round floor ceil neg abs": REAL,
    "log log1p log2 sqrt rsqrt lgamma digamma reciprocal": POSITIVE,
    "erf_inv": UNIT,
    "bessel_i0e bessel_i1e is_finite": REAL,
    "sinpi cospi tanpi atanpi exp2m1": REAL,
    "asinpi acospi": UNIT,
    "log2p1": POSITIVE,
    "population_count clz bitwise_not": BITS,
}


@pytest.mark.parametrize("name", [name for names in ELEMENTWISE for name in names.split()])
def test_elementwise(name):
    function = getattr(lax, name, None)
    if function is None:
        pytest.skip("not public in this version of JAX")
    argument = next(value for names, value in ELEMENTWISE.items() if name in names.split())
    assert_matches_jax(function, argument, tolerance=1e-9)
    if argument.dtype == np.float64:
        assert_matches_jax(function, argument.astype(np.float32), tolerance=1e-4)


def test_hyperbolic_tangent():
    """``tanh`` is not taken from the math library, so check its accuracy and special values."""
    # XLA treats subnormal numbers as zero, therefore there are none.
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-300, 1e308, -19.5, 20.0, 21.0])
    ordinary = np.concatenate([10.0 ** RANDOM.uniform(-12, 1.5, 5000), -(10.0 ** RANDOM.uniform(-12, 1.5, 5000))])
    tanh = lambda x: np.asarray(compiled(x))  # noqa: E731
    compiled = jit(jnp.tanh)
    np.testing.assert_array_equal(tanh(special), np.tanh(special))
    np.testing.assert_array_equal(np.signbit(tanh(special)), np.signbit(np.tanh(special)))
    np.testing.assert_array_max_ulp(tanh(ordinary), np.tanh(ordinary), maxulp=5)
    assert tanh(0.5) == pytest.approx(np.tanh(0.5), rel=1e-15)


COMPLEX_FUNCTIONS = "exp exp2 expm1 log log2 log1p sqrt square sin cos tan sinh cosh tanh reciprocal abs".split()


@pytest.mark.parametrize("name", COMPLEX_FUNCTIONS)
def test_functions_of_complex_numbers(name):
    parts = [0.0, 1e-5, 0.7, -2.0, 30.0]
    numbers = np.array([complex(x, y) for x in parts for y in parts if x or y])
    assert_matches_jax(getattr(jnp, name), numbers, tolerance=1e-9)
    assert_matches_jax(getattr(jnp, name), numbers.astype(np.complex64), tolerance=1e-4)


def test_special_values_of_complex_functions():
    """Parts that are exactly zero, or that would be the difference of two infinite numbers."""
    compiled = {name: jit(getattr(jnp, name)) for name in ("square", "expm1", "exp", "tan")}
    x = np.array([1e200 + 1e200j, np.inf + 0j, 3 + 3j])
    np.testing.assert_array_equal(np.asarray(compiled["square"](x)).real[[0, 2]], 0)
    np.testing.assert_array_equal(np.asarray(compiled["expm1"](x)).imag[1], 0)
    assert np.isnan(np.asarray(compiled["tan"](np.array([np.inf + 1j])))).all()


PRIMITIVES = {
    "nextafter": lambda: (lambda x: (lax.nextafter(x, 2 * x), lax.nextafter(x, -jnp.inf)), REAL),
    "integer_pow": lambda: (lambda x: (lax.integer_pow(x, 7), lax.integer_pow(x, -3)), REAL),
    "mulhi": lambda: (lambda x: (lax.mulhi(x, x[::-1]), lax.mulhi(x.astype(jnp.int32), x[::-1].astype(jnp.int32))), BITS),
    "shifts": lambda: (lambda x: (lax.shift_left(x, x % 40), lax.shift_right_logical(x, x % 40), lax.shift_right_arithmetic(x, x % 70)), INTEGERS),
    "reduce_precision": lambda: (lambda x: (lax.reduce_precision(x, 5, 10), lax.reduce_precision(x, 8, 23), lax.reduce_precision(1e6 * x, 5, 2)), REAL),
    "clamp": lambda: (lambda x: (lax.clamp(-0.5, x, 0.5), lax.clamp(0.5, x, -0.5)), REAL),
    "igamma": lambda: (lambda a, x: (lax.igamma(a, x), lax.igammac(a, x), lax.igamma_grad_a(a, x)), POSITIVE, POSITIVE[::-1].copy()),
    "betainc": lambda: (lambda a, x: lax.betainc(a, a[::-1], abs(x)), POSITIVE, UNIT),
    "polygamma": lambda: (lambda x: (lax.polygamma(2.0, x), lax.zeta(3.0, x)), POSITIVE),
    "random_gamma_grad": lambda: (lax.random_gamma_grad, POSITIVE, POSITIVE[::-1].copy()),
    "bitcast": lambda: (lambda x: (lax.bitcast_convert_type(x, jnp.int64), lax.bitcast_convert_type(x, jnp.uint32)), REAL),
    "bitcast_wider": lambda: (lambda x: lax.bitcast_convert_type(x, jnp.uint64), BITS.reshape(5, 2, 2)),
    "optimization_barrier": lambda: (lambda x: lax.optimization_barrier((x + 1, x))[0], REAL),
    "stop_gradient": lambda: (jax.grad(lambda x: jnp.sum(lax.stop_gradient(x) * x)), REAL),
    "select_and_gather_add": lambda: (jax.grad(lambda x: jnp.sum(lax.reduce_window(x, -jnp.inf, lax.max, (2, 2), (1, 2), "VALID") ** 2)), REAL),
    "second_derivative_of_pooling": lambda: (jax.hessian(lambda x: jnp.sum(lax.reduce_window(x, -jnp.inf, lax.max, (2,), (1,), "VALID") ** 3)), REAL[0]),
    "generic_reduce": lambda: (lambda x: lax.reduce(x, 1.0, lambda a, b: a * b + a + b, (1,)), 0.1 * REAL),
    "variadic_reduce": lambda: (lambda x, i: lax.reduce((x, i), (-jnp.inf, 0), lambda a, b: jax.tree.map(lambda u, v: jnp.where(a[0] >= b[0], u, v), a, b), (0,)), REAL, INTEGERS),
    "reduce_bitwise": lambda: (lambda x: (lax.reduce_and(x, (0,)), lax.reduce_or(x, (1,)), lax.reduce_xor(x, (0, 1))), BITS),
    "cumulative": lambda: (lambda x: (lax.cumlogsumexp(x, 1), lax.cummax(x, 0), lax.cummin(x, 1, reverse=True), lax.cumprod(x)), REAL),
    "window_of_scalar": lambda: (lambda x: lax.reduce_window(x, 0.0, lax.add, (), (), "VALID"), 7.0),
    "generic_window": lambda: (lambda x: lax.reduce_window(x, 0.0, lambda a, b: a + b, (3, 2), (2, 1), ((1, 1), (0, 1)), window_dilation=(1, 2)), REAL),
    "sort": lambda: (lambda x, i: (lax.sort(x, 0), lax.sort((i % 3, x), 0, num_keys=2), lax.sort(-x, is_stable=False)), REAL, INTEGERS),
    "top_k": lambda: (lambda x: (lax.top_k(x, 3), lax.approx_max_k(x, 2), lax.approx_min_k(x, 2)), REAL),
    "dynamic_slices": lambda: (lambda x, i: (lax.dynamic_slice(x, (i, -1), (2, 3)), lax.dynamic_update_slice(x, x[:2, :2], (i, 9)), lax.dynamic_index_in_dim(x, i)), REAL, 7),
    "scatter_modes": lambda: (lambda x: (x.at[jnp.array([0, 9, 2])].add(1.0, mode="drop"), x.at[jnp.array([0, 0, 2])].max(1.0), x.at[:, jnp.array([1, 1])].multiply(3.0)), REAL),
    "gather_modes": lambda: (lambda x, i: (x.at[i].get(mode="fill", fill_value=7.0), jnp.take_along_axis(x, abs(i[:, :2]) % 4, 1), x.at[i % 5, abs(i) % 4].get(mode="clip")), REAL, INTEGERS % 9),
    "grouped_convolution": lambda: (lambda x, k: lax.conv_general_dilated(x, k, (1, 2), "SAME", feature_group_count=2, rhs_dilation=(2, 1)), RANDOM.normal(size=(2, 4, 7, 6)), RANDOM.normal(size=(6, 2, 3, 2))),
    "convolution_gradient": lambda: (jax.grad(lambda x, k: jnp.sum(lax.conv_transpose(x, k, (2,), "SAME", dimension_numbers=("NCH", "OIH", "NCH")) ** 2), (0, 1)), RANDOM.normal(size=(1, 2, 5)), RANDOM.normal(size=(3, 2, 3))),
    "local_convolution": lambda: (lambda x, k: lax.conv_general_dilated_local(x, k, (1,), "VALID", (2,), dimension_numbers=("NCH", "OIH", "NCH")), RANDOM.normal(size=(1, 2, 5)), RANDOM.normal(size=(3, 4, 4))),
    "custom_linear_solve": lambda: (lambda b: lax.custom_linear_solve(lambda x: 3 * x, b, lambda matvec, y: y / 3, symmetric=True), REAL),
    "custom_root": lambda: (jax.grad(lambda a: lax.custom_root(lambda x: x**2 - a, 1.0, lambda f, x: jnp.sqrt(a), lambda g, y: y / g(1.0))), 2.0),
    "associative_scan": lambda: (lambda x: lax.associative_scan(jnp.multiply, x), REAL),
    "complex_parts": lambda: (lambda x: (lax.real(lax.complex(x, x[::-1])), lax.imag(lax.conj(lax.complex(x, -x)))), REAL),
    "half_precision_solve": lambda: (lambda a, b: [lax.linalg.triangular_solve(a, b, left_side=left, lower=lower, transpose_a=transpose) for left in (False, True) for lower in (False, True) for transpose in (False, True)], (np.eye(4) + 0.1 * RANDOM.normal(size=(2, 4, 4))).astype(np.float16), RANDOM.normal(size=(2, 4, 4)).astype(np.float16)),
    "composite": lambda: (lax.composite(lambda x: jnp.sin(x) + 1, "my.function"), REAL),
}  # fmt: skip


@pytest.mark.parametrize("name", PRIMITIVES)
def test_primitives(name):
    if name == "mulhi" and not hasattr(lax, name):
        pytest.skip("JAX 0.10.0 has no such function")
    function, *arguments = PRIMITIVES[name]()
    assert_matches_jax(function, *arguments, tolerance=1e-8)


DISTRIBUTIONS = {
    "uniform normal exponential laplace logistic cauchy gumbel rademacher maxwell": (),
    "double_sided_maxwell": (0.5, 2.0),
    "truncated_normal": (-1.0, 2.0),
    "bernoulli geometric": (0.3,),
    "gamma loggamma t chisquare": (2.5,),
    "poisson": (4.0,),
    "poisson large": (50.0,),
    "beta f": (2.0, 3.0),
    "weibull_min": (1.0, 2.0),
    "pareto rayleigh": (1.5,),
    "triangular": (0.0, 0.3, 1.0),
    "wald": (1.2,),
    "binomial": (10, 0.4),
}


@pytest.mark.parametrize("implementation", ["threefry2x32", "rbg", "unsafe_rbg"])
@pytest.mark.parametrize("names", DISTRIBUTIONS)
def test_random_distributions(names, implementation):
    key = jax.random.key(11, impl=implementation)
    for name in names.split():
        distribution = getattr(jax.random, name, None)
        if distribution is None or (name == "poisson" and "rbg" in implementation):  # not supported by JAX
            continue
        assert_matches_jax(lambda k: distribution(k, *DISTRIBUTIONS[names], shape=(4, 3)), key, tolerance=1e-9)


@pytest.mark.parametrize("implementation", ["threefry2x32", "rbg", "unsafe_rbg"])
def test_random_structures(implementation):
    def program(key):
        first, second = jax.random.split(key)
        folded = jax.random.fold_in(first, 7)
        matrix = jnp.eye(3) + 0.1
        return (
            jax.random.key_data(folded), jax.random.randint(first, (4, 3), 3, 90), jax.random.permutation(first, 9), jax.random.permutation(second, jnp.arange(12.0).reshape(4, 3), axis=1, independent=True),
            jax.random.choice(first, 10, (4,), replace=False), jax.random.choice(second, jnp.arange(5.0), (6,), p=jnp.arange(5) / 10),
            jax.random.categorical(first, jnp.log(jnp.arange(1.0, 6.0)), shape=(7,)), jax.random.multivariate_normal(second, jnp.zeros(3), matrix),
            jax.random.dirichlet(first, jnp.arange(1.0, 4.0)), jax.random.ball(first, 3), jax.random.bits(second, (5,), jnp.uint8), jax.random.orthogonal(first, 3) ** 2,
            jax.vmap(lambda k: jax.random.normal(k, (2,)))(jax.random.split(key, 3)), jax.random.uniform(first, (3,), jnp.float32), jax.random.multinomial(first, 20.0, jnp.array([0.2, 0.3, 0.5])),
        )  # fmt: skip

    assert_matches_jax(program, jax.random.key(5, impl=implementation), tolerance=1e-8)


@pytest.mark.parametrize("algorithm", ["RNG_DEFAULT", "RNG_PHILOX", "RNG_THREE_FRY"])
def test_bit_generators(algorithm):
    state = np.array([0x123456789ABCDEF0, 2**64 - 2], np.uint64)  # the counter overflows
    types = [np.uint8, np.uint16, np.uint32, np.uint64]
    for shape in [(), (1,), (7,), (8,), (3, 5), (5, 3), (3, 4), (3, 5, 2), (0, 2)]:
        generate = functools.partial(lax.rng_bit_generator, algorithm=lax.RandomAlgorithm[algorithm])
        assert_matches_jax(lambda state: [generate(state, shape, dtype) for dtype in types], state)


@pytest.mark.parametrize("start", range(4))
def test_bitcasts_of_slices(start):
    """Parts of an array do not have to be aligned for wider elements."""

    def reinterpret(part):
        return (
            lax.bitcast_convert_type(part.reshape(4, 2), jnp.uint64), lax.bitcast_convert_type(part.reshape(4, 2), jnp.float64),
            lax.bitcast_convert_type(part, jnp.uint16), lax.bitcast_convert_type(part, jnp.float32),
        )  # fmt: skip

    words = RANDOM.integers(0, 2**30, size=12, dtype=np.uint32)
    assert_matches_jax(lambda x: reinterpret(x[start : start + 8]), words)
    assert_matches_jax(lambda x, i: reinterpret(lax.dynamic_slice(x, (i,), (8,))), words, start)
    assert_matches_jax(lambda x: reinterpret(x.reshape(4, 3)[:, :2].reshape(8)), words)


def test_uniform_generator():
    """The numbers of ``rng_uniform`` are unspecified, only their range is known."""
    for dtype in (jnp.float64, jnp.float32, jnp.int64, jnp.uint32):
        generate = jit(lambda: lax.rng_uniform(dtype(20), dtype(50), (1000,)))
        samples = np.asarray(generate())
        assert samples.dtype == dtype
        assert 20 <= samples.min() < 21 and 49 <= samples.max() < 50
        assert abs(samples.mean() - 35) < 2
        assert not np.array_equal(samples, generate())


def test_sparse_matrices():
    dense = np.where(RANDOM.uniform(size=(6, 5)) < 0.4, RANDOM.normal(size=(6, 5)), 0.0)
    bcoo, bcsr = sparse.BCOO.fromdense(dense), sparse.BCSR.fromdense(dense)
    vector, matrix = RANDOM.normal(size=5), RANDOM.normal(size=(5, 3))

    def program(bcoo, bcsr, vector, matrix):
        return (
            bcoo @ vector, bcoo @ matrix, bcsr @ vector, bcsr @ matrix, bcoo.T @ (bcoo @ vector), bcoo.todense(), bcsr.todense(),
            (2 * bcoo).sum_duplicates(nse=30).todense(), (bcoo + bcoo).todense(), bcoo.sort_indices().data, bcoo.sum(0).todense(),
            sparse.BCOO.fromdense(matrix, nse=15) .todense(), (bcoo @ bcoo.T).todense(),
        )  # fmt: skip

    assert_matches_jax(program, bcoo, bcsr, vector, matrix)
    assert_matches_jax(sparse.sparsify(jax.grad(lambda m, v: jnp.sum((m @ v) ** 2), argnums=1)), bcoo, vector)


def test_collectives_on_one_device():
    axis_types = (jax.sharding.AxisType.Auto,)
    mesh = jax.make_mesh((1,), ("devices",), devices=jax.devices("cpu")[:1], axis_types=axis_types)
    partition = jax.sharding.PartitionSpec("devices")
    sharding = jax.sharding.NamedSharding(mesh, partition)

    @functools.partial(jax.shard_map, mesh=mesh, in_specs=partition, out_specs=partition)
    def program(x):
        total = lax.psum(x, "devices") + lax.pmean(x, "devices") + lax.pmax(x, "devices") * lax.pmin(x, "devices")
        exchanged = lax.all_to_all(x[None], "devices", 0, 0)[0] + lax.ppermute(x, "devices", [(0, 0)])
        gathered = lax.all_gather(x, "devices").sum(0) + lax.psum_scatter(x, "devices", tiled=True)
        nothing = lax.ppermute(x, "devices", [])
        return total + exchanged + gathered + nothing + lax.axis_index("devices")

    assert_matches_jax(program, REAL)
    assert_matches_jax(lambda x: lax.with_sharding_constraint(x + 1, sharding) * 2, jax.device_put(REAL, sharding))


def test_collectives_of_vmap():
    assert_matches_jax(jax.vmap(lambda x: x - lax.pmean(x, "batch") + lax.axis_index("batch"), axis_name="batch"), REAL)


def test_low_level_linear_algebra():
    matrix = REAL.T @ REAL + np.eye(4)

    def program(matrix, vector):
        factor = jnp.linalg.cholesky(matrix, upper=True)
        lu, pivots, permutation = lax.linalg.lu(matrix)
        return (
            jnp.abs(lax.linalg.cholesky_update(factor, vector)), lax.linalg.symmetric_product(matrix[:, :2], matrix),
            lu, permutation, lax.linalg.lu_pivots_to_permutation(pivots, 4), lax.linalg.triangular_solve(factor, matrix, left_side=True),
            jnp.abs(lax.linalg.qdwh(matrix)[0]), jnp.linalg.eigh(matrix)[0],
        )  # fmt: skip

    assert_matches_jax(program, matrix, REAL[0], tolerance=1e-8)


def test_attention_and_losses():
    query = RANDOM.normal(size=(2, 5, 2, 4))

    def program(query):
        logits = query.reshape(4, 20)
        return (
            jax.nn.dot_product_attention(query, query, query, is_causal=True), jax.nn.softmax(logits), jax.nn.log_softmax(logits), jax.nn.gelu(logits), jax.nn.selu(logits),
            jax.nn.one_hot(jnp.arange(3), 4), jax.nn.standardize(logits), jax.nn.relu6(logits), jax.nn.silu(logits), jax.nn.logsumexp(logits, 1),
        )  # fmt: skip

    assert_matches_jax(program, query, tolerance=1e-6)  # the attention weights have single precision
