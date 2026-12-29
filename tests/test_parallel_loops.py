"""Loops whose iterations or batches several threads work on at the same time."""

import re
import threading

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest
from comparison import assert_matches_jax, compile_only, interceptor, jit, optimized_code
from comparison import compare_repeatedly as check
from jax import lax

from jax_llvm.compiler import batch_splitting, parallel

pytestmark = pytest.mark.usefixtures("parallelize_all")
RANDOM = np.random.default_rng(0)
X, Y = RANDOM.normal(size=(2, 100))
ROWS = RANDOM.normal(size=(100, 7))
SQUARE = RANDOM.normal(size=(37, 37))
SEQUENTIAL = "one iteration after the other"


def smooth(x):
    return jnp.sin(x) * 2 + x**2


def repeat(count, body, start):
    return lax.fori_loop(0, count, body, start)


# -- independent iterations ---------------------------------------------------------------------

INDEPENDENT = {
    # lax.map and lax.scan
    "map": (lambda x: lax.map(smooth, x), X),
    "map over rows": (lambda x: lax.map(lambda row: jnp.cumsum(row) / (1 + jnp.sum(row**2)), x), ROWS),
    "map over several arrays": (lambda x, y: lax.map(lambda s: (s[0] + jnp.sum(s[1]), s[1] * 2, s[0] > 0), (x, y)), X, ROWS),
    "map with shared values": (lambda x, y: lax.map(lambda row: jnp.dot(y[:7], row) + jnp.max(y), x), ROWS, X),
    "map in batches": (lambda x: lax.map(smooth, x, batch_size=8), X),
    "map with two iterations": (lambda x: lax.map(smooth, x), X[:2]),
    "map with three iterations": (lambda x: lax.map(smooth, x), X[:3]),
    "map within map": (lambda x: lax.map(lambda row: lax.map(smooth, row), x), ROWS),
    "map of sequential loops": (lambda x: lax.map(lambda v: repeat(20, lambda i, y: jnp.sin(y) + i * v, v), x), X),
    "map of solves": (lambda x: lax.map(lambda v: jnp.linalg.solve(jnp.eye(5) * 3 + v / 9, jnp.arange(5.0)), x), X),
    "map of sorts": (lambda x: lax.map(lambda row: (jnp.sort(row), jnp.argsort(row)), x), ROWS),
    "map of branches": (lambda x: lax.map(lambda v: lax.cond(v > 0, jnp.sin, lambda y: y * 3, v), x), X),
    "map with random numbers": (
        lambda seed: lax.map(lambda i: jax.random.normal(jax.random.fold_in(jax.random.key(seed), i), (3,)), jnp.arange(50)),
        3,
    ),
    "gradient of map": (jax.grad(lambda x: jnp.sum(lax.map(smooth, x) ** 2)), X),
    "gradient of shared values": (
        jax.grad(lambda y, x: jnp.sum(lax.map(lambda row: jnp.sum(jnp.sin(row * y)), x) ** 2)), X[:7], ROWS,
    ),
    "reversed scan": (lambda x: lax.scan(lambda c, v: (c, smooth(v)), None, x, reverse=True)[1], X),
    "scan with sum": (lambda x: lax.scan(lambda c, v: (c + v, smooth(v)), 0.5, x), X),
    "result of last iteration": (lambda x: lax.scan(lambda c, v: (smooth(v), None), 0.0, x)[0], X),
    "array of last iteration": (lambda x: lax.scan(lambda c, row: (row * 2, row + 1), x[0], x), ROWS),
    "scan over range": (lambda x: lax.scan(lambda a, i: (a.at[i].set(a[i] * 3), None), x, jnp.arange(5, 95, 3))[0], X),
    "scan over falling range": (
        lambda x: lax.scan(lambda a, i: (a.at[i].set(a[i] * 3), None), x, jnp.arange(99, 0, -2))[0], X,
    ),
    "scan over constant indices": (
        lambda x: lax.scan(lambda a, i: (a.at[i].set(a[i] * 3), None), x, np.arange(100)[::-1])[0], X,
    ),
    # updates of arrays
    "all elements": (lambda x: repeat(100, lambda i, a: a.at[i].set(smooth(x[i])), jnp.zeros(100)), X),
    "own row": (lambda x: repeat(100, lambda i, a: a.at[i].set(smooth(a[i])), x), ROWS),
    "own row twice": (lambda x: repeat(100, lambda i, a: a.at[i].set(smooth(a[i])).at[i].add(1.0), x), ROWS),
    "own column": (lambda x: repeat(7, lambda i, a: a.at[:, i].set(smooth(a[:, i])), x), ROWS),
    "add to row": (lambda x: repeat(100, lambda i, a: a.at[i].add(smooth(x[i])), x), ROWS),
    "multiply row": (lambda x: repeat(100, lambda i, a: a.at[i].multiply(i), x), ROWS),
    "negative index": (lambda x: repeat(100, lambda i, a: a.at[-i - 1].set(2 * a[-i - 1]), x), X),
    "remainder of negative index": (lambda x: repeat(99, lambda i, a: a.at[(-i - 1) % 100].set(x[i]), x), X),
    "reversed index": (lambda x: repeat(100, lambda i, a: a.at[99 - i].set(x[i]), x), X),
    "interior": (lambda x: lax.fori_loop(1, 99, lambda i, b: b.at[i].set(x[i - 1] + x[i + 1]), x), X),
    "every other element": (
        lambda x: lax.fori_loop(1, 50, lambda i, b: b.at[2 * i - 1].set((b[2 * i - 2] + b[2 * i]) / 2), x), X,
    ),
    "diagonal": (lambda x: repeat(37, lambda i, a: a.at[i, i].set(i), x), SQUARE),
    "one element per row": (lambda x: repeat(37, lambda i, a: a.at[i, (i * i) % 5].add(i), x), SQUARE),
    "nested loops": (
        lambda x: repeat(37, lambda i, a: repeat(36, lambda j, a: a.at[i, j + 1].add(a[i, j] * 0.5), a), x), SQUARE,
    ),
    "triangle": (lambda x: repeat(37, lambda i, a: lax.fori_loop(0, i, lambda j, a: a.at[i, j].set(0.0), a), x), SQUARE),
    "computed index": (lambda x: repeat(10, lambda i, a: repeat(10, lambda j, a: a.at[10 * i + j].set(i * j), a), x), X),
    "blocks": (lambda x: repeat(20, lambda i, a: lax.dynamic_update_slice(a, x[i] * jnp.ones(5), (5 * i,)), x), X),
    "conditional update": (
        lambda x: repeat(100, lambda i, a: lax.cond(x[i] > 0, lambda a: a.at[i].set(0.0), lambda a: a, a), x), X,
    ),
    "different updates": (
        lambda x: repeat(
            100, lambda i, a: lax.cond(x[i, 0] > 0, lambda a: a.at[i].set(0), lambda a: a.at[i, 2].add(1), a), x
        ),
        ROWS,
    ),
    # reductions
    "sum": (lambda x: repeat(100, lambda i, s: s + smooth(x[i]), x[3]), X),
    "difference": (lambda x: repeat(100, lambda i, s: s - smooth(x[i]), 1.0), X),
    "sums and maximum": (
        lambda x: repeat(100, lambda i, s: (s[0] + x[i], jnp.maximum(s[1], x[i]), s[2] + i), (0.0, -jnp.inf, 0)), X,
    ),
    "minimum and product": (
        lambda x: repeat(100, lambda i, s: (jnp.minimum(s[0], x[i]), s[1] * (1 + x[i] / 10)), (9.0, 2.0)), X,
    ),
    "any and all": (lambda x: repeat(100, lambda i, s: (s[0] | (x[i] > 2), s[1] & (x[i] > -9)), (False, True)), X),
    "exclusive or": (lambda x: repeat(100, lambda i, s: s ^ (i * 7919), x), 5),
    "sum of rows": (lambda x: repeat(100, lambda i, s: s + x[i] * i, jnp.ones(7)), ROWS),
    "sum of long rows": (lambda x: repeat(40, lambda i, s: s + jnp.sin(x * i), jnp.ones(3000)), np.linspace(0, 1, 3000)),
    "histogram": (lambda x: repeat(100, lambda i, s: s.at[jnp.int32(jnp.abs(x[i]) * 5)].add(1), jnp.zeros(30, int)), X),
    "conditional sum": (lambda x: repeat(100, lambda i, s: jnp.where(x[i] > 0, s + x[i], s), 0.0), X),
    "sum in branches": (
        lambda x: repeat(100, lambda i, s: lax.cond(x[i] > 0, lambda s: s + x[i], lambda s: s - 1, s), 0.0), X,
    ),
    "nested sum": (lambda x: repeat(100, lambda i, s: repeat(7, lambda j, s: s + x[i, j] * j, s), 0.0), ROWS),
    "float32 sum": (lambda x: repeat(100, lambda i, s: s + x[i], jnp.float32(0)), X.astype(np.float32)),
    "complex sum": (lambda x: repeat(100, lambda i, s: s + x[i] ** 2, 0j), X + 1j * Y),
    "additional counter": (lambda x, k: repeat(100, lambda i, s: (s[0] - 2, s[1] + x[s[0] % 100]), (k, 0.0)), X, 1000),
}  # fmt: skip

DEPENDENT = {
    "cumulative sum": (lambda x: lax.scan(lambda c, v: (c + v, c + v), 0.0, x), X),
    "recurrence": (lambda x: lax.scan(lambda c, v: (0.5 * c + v, None), 0.0, x)[0], X),
    "logistic map": (lambda x: repeat(100, lambda i, s: 3.7 * s * (1 - s), x), 0.3),
    "running mean": (lambda x: repeat(100, lambda i, s: s + (x[i] - s) / (i + 1), 0.0), X),
    "reversed difference": (lambda x: repeat(100, lambda i, s: smooth(x[i]) - s, 1.0), X),
    "sum used elsewhere": (lambda x: repeat(100, lambda i, s: (s[0] + x[i], s[1].at[i].set(s[0])), (0.0, x)), X),
    "Gauss-Seidel": (lambda x: lax.fori_loop(1, 99, lambda i, b: b.at[i].set(b[i - 1] + b[i + 1]), x), X),
    "shift": (lambda x: repeat(99, lambda i, b: b.at[i].set(b[i + 1] * 2), x), X),
    "same element": (lambda x: repeat(100, lambda i, a: a.at[3].set(x[i] + a[3]), x), X),
    "transposition": (lambda x: repeat(37, lambda i, a: a.at[i].set(a[:, i]), x), SQUARE),
    "overlapping blocks": (lambda x: repeat(20, lambda i, a: lax.dynamic_update_slice(a, i * jnp.ones(5), (4 * i,)), x), X),
    "table of indices": (
        lambda x: lax.scan(lambda a, i: (a.at[i].set(a[i] * 3), None), x, np.arange(100) * 3 % 100)[0], X,
    ),
    "unknown indices": (
        lambda x, indices: lax.scan(lambda a, i: (a.at[i].set(a[i] * 3), None), x, indices)[0], X, np.arange(100) % 7,
    ),
    "ignored updates": (lambda x: repeat(120, lambda i, a: a.at[i].set(1.0 * i), x), X),
    "limited indices": (lambda x: repeat(120, lambda i, a: lax.dynamic_update_index_in_dim(a, 1.0 * i, i, 0), x), X),
    "histogram that is read": (lambda x: repeat(100, lambda i, s: s.at[i % 7].add(x[i] * s[i % 3]), jnp.ones(7)), X),
    "exchanged arrays": (lambda x, y: repeat(101, lambda i, s: (s[1], s[0]), (x, y)), X, Y),
    # possible in principle, but an iteration needs the old and the new elements of an array
    "exchanged elements": (
        lambda x, y: repeat(100, lambda i, s: (s[0].at[i].set(s[1][i]), s[1].at[i].set(s[0][i])), (x, y)), X, Y,
    ),
    "old elements": (lambda x: repeat(100, lambda i, a: (b := a.at[i].set(3.0)).at[i].add(a[i] * b[i]), x), X),
}  # fmt: skip


@pytest.fixture
def without_batches(monkeypatch):
    monkeypatch.setattr(batch_splitting.BatchSplitter, "plans", lambda *arguments: [])


@pytest.mark.structure
@pytest.mark.parametrize("name", INDEPENDENT)
def test_independent_iterations(name, without_batches):
    assert "independent iterations" in check(*INDEPENDENT[name])[0]


@pytest.mark.parametrize("name", DEPENDENT)
def test_dependent_iterations(name, without_batches):
    assert set(check(*DEPENDENT[name])) == {SEQUENTIAL}


@pytest.mark.parametrize("name", [*INDEPENDENT, *DEPENDENT])
def test_any_strategy(name):
    """Some of the loops can also be split along a dimension of the arrays."""
    check(*(INDEPENDENT | DEPENDENT)[name])


@pytest.mark.structure
def test_time_loop_around_independent_iterations():
    def step(_, y):
        return repeat(100, lambda i, a: a.at[i].set(0.5 * y[i] + 0.1 * y[(i + 1) % 100]), y)

    outer, inner = check(lambda x: repeat(9, step, x), X)
    assert outer == SEQUENTIAL and "independent iterations" in inner


@pytest.mark.structure
def test_inner_loops_use_the_number_of_the_enclosing_part():
    def program(x, count):
        """One of two threads stores one of the two columns, for which it can start further threads."""
        return lax.while_loop(
            lambda s: s[0] < count, lambda s: (s[0] + 1, s[1].at[s[0]].set(x)), (0, jnp.zeros((7, 2)))
        )

    assert "batch of 2 in 2 parallel parts" in check(program, X[:2], 3)[0]


@pytest.mark.structure
def test_loops_within_parallel_iterations_are_vectorized(pytestconfig):
    """LLVM has to know that the numbers of iterations are valid indices, although they depend on the chunk."""

    def outer_products(x):
        row = lambda i, y: lax.fori_loop(0, x.size, lambda j, y: y.at[i, j].set(x[i] * x[j]), y)
        return lax.fori_loop(0, x.size, row, jnp.zeros((x.size, x.size)))

    x = RANDOM.normal(size=200)
    assert "200 independent iterations" in check(outer_products, x)[0]
    if pytestconfig.getoption("--detect-races"):
        pytest.skip("loops with observed accesses are not vectorized")
    assert re.search(r"fmul .*<\d+ x double>", optimized_code(outer_products, x))


def test_loops_with_many_iterations():
    compiled = jit(lambda n: repeat(1_000_000, lambda i, s: s + 4 / (1 + ((i + 0.5) / n) ** 2) / n, 0.0))
    assert compiled(1e6) == pytest.approx(np.pi, abs=1e-12)


@pytest.mark.structure
def test_only_long_loops_are_distributed():
    with interceptor.override(thread_start_time=4):
        assert check(lambda x: lax.map(smooth, x), X) == [SEQUENTIAL]
        assert "independent iterations" in check(lambda x: lax.map(smooth, x), np.linspace(0, 1, 100_000))[0]


@pytest.mark.structure
def test_sequential_execution():
    def program(x):
        return lax.map(smooth, x), jax.vmap(newton)(jnp.abs(x))

    with interceptor.override(num_threads=1):
        assert_matches_jax(program, X)
        compiled = compile_only(program, X)
    assert not any("jax_llvm_" in text for text in compiled.llvm_texts)
    assert all(loop.endswith(SEQUENTIAL) for loop in compiled.loops)


@pytest.mark.structure
def test_loops_are_reported_with_their_line():
    program = lambda x: lax.map(smooth, x)
    (loop,) = compile_only(program, X).loops
    assert loop.startswith(f"{__file__}:{program.__code__.co_firstlineno}: 100 independent iterations")


@pytest.mark.parametrize("file_name", [r"C:\code\AB.py", "/home/Zoë/program.py"])
def test_names_of_files_with_special_characters(file_name):
    names = {"lax": lax, "smooth": smooth}
    exec(compile("def program(x):\n    return lax.map(smooth, x)", file_name, "exec"), names)
    (loop,) = compile_only(names["program"], X).loops
    assert loop.startswith(f"{file_name}:2: ")


# -- batches --------------------------------------------------------------------------------------


def newton(x):
    return repeat(50, lambda i, y: y - (y * y - x) / (2 * y), x + 1.0)


def collatz(n):
    def step(state):
        number, count = state
        return jnp.where(number % 2 == 0, number // 2, 3 * number + 1), count + 1

    return lax.while_loop(lambda state: state[0] != 1, step, (n, 0))[1]


def decay(y, rate):
    return lax.while_loop(lambda s: jnp.linalg.norm(s[1]) > 1e-3, lambda s: (s[0] + 1, s[1] * (1 - rate / 10)), (0, y))


def sine_scan(x):
    return lax.scan(lambda c, t: (jnp.sin(c) + t, (c, c * 2)), x, jnp.linspace(0, 1, 60))


def nested(x):
    def outer(i, y):
        return lax.while_loop(lambda s: s[1] < 3 + i % 4, lambda s: (0.4 * jnp.cos(s[0]) * x, s[1] + 1), (y, 0))[0]

    return repeat(20, outer, x)


def random_walk(seed):
    def step(i, state):
        key, total = state
        key, own_key = jax.random.split(key)
        return key, total + jnp.sum(jax.random.normal(own_key, (3,)) ** 2)

    return repeat(20, step, (jax.random.key(seed), 0.0))[1]


def descent(x, y):
    return repeat(60, lambda i, w: w - 1e-4 * x.T @ (x @ w - y), jnp.zeros(4))


def normalized(x):
    def step(i, v):
        w = jnp.sin(v) + 0.1 * v
        return w / jnp.sqrt(jnp.sum(w * w))

    return repeat(60, step, x)


def van_der_pol(solver, controller, **options):
    def solve(y, stiffness):
        def field(t, y, args):
            return jnp.stack([y[1], stiffness * (1 - y[0] ** 2) * y[1] - y[0]])

        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(field), solver, 0.0, 3.0, 0.05, y, stepsize_controller=controller, **options
        )
        return solution.ys, solution.stats["num_steps"]

    return solve


def cube_root(a):
    return optx.root_find(lambda y, _: y**3 + y * a - 1, optx.Newton(rtol=1e-9, atol=1e-9), jnp.array(0.5)).value


ADAPTIVE = diffrax.PIDController(rtol=1e-6, atol=1e-6)
STARTS, STIFFNESS = RANDOM.uniform(0.5, 2, (70, 2)), RANDOM.uniform(1, 3, 70)
SAVED = diffrax.SaveAt(ts=np.linspace(0, 3, 20))


@jax.jit
def numbered(x):
    """A function that depends on the positions of the elements, and on sums of all elements."""
    return x * jnp.arange(10.0) + jnp.array([3.0, 1, 4, 1, 5, 9, 2, 6, 5, 3]) * jnp.mean(x) + jnp.linalg.norm(x)


def k_means(points, centers):
    """The threads exchange sums whose index depends on the data."""

    def step(_, centers):
        distances = jnp.sum((points[:, None] - centers) ** 2, -1)
        nearest = jnp.argmin(distances, 1)
        counts = jnp.bincount(nearest, length=len(centers))
        return jax.ops.segment_sum(points, nearest, len(centers)) / jnp.maximum(counts, 1)[:, None]

    return lax.fori_loop(0, 7, step, centers)


def equalized(x):
    """Histograms, and the largest element of every group."""

    def step(_, x):
        counts = jnp.zeros(16).at[jnp.clip(jnp.int32(4 * jnp.abs(x)), 0, 15)].add(1.0)
        largest = jax.ops.segment_max(x, jnp.arange(len(x)) % 5, 5)
        return jnp.sin(x) + counts[jnp.arange(len(x)) % 16] / len(x) + largest.sum() / 100

    return lax.fori_loop(0, 6, step, x)


def convolve(image, kernel):
    return lax.conv_general_dilated(image[None, None], kernel[None, None], (1, 1), "SAME")[0, 0]


BATCHES = {
    "scalars": (jax.vmap(newton), RANDOM.uniform(1, 9, 1000)),
    "more threads than elements": (jax.vmap(newton), RANDOM.uniform(1, 9, 3)),
    "own number of iterations": (jax.vmap(collatz), np.arange(1, 1000)),
    "two dimensions": (jax.vmap(jax.vmap(collatz)), np.arange(1, 1000).reshape(27, 37)),
    "condition with a norm": (jax.vmap(decay), RANDOM.uniform(1, 2, (300, 3)), RANDOM.uniform(1, 2, 300)),
    "shared parameter": (jax.vmap(decay, (0, None)), RANDOM.uniform(1, 2, (300, 3)), 1.3),
    "stacked results": (jax.vmap(sine_scan), RANDOM.normal(size=203)),
    "stacked by columns": (jax.vmap(sine_scan, out_axes=(0, 1)), RANDOM.normal(size=203)),
    "gradient": (jax.grad(lambda x: jnp.sum(jax.vmap(sine_scan)(x)[1][0] ** 2)), RANDOM.normal(size=203)),
    "nested": (jax.vmap(nested), RANDOM.normal(size=210)),
    "random numbers": (jax.vmap(random_walk), np.arange(77)),
    "transposed": (lambda x: repeat(30, lambda i, y: jnp.sin(y.T).T + y, x), RANDOM.normal(size=(240, 7))),
    "reshaped": (
        lambda x: repeat(30, lambda i, y: jnp.sin(y.reshape(40, 6)).reshape(240) + y, x), RANDOM.normal(size=240),
    ),
    "exchanged": (
        lambda x, y: repeat(31, lambda i, s: (s[1] * 0.5, s[0] + 1), (x, y)), *RANDOM.normal(size=(2, 1003)),
    ),
    # the threads have to exchange sums in every iteration
    "sums": (descent, RANDOM.normal(size=(4000, 4)), RANDOM.normal(size=4000)),
    "sums of an odd number of elements": (normalized, RANDOM.normal(size=5003)),
    "sums at positions that depend on the data": (k_means, RANDOM.normal(size=(1001, 3)), RANDOM.normal(size=(5, 3))),
    "histograms": (equalized, RANDOM.normal(size=1003)),
    "functions": (lambda x: repeat(31, lambda i, y: 0.1 * jnp.sin(numbered(y)), x), X[:10]),
    "convolutions": (
        lambda x, kernels: repeat(9, lambda i, y: 0.1 * jnp.sin(jax.vmap(convolve)(y, kernels)), x),
        RANDOM.normal(size=(10, 6, 5)), RANDOM.normal(size=(10, 3, 3)),
    ),
    # libraries
    "Tsit5": (jax.vmap(van_der_pol(diffrax.Tsit5(), ADAPTIVE)), STARTS, STIFFNESS),
    "Tsit5 with constant steps": (
        jax.vmap(van_der_pol(diffrax.Tsit5(), diffrax.ConstantStepSize())), STARTS, STIFFNESS,
    ),
    "Tsit5 at given times": (jax.vmap(van_der_pol(diffrax.Tsit5(), ADAPTIVE, saveat=SAVED)), STARTS, STIFFNESS),
    "Kvaerno5": (jax.vmap(van_der_pol(diffrax.Kvaerno5(), ADAPTIVE)), STARTS, STIFFNESS),
    "gradient of Tsit5": (
        jax.vmap(jax.grad(lambda *a: jnp.sum(van_der_pol(diffrax.Tsit5(), ADAPTIVE)(*a)[0] ** 2))), STARTS, STIFFNESS,
    ),
    "Optimistix": (jax.vmap(cube_root), RANDOM.uniform(1, 3, 90)),
}  # fmt: skip


@pytest.mark.parametrize("name", BATCHES)
def test_batches(name, request):
    loops = check(*BATCHES[name], tolerance=1e-7)
    assert any("batch of" in loop for loop in loops) or request.config.getoption("--batch-last")


@pytest.mark.structure
def test_parts_fit_into_the_cache():
    def part_count():
        loop, *_ = check(lambda x: repeat(50, lambda i, y: jnp.sin(y) + x, x), np.linspace(0, 1, 40_000))
        return int(loop.split()[-3])

    usual_count = part_count()
    with interceptor.override(tile_size=256):
        assert part_count() > 2 * usual_count


def test_random_numbers_for_a_whole_batch():
    """The parts of a batch must not generate the same numbers."""

    def program(key):
        def step(i, state):
            return state + jax.random.uniform(jax.random.fold_in(key, i), state.shape)

        return repeat(5, step, jnp.zeros(16))

    for implementation in ("rbg", "threefry2x32"):
        check(program, jax.random.key(0, impl=implementation))


def test_batches_that_meet_in_a_function():
    """The rows or the columns of the matrix can be split, but not both of them."""

    @jax.jit
    def kernel(x, y):
        return jnp.exp(-((x[:, None] - y[None, :]) ** 2))

    def program(x, y):
        return repeat(9, lambda i, s: (jnp.sin(kernel(*s) @ s[1]) / 12, jnp.cos(s[0] @ kernel(*s)) / 12), (x, y))

    check(program, X[:12], Y[:12])
    check(lambda x: repeat(9, lambda i, x: jnp.sin(jnp.sum(kernel(x, x), axis=0)) / 12, x), X[:12])


# -- callbacks ------------------------------------------------------------------------------------


def checked_sine(x):
    """Computed by Python code that refuses large numbers."""

    def compute(x):
        if np.any(x > 90):
            raise ValueError(f"too large: {x}")
        return np.sin(x)

    return jax.pure_callback(compute, jax.ShapeDtypeStruct(x.shape, x.dtype), x, vmap_method="sequential")


@pytest.mark.structure
def test_callbacks_from_several_threads():
    bad = X.copy()
    bad[33] = 95.0
    assert "independent iterations" in check(lambda x: lax.map(checked_sine, x), X)[0]
    compiled = jit(lambda x: lax.map(checked_sine, x))
    for _ in range(5):
        with pytest.raises(Exception, match="too large: 95.0"):
            compiled(bad)
        np.testing.assert_allclose(compiled(X), np.sin(X), rtol=1e-14)


def test_failed_callbacks_end_all_loops():
    def endless(x):
        return lax.while_loop(lambda s: s[0] < 1e9, lambda s: (checked_sine(s[1]), s[1] + 1), (x, x))[0]

    with pytest.raises(Exception, match="too large"):
        jit(lambda x: lax.map(endless, x))(X)


def test_failed_callbacks_only_affect_their_caller():
    compiled = jit(lambda x: jnp.sum(lax.map(checked_sine, x)))
    outcomes = []

    def call(number):
        for _ in range(10):
            if number % 2:
                with pytest.raises(Exception, match="too large"):
                    compiled(X + 100)
                outcomes.append(True)
            else:
                outcomes.append(abs(compiled(X + number) - np.sum(np.sin(X + number))) < 1e-10)

    callers = [threading.Thread(target=call, args=(number,)) for number in range(4)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    assert len(outcomes) == 40 and all(outcomes)


@pytest.mark.structure
def test_checks_of_libraries_do_not_prevent_parallel_execution():
    def solve(rate, max_steps=4096):
        term = diffrax.ODETerm(lambda t, y, args: -rate * y)
        solution = diffrax.diffeqsolve(
            term, diffrax.Tsit5(), 0.0, 1.0, 0.1, 1.0, stepsize_controller=ADAPTIVE, max_steps=max_steps
        )
        return solution.ys

    rates = np.linspace(0.1, 30, 40)
    assert "independent iterations" in check(lambda rates: lax.map(solve, rates), rates)[0]
    with pytest.raises(Exception, match="maximum number of solver steps"):
        jit(lambda rates: lax.map(lambda rate: solve(rate, 12), rates))(rates)
    limited = jit(lambda x: lax.map(lambda v: eqx.error_if(v * 2, v > 90, "above the limit"), x))
    np.testing.assert_allclose(limited(X), 2 * X)
    with pytest.raises(Exception, match="above the limit"):
        limited(X + 100)


def test_callbacks_with_effects_stay_in_order():
    received = []

    def body(x):
        jax.debug.callback(lambda value: received.append(float(value)), x)
        return x * 2

    compiled = jit(lambda x: lax.map(body, x))
    np.testing.assert_allclose(compiled(X), 2 * X)
    assert received == X.tolist()


def test_compiled_functions_in_callbacks():
    inner = jit(lambda v: jnp.sum(jnp.sin(v * jnp.arange(100.0))))

    def call(x):
        return jax.pure_callback(lambda v: np.asarray(inner(jnp.asarray(v))), jnp.float64(0), x)

    assert_matches_jax(lambda x: lax.map(call, x), X, tolerance=1e-9)


# -- memory -----------------------------------------------------------------------------------------


@pytest.mark.structure
def test_fewer_threads_if_memory_is_scarce(monkeypatch):
    def program(x):
        return lax.map(lambda v: jnp.sum(jnp.sort(v * jnp.arange(30_000.0) % 7)), x)

    def temporary_bytes():
        assert_matches_jax(program, X[:16])
        return compile_only(program, X[:16]).program.layout.temporary_bytes

    usual_size = temporary_bytes()
    monkeypatch.setattr(parallel.TEMPORARY_MEMORY_SHARE, "default", 1e-9)
    assert 3 * temporary_bytes() < usual_size
