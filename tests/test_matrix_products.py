"""Products of matrices with all kinds of shapes, types and layouts, and where their results are stored."""

import re

import comparison
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compare_repeatedly, compile_only, interceptor, optimized_code
from jax import lax

from jax_llvm.compiler import legalization
from jax_llvm.compiler.operations import linear_algebra, matrix_kernel

# Rows, inner dimension and columns
SHAPES = [
    *[(4, 1, 2), (5, 3, 3), (2, 9, 9), (9, 9, 2), (3, 40, 17), (7, 5, 9), (12, 12, 12), (16, 16, 16), (33, 8, 64)],
    *[(64, 8, 33), (100, 3, 21), (1, 20, 20), (20, 20, 1), (50, 50, 50)],
]
LAYOUTS = {
    "row by row": "ik,kj->ij",
    "left factor transposed": "ki,kj->ij",
    "right factor transposed": "ik,jk->ij",
    "both transposed": "ki,jk->ij",
    "result transposed": "ik,kj->ji",
    "batch": "bik,bkj->bij",
    "batch in the last dimension": "ikb,kjb->bij",
    "repeated left factor": "ik,bkj->bij",
}


def factors(subscripts, sizes, dtype):
    """Random arrays for ``einsum``; ``sizes`` maps each letter to the size of its dimension."""
    rng = np.random.default_rng(0)
    shapes = [[sizes[letter] for letter in term] for term in subscripts.split("->")[0].split(",")]
    arrays = [rng.normal(size=shape) for shape in shapes]
    if np.issubdtype(dtype, np.complexfloating):
        arrays = [array + 1j * rng.normal(size=array.shape) for array in arrays]
    if np.issubdtype(dtype, np.integer):
        arrays = [10 * array for array in arrays]
    return [jnp.asarray(array, dtype) for array in arrays]


@pytest.mark.parametrize("subscripts", LAYOUTS.values(), ids=LAYOUTS)
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_layouts(subscripts, dtype):
    for rows, inner, columns in SHAPES:
        arrays = factors(subscripts, {"i": rows, "k": inner, "j": columns, "b": 3}, dtype)
        assert_matches_jax(lambda a, b: jnp.einsum(subscripts, a, b), *arrays)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "int32", "int64", "complex64", "complex128"])
def test_types(dtype):
    for rows, inner, columns in SHAPES[:9]:
        arrays = factors("bik,bkj->bij", {"i": rows, "k": inner, "j": columns, "b": 2}, jnp.dtype(dtype))
        assert_matches_jax(lambda a, b: a @ b, *arrays)


@pytest.mark.parametrize("subscripts", ["abkl,klcd->abcd", "blka,ckld->bacd", "klab,cdlk->acbd"])
def test_several_dimensions(subscripts):
    """Rows, columns and the inner dimension of the matrices consist of several dimensions of the arrays."""
    sizes = {"a": 3, "b": 4, "c": 5, "d": 2, "k": 4, "l": 3}
    assert_matches_jax(lambda a, b: jnp.einsum(subscripts, a, b), *factors(subscripts, sizes, np.float64))


def test_computed_factors():
    a, b = factors("ik,kj->ij", {"i": 9, "k": 12, "j": 10}, np.float64)
    assert_matches_jax(lambda a, b: (jnp.sin(a) @ jnp.cos(b), (a + 1) @ b[:, ::-1], a[::2, :5] @ b[2:7]), a, b)
    assert_matches_jax(lambda a, b: (a @ jnp.ones_like(b), jnp.broadcast_to(a[0], a.shape) @ b, a @ a.T), a, b)


def test_registers_of_other_processors(other_processor):
    for sizes in [(2, 70, 3), (7, 5, 9), (16, 16, 16), (33, 8, 61)]:
        block = matrix_kernel.best_block_size(*sizes[::2], sizes[1], matrix_kernel.lane_count(8))
        assert block.rows <= sizes[0]
        assert block.columns <= sizes[2]
        assert block.register_count(matrix_kernel.MATRIX_PRODUCT) <= other_processor
        for dtype in (np.float64, np.float32):
            arrays = factors("ik,kj->ij", dict(zip("ikj", sizes)), dtype)
            assert_matches_jax(lambda a, b: a @ b, *arrays)


def test_enough_independent_sums(registers):
    """A processor can work on eight sums at the same time, so there should be as many of them if possible."""
    registers(32, 16)
    for rows, inner, columns in [(16, 16, 16), (24, 24, 24), (100, 3, 100), (4, 50, 8), (8, 50, 4), (30, 30, 30)]:
        block = matrix_kernel.best_block_size(rows, columns, inner, matrix_kernel.lane_count(8))
        assert block.sum_count >= 8
        assert columns - block.columns * (columns // block.columns) < block.columns


@pytest.mark.parametrize("subscripts", ["ik,kj->ij", "ki,kj->ij", "ik,jk->ij"])
def test_blocks_for_several_threads(parallelize_all, subscripts):
    """The last block of rows or columns may overlap with the one before."""
    for rows, inner, columns in [(61, 30, 9), (9, 30, 61), (13, 70, 13), (50, 4, 30), (30, 9, 200), (100, 20, 100)]:
        arrays = factors(subscripts, {"i": rows, "k": inner, "j": columns}, np.float64)
        compare_repeatedly(lambda a, b: jnp.einsum(subscripts, a, b), *arrays)


@pytest.mark.structure
def test_loops_of_the_kernel(registers):
    """If LLVM unrolled the innermost loop, a processor would not have enough registers."""
    registers(32, 16)
    a, b = factors("ik,kj->ij", {"i": 64, "k": 64, "j": 64}, np.float64)
    block = matrix_kernel.best_block_size(64, 64, 64, 4)
    with interceptor.override(num_threads=1):
        code = optimized_code(lambda a, b: a @ b, a, b)
    assert max(part.count("fmul contract <4 x double>") for part in code.split("\n\n")) == block.sum_count


@pytest.mark.structure
@pytest.mark.parametrize(
    "subscripts, sizes, thread_counts",
    [
        ("ik,kj->ij", (100, 100, 100), []),
        ("ik,kj->ij", (2000, 8, 2000), []),  # few steps
        ("ik,kj->ij", (1000, 150, 300), [1]),  # the smaller factor needs more than half of the second cache
        ("ki,kj->ij", (100, 300, 100), [1]),  # only a few elements of each cache line are needed at a time
        ("ik,kj->ij", (64, 512, 512), [1, 4]),  # the rows of the right factor compete for the same places in caches
        ("ik,kj->ij", (1000, 1000, 1000), [1, 4]),
    ],
)
def test_products_for_libraries(subscripts, sizes, thread_counts):
    """The kernel multiplies matrices unless it would have to load the same elements from memory again and again."""
    shapes = [[sizes["ikj".index(letter)] for letter in term] for term in subscripts.split("->")[0].split(",")]
    arrays = [jax.ShapeDtypeStruct(shape, np.float64) for shape in shapes]
    for thread_count in (1, 4):
        with interceptor.override(num_threads=thread_count):
            texts = compile_only(lambda a, b: jnp.einsum(subscripts, a, b), *arrays).llvm_texts
        assert any("dgemm" in text for text in texts) == (thread_count in thread_counts)


def test_rows_that_compete_for_the_cache():
    """If their distance is a multiple of a power of two, only a few rows can be in the first cache."""

    def largest_row_count(distance):
        return matrix_kernel._usable_places(matrix_kernel.FIRST_CACHE_BYTES.value, distance)

    assert [largest_row_count(distance) for distance in (4096, 8192, 12288)] == [8, 8, 8]
    assert largest_row_count(2048) == 16
    assert largest_row_count(4096 + 64) > 100
    a, b = factors("ik,kj->ij", {"i": 30, "k": 512, "j": 6}, np.float64)
    assert_matches_jax(lambda a, b: a @ b, a, b)


TRANSPOSED_PRODUCTS = {  # StableHLO contains the products and the transpositions; the number of the latter that remain
    "transposed": (lambda a, b: (a[0] @ b[0]).T, 0),
    "a batch": (lambda a, b: (a @ b).transpose(0, 2, 1), 0),
    "a batch that is moved": (lambda a, b: (a @ b).transpose(2, 0, 1), 1),
    "several rows and columns": (lambda a, b: jnp.tensordot(a, b, [[2], [1]]).transpose(2, 3, 0, 1), 0),
    "only some columns first": (lambda a, b: jnp.tensordot(a, b, [[2], [1]]).transpose(2, 0, 1, 3), 1),
    "also needed as it is": (lambda a, b: (lambda c: c.T @ c)(a[0] @ b[0]), 1),
}


@pytest.mark.parametrize("name", TRANSPOSED_PRODUCTS)
def test_transposed_products(name):
    """The factors are exchanged instead of the rows and columns of the result."""
    program, transposition_count = TRANSPOSED_PRODUCTS[name]
    a, b = factors("bik,bkj->bij", {"b": 3, "i": 6, "k": 12, "j": 10}, np.float64)
    assert_matches_jax(program, a, b)
    module = jax.jit(program).lower(a, b).compiler_ir("stablehlo")
    assert "stablehlo.transpose" in str(module)
    legalization.exchange_transposed_factors(module)
    assert str(module).count("stablehlo.transpose") == transposition_count


def test_transposed_right_factors():
    """The kernel copies the right factor, or both the left one and the result, or it uses another method."""
    for rows, inner, columns in [(8, 100, 40), (40, 100, 8), (3, 60, 90), (90, 60, 3), (5, 5, 50), (200, 6, 6)]:
        for subscripts in ("ik,jk->ij", "ki,jk->ij"):
            a, b = factors(subscripts, {"i": rows, "k": inner, "j": columns}, np.float64)
            assert_matches_jax(lambda a, b: jnp.tanh(jnp.einsum(subscripts, a, b)), a, b)


def estimated_time(subscripts, rows, inner, columns, count=1):
    sizes, terms = {"b": count, "i": rows, "k": inner, "j": columns}, subscripts.split(",")
    arrays = [jax.ShapeDtypeStruct([sizes[letter] for letter in term], np.float64) for term in terms]
    numbers = [[[term.index(letter)] for term in terms] for letter in "kb"]
    module = jax.jit(lambda a, b: lax.dot_general(a, b, numbers)).lower(*arrays).compiler_ir("stablehlo")
    (function,) = module.body.operations
    return linear_algebra._product_time(next(iter(function.regions[0].blocks[0].operations)))


def test_estimated_times(registers):
    """The estimates must not favor small pieces of a large product, which would require additional work."""
    registers(32, 16)
    pieces, whole = 10 * estimated_time("bik,bkj", 40, 400, 400), estimated_time("bik,bkj", 400, 400, 400)
    assert whole <= pieces < 1.5 * whole
    assert estimated_time("bik,bkj", 16, 16, 16, 10) == pytest.approx(10 * estimated_time("bik,bkj", 16, 16, 16))
    assert estimated_time("bik,bkj", 1, 100, 100) == pytest.approx(estimated_time("bik,bkj", 100, 100, 1))
    assert estimated_time("bik,bkj", 32, 32, 32) < estimated_time("bik,bjk", 32, 32, 32)  # needs copies


@pytest.mark.structure
def test_loops_with_products(registers):
    """Tiles contain enough rows, and a small batch is stored last, so that the matrix need not be rearranged."""
    registers(32, 16)

    def loops(step, unit_count, size):
        with interceptor.override(num_threads=1):
            arrays = jnp.ones((unit_count, size)), jnp.ones((size, size))
            compiled = compile_only(lambda x, y: lax.fori_loop(0, 9, lambda _, x: step(x, y), x), *arrays)
        return "\n".join(compiled.loops)

    (tile_count,) = re.findall(r"batch of 2000 in (\d+) tiles", loops(lambda x, y: jnp.tanh(x @ y), 2000, 64))
    assert 2 <= int(tile_count) <= 2000 // matrix_kernel.LARGEST_ROW_COUNT.value
    layer = jax.vmap(lambda x, y: jnp.tanh(y @ x), (0, None))
    assert "batch of 16, stored as the last dimension" in loops(layer, 16, 32)


PROGRAMS_WITH_LARGE_RESULTS = {
    "matrix product": lambda x: x @ x,
    "small products": lambda x: jnp.einsum("abc,acd->abd", x.reshape(-1, 20, 20), x.reshape(-1, 20, 20)),
    "sorting": lambda x: jnp.sort(x.ravel()),  # merges need as much temporary memory as the result
    "cumulative sums": lambda x: jnp.cumsum(x, axis=0),
    "joined arrays": lambda x: jnp.concatenate([x, 2 * x[::-1]]),
    "updates": lambda x: jnp.zeros_like(x).at[5:9].add(x[:4]).at[:, 3].set(1).at[x[:, 0].astype(int) % 7].add(2.0),
    "a matrix and its square": lambda x: (x @ x, jnp.sin(x)),
}


@pytest.mark.structure
@pytest.mark.parametrize("name", PROGRAMS_WITH_LARGE_RESULTS)
def test_results_need_no_temporary_memory(name):
    x = np.random.default_rng(0).normal(size=(400, 400))
    program = PROGRAMS_WITH_LARGE_RESULTS[name]
    limit = (1 if name == "sorting" else 0.6) * x.nbytes
    assert comparison.surroundings or compile_only(program, x).program.layout.temporary_bytes <= limit
    assert_matches_jax(program, x)


def test_results_that_share_memory():
    """Only one of several results can be computed in the memory of its output."""
    x = np.random.default_rng(0).normal(size=(60, 60))

    def same_value(x):
        y = x @ x
        return y, y, y.T, y[::-1], y.reshape(-1)

    def chain(x):
        y = x @ x
        z = y @ x
        return z, y + z, z @ y, jnp.sort(z), z.sum()

    assert_matches_jax(same_value, x)
    assert_matches_jax(chain, x)
    assert_matches_jax(lambda x: (x, x.T @ x, x), x)
