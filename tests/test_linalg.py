"""jax.numpy.linalg and jax.lax.linalg, with single matrices and batches."""

import functools
import itertools
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import jaxlib
import numpy as np
import pytest
from comparison import (
    assert_matches_jax,
    assert_trees_match,
    compare_repeatedly,
    compile_only,
    interceptor,
    jit,
    jit_with_xla,
)
from jax import export, lax
from jax._src.lax import linalg as lax_linalg

from jax_llvm.compiler.operations import lapack, matrix_kernel

RANDOM = np.random.default_rng(2)
DTYPES = [np.float64, np.float32, np.complex128, np.complex64]


def matrices(shape, dtype):
    values = RANDOM.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        values = values + 1j * RANDOM.normal(size=shape)
    return values.astype(dtype)


def tolerance(dtype):
    return 1e-3 if np.finfo(dtype).bits == 32 else 1e-8


def positive_definite(a):
    return a @ jnp.conj(a.swapaxes(-1, -2)) + 5 * jnp.eye(a.shape[-1], dtype=a.dtype)


# Factors are unique only up to signs or phases, so products are compared.
FUNCTIONS = {
    "cholesky": lambda a: (jnp.linalg.cholesky(positive_definite(a)), jnp.linalg.cholesky(positive_definite(a), upper=True)),
    "lu": jnp.vectorize(jsl.lu, signature="(n,n)->(n,n),(n,n),(n,n)"),
    "solve": lambda a: (jnp.linalg.solve(a, a[..., :2] + 1), jnp.linalg.inv(a), jnp.linalg.det(a), jnp.linalg.slogdet(a)),
    "qr": lambda a: jnp.linalg.qr(a),
    "qr_complete": lambda a: jnp.linalg.qr(a[..., :3], mode="complete")[1],
    "eigh": lambda a: jnp.linalg.eigvalsh(positive_definite(a)),
    "eigh_vectors": lambda a: (lambda w, v: (w, (v * w[..., None, :]) @ jnp.conj(v.swapaxes(-1, -2))))(*jnp.linalg.eigh(positive_definite(a))),
    "svd": lambda a: (lambda u, s, v: (s, (u * s[..., None, :]) @ v))(*jnp.linalg.svd(a[..., :4], full_matrices=False)),
    "svd_full": lambda a: (jnp.linalg.svd(a, compute_uv=False), jnp.abs(jnp.linalg.svd(a[..., :3])[2])),
    "pinv": lambda a: (jnp.linalg.pinv(a[..., :3]), jnp.linalg.matrix_rank(a), jnp.linalg.cond(a), jnp.linalg.norm(a, axis=(-2, -1), ord=2)),
    "norms": lambda a: (jnp.linalg.norm(a), jnp.linalg.norm(a, axis=-1), jnp.linalg.norm(a, axis=-1, ord=1), jnp.linalg.norm(a, axis=-1, ord=jnp.inf)),
    "matrix_power": lambda a: (jnp.linalg.matrix_power(a, 3), jnp.linalg.matrix_power(a, -2)),
    "eigenvalues": lambda a: jnp.sort_complex(jnp.linalg.eigvals(a)),
    "eigenvectors": lambda a: (lambda w, v: jnp.abs(a @ v - v * w[..., None, :]) < 1e-3)(*jnp.linalg.eig(a)),
}  # fmt: skip


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_decompositions(name, dtype):
    assert_matches_jax(FUNCTIONS[name], matrices((5, 5), dtype), tolerance=tolerance(dtype))
    assert_matches_jax(FUNCTIONS[name], matrices((2, 3, 5, 5), dtype), tolerance=tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_triangular_solve(dtype):
    a, b = matrices((4, 4), dtype) + 4 * np.eye(4, dtype=dtype), matrices((4, 3), dtype)

    def solve(a, b):
        return [
            jsl.solve_triangular(a, b, lower=lower, trans=trans, unit_diagonal=unit)
            for lower in (True, False)
            for trans in (0, 1, 2)
            for unit in (True, False)
        ] + [lax.linalg.triangular_solve(a, b.T, left_side=False), jsl.solve_triangular(a, b[:, 0])]

    assert_matches_jax(solve, a, b, tolerance=tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_scipy_linalg(dtype):
    def program(a):
        spd = positive_definite(a)
        factor = jsl.cho_factor(spd)
        return (
            jsl.cho_solve(factor, a), jsl.lu_solve(jsl.lu_factor(a), a[:, 0]), jsl.solve(spd, a[:, 1], assume_a="pos"), jsl.expm(a / 4),
            jnp.abs(jsl.hessenberg(a)), jsl.sqrtm(spd) @ jsl.sqrtm(spd), jsl.block_diag(a, a[:2]), jsl.toeplitz(a[0]),
        )  # fmt: skip

    assert_matches_jax(program, matrices((5, 5), dtype), tolerance=tolerance(dtype) * 10)


@pytest.mark.parametrize("dtype", DTYPES)
def test_schur(dtype):
    a = matrices((5, 5), dtype)

    def program(a):
        t, z = jsl.schur(a)
        return jnp.abs(z @ t @ jnp.conj(z.T)), jnp.abs(z @ jnp.conj(z.T))

    assert_matches_jax(program, a, tolerance=tolerance(dtype) * 10)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pivoted_qr_and_reflectors(dtype):
    def program(a):
        q, r, p = jsl.qr(a, pivoting=True)
        packed, taus = lax_linalg.geqrf(a)
        return q @ r, p, lax.linalg.householder_product(packed, taus), jnp.abs(r)

    assert_matches_jax(program, matrices((5, 5), dtype), tolerance=tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_orthogonal_multiplication(dtype):
    a, c = matrices((5, 3), dtype), matrices((5, 2), dtype)

    def program(a, c):
        packed, taus = lax_linalg.geqrf(a)
        return (
            lax.linalg.ormqr(packed, taus, c, left=True, transpose=True),
            lax.linalg.ormqr(packed, taus, c, left=True, transpose=False),
            lax.linalg.ormqr(packed, taus, jnp.conj(c.T), left=False, transpose=True),
        )

    assert_matches_jax(program, a, c, tolerance=tolerance(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_tridiagonal(dtype):
    def program(a):
        lower, diagonal, upper = a[:, 0].at[0].set(0), a[:, 1] + 6, a[:, 2].at[-1].set(0)
        return lax.linalg.tridiagonal_solve(lower, diagonal, upper, a), lax.linalg.tridiagonal(positive_definite(a))[
            1:3
        ]

    assert_matches_jax(program, matrices((5, 5), dtype), tolerance=tolerance(dtype))


def test_eigh_tridiagonal():
    def program(d, e):
        values, vectors = jsl.eigh_tridiagonal(d, e)
        return values, jsl.eigh_tridiagonal(d, e, eigvals_only=True), jnp.abs(vectors)

    assert_matches_jax(program, RANDOM.normal(size=8), RANDOM.normal(size=7), tolerance=1e-7)


def test_least_squares():
    assert_matches_jax(
        lambda a, b: jnp.linalg.lstsq(a, b), matrices((6, 3), float), matrices((6, 2), float), tolerance=1e-8
    )


def test_non_finite_input():
    a = np.full((3, 3), np.nan)
    assert_matches_jax(
        lambda a: (jnp.linalg.eigvals(a), jnp.linalg.cholesky(a), jnp.linalg.svd(a, compute_uv=False)), a
    )
    assert_matches_jax(lambda a: jnp.linalg.cholesky(a), -np.eye(3))
    assert_matches_jax(lambda a: jnp.linalg.inv(a), np.zeros((2, 2)))


def test_derivatives():
    a = matrices((4, 4), float)
    assert_matches_jax(jax.grad(lambda a: jnp.sum(jnp.linalg.inv(positive_definite(a)))), a, tolerance=1e-8)
    assert_matches_jax(jax.grad(lambda a: jnp.linalg.slogdet(a)[1]), a, tolerance=1e-8)
    assert_matches_jax(jax.grad(lambda a: jnp.sum(jnp.linalg.eigh(positive_definite(a))[0] ** 2)), a, tolerance=1e-8)


def test_large_systems():
    a = matrices((120, 120), float)
    assert_matches_jax(
        lambda a: (jnp.linalg.solve(a, a[:, 0]), jnp.linalg.eigvalsh(a + a.T), jnp.linalg.svd(a)[1]), a, tolerance=1e-7
    )


# -- large matrices, on which several threads work together ------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(96, 96), (250, 250), (300, 130), (120, 310), (2, 100, 130)], ids=str)
def test_divided_factorizations(shape, dtype):
    """The last blocks of columns are smaller than the others."""
    matrix = matrices(shape, dtype)
    programs = {"laswp": lax_linalg.lu, "larfb": reflections}
    if shape[-1] == shape[-2]:
        programs["potrf"] = FUNCTIONS["cholesky"]
    with interceptor.override(num_threads=4):
        for routine, program in programs.items():
            assert_matches_jax(program, matrix, tolerance=tolerance(dtype))
            assert any(routine in text for text in compile_only(program, matrix).llvm_texts)


@pytest.mark.parametrize("column", [0, 23, 24, 60, 109])
def test_failures_of_divided_factorizations(column):
    """The number of the first column that fails is reported."""
    matrix = matrices((110, 110), np.float64)
    definite = matrix @ matrix.T + 10 * np.eye(110)
    matrix[:, [column, -1]] = 0
    definite[[column, -1], [column, -1]] = -1
    with interceptor.override(num_threads=4):
        assert_matches_jax(functools.partial(factorize, "getrf"), matrix)
        for triangle in "LU":
            assert_matches_jax(functools.partial(factorize_definite, triangle), definite)


def test_simultaneous_factorizations():
    """Libraries must not confuse the calls of different threads."""
    matrix = matrices((300, 300), np.float64)
    definite = matrix @ matrix.T + 10 * np.eye(300)
    programs = [jit(jnp.linalg.cholesky), jit(lax_linalg.lu), jit(jnp.linalg.qr), jit(jnp.linalg.eigh)]
    expected = [program(definite) for program in programs]
    with ThreadPoolExecutor(4) as executor:
        for number, result in enumerate(executor.map(lambda number: programs[number % 4](definite), range(200))):
            assert_trees_match(result, expected[number % 4], tolerance=1e-7)


@pytest.mark.parametrize("size", [64, 129, 400])
def test_solutions_by_several_threads(size):
    """The threads divide factorizations, and the library itself divides large eigenproblems."""
    a = matrices((size, size), float) + 5 * np.sqrt(size) * np.eye(size)

    def program(a):
        symmetric = a @ a.T
        values, vectors = jnp.linalg.eigh(symmetric)
        q, r = jnp.linalg.qr(a)
        return (
            jnp.linalg.cholesky(symmetric),
            jnp.linalg.solve(a, a[::-1]),
            values,
            (vectors * values) @ vectors.T,
            q @ r,
        )

    expected = jit_with_xla(program)(a)
    for thread_count in (1, 4):
        with interceptor.override(num_threads=thread_count):
            compiled = jit(program)
            for _ in range(3):
                assert_trees_match(compiled(a), expected, tolerance=1e-7)
    with ThreadPoolExecutor(4) as executor:  # calls at the same time
        for result in executor.map(jit(program), [a] * 8):
            assert_trees_match(result, expected, tolerance=1e-7)
    batch = np.stack([a, a.T, 2 * a])
    assert_matches_jax(lambda batch: jax.lax.map(program, batch), batch, tolerance=1e-7)


def test_execution_by_one_thread():
    """Without parallel execution, not even the threads of the BLAS library do anything."""
    matrix = matrices((300, 300), np.float64)
    compiled = jit(lambda a: jnp.linalg.cholesky(a @ a.T + 300 * jnp.eye(300)))
    with interceptor.override(num_threads=1):
        compiled(matrix)
    time.sleep(0.5)  # until other threads have fallen asleep
    start, processor_start = time.perf_counter(), time.process_time()
    for _ in range(100):
        compiled(matrix).block_until_ready()
    assert time.process_time() - processor_start < 1.2 * (time.perf_counter() - start)


# -- code generated for small matrices ------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "rows, columns", [(1, 1), (2, 2), (3, 3), (4, 7), (7, 4), (8, 8), (13, 13), (32, 32), (33, 33)]
)
def test_factorizations_of_any_size(rows, columns, dtype):
    matrix = matrices((5, rows, columns), dtype)
    assert_matches_jax(lax_linalg.lu, matrix, tolerance=tolerance(dtype))
    if rows == columns:
        assert_matches_jax(FUNCTIONS["cholesky"], matrix, tolerance=tolerance(dtype))


def reflections(matrix):
    """What the routines for QR decompositions calculate."""
    packed, factors = lax_linalg.geqrf(matrix)
    vectors, bounded = packed[..., : factors.shape[-1]], jnp.arctan(jnp.abs(matrix)).astype(matrix.dtype)
    targets = bounded[..., :3] + 1, bounded[..., :2].mT - 1
    products = [
        lax_linalg.ormqr(vectors, factors, target, left=is_left, transpose=is_transposed)
        for (is_left, target), is_transposed in itertools.product(zip([True, False], targets), [True, False])
    ]
    return (
        packed,
        factors,
        lax_linalg.householder_product(vectors, factors[..., : max(1, factors.shape[-1] - 1)]),
        products,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "rows, columns", [(1, 1), (1, 3), (2, 2), (4, 2), (3, 7), (7, 7), (13, 4), (100, 3), (9, 30), (24, 24), (65, 65)]
)
def test_reflections_of_any_size(rows, columns, dtype):
    assert_matches_jax(reflections, matrices((3, rows, columns), dtype), tolerance=tolerance(dtype))


def unusual_columns(dtype):
    """The first columns of matrices for which the length of a vector is difficult to calculate, or irrelevant."""
    limits = np.finfo(dtype)
    small, large = float(limits.tiny), float(limits.max) / 100  # the inverse of which has to be a normal number, too
    return np.array(
        [
            [0, 0, 0], [-2, 0, 0], [3, 0, 0], [-0.0, 1, 0], [0, 0, -1], [1, np.sqrt(small) / 8, 0], [np.nan, 1, 2],
            [small, small, small], [1, small, 0], [large, 1, large], [-large, 0, 1], [0, large, small], [1, 2, np.nan],
        ],
        dtype,
    )  # fmt: skip


def with_unusual_columns(dtype):
    columns = unusual_columns(dtype)
    matrix = matrices((len(columns), 3, 3), dtype)
    matrix[:, :, 0] = columns
    if matrix.dtype.kind == "c":  # numbers whose real or imaginary part vanishes
        return np.concatenate([matrix, matrix * 1j])
    return matrix


@pytest.mark.parametrize("dtype", DTYPES)
def test_reflections_of_unusual_columns(dtype):
    """Signs and zeros are the same as those of LAPACK, and nothing overflows."""
    assert_matches_jax(reflections, with_unusual_columns(dtype), tolerance=tolerance(dtype))


def solutions(is_left, matrix, right_side):
    """For all combinations of the options.  The other triangle of the matrix, which must not be read, contains NaN."""
    results = []
    for lower, operation, has_unit_diagonal in itertools.product((True, False), "NTC", (True, False)):
        other_triangle = jnp.triu(jnp.ones(matrix.shape[-2:], bool), 0 if has_unit_diagonal else 1)
        coefficients = jnp.where(other_triangle if lower else other_triangle.T, jnp.nan, matrix)
        options = {"lower": lower, "transpose_a": operation != "N", "conjugate_a": operation == "C"}
        options |= {"left_side": is_left, "unit_diagonal": has_unit_diagonal}
        results.append(lax_linalg.triangular_solve(coefficients, right_side, **options))
        # The same matrix and right-hand sides, but stored in another order
        options["lower"] = not lower
        transposed = lax.optimization_barrier(coefficients.mT)
        results.append(lax_linalg.triangular_solve(transposed.mT, right_side, **options | {"lower": lower}))
    return results


def triangular_problem(batch, size, system_count, is_left, dtype):
    matrix = matrices((*batch, size, size), dtype) / size + 2 * np.eye(size, dtype=dtype)
    right_side = matrices((*batch, *((size, system_count) if is_left else (system_count, size))), dtype)
    return functools.partial(solutions, is_left), matrix, right_side


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size, system_count", [(1, 1), (1, 5), (3, 2), (6, 3), (7, 10), (13, 1), (16, 4), (21, 37)])
@pytest.mark.parametrize("is_left", [True, False])
def test_small_triangular_systems(is_left, size, system_count, dtype):
    problem = triangular_problem((3,), size, system_count, is_left, dtype)
    assert_matches_jax(*problem, tolerance=tolerance(dtype))


def test_reversed_matrices():
    """There are different functions for matrices whose elements have different distances in memory."""

    def program(lower, upper, right_side):
        matrices = lower, jnp.flip(upper)
        return [lax_linalg.triangular_solve(matrix, right_side, lower=True, left_side=True) for matrix in matrices]

    lower, upper = (np.tril(matrices((5, 5), np.float64)) + 4 * np.eye(5) for _ in range(2))
    assert_matches_jax(program, lower, upper.T, matrices((5, 2), np.float64))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("size, system_count", [(65, 1), (65, 3), (100, 11), (40, 300)])
@pytest.mark.parametrize("is_left", [True, False])
def test_large_triangular_systems(is_left, size, system_count, dtype, monkeypatch):
    """With both implementations: generated code, and the library."""
    problem = triangular_problem((2,), size, system_count, is_left, dtype)
    for is_generated in (True, False):
        monkeypatch.setattr(lapack, "suits_generated_code", lambda operation, choice=is_generated: choice)
        assert_matches_jax(*problem, tolerance=tolerance(dtype))


SYSTEMS_WITH_THE_SAME_MATRIX = {
    "triangular": lambda a, b: jsl.solve_triangular(a, b, lower=True),
    "rows": lambda a, b: lax.linalg.triangular_solve(a, b.T, left_side=False, lower=True).T,
    "vmap": lambda a, b: jax.vmap(lambda b: jsl.solve_triangular(a, b, lower=True), 1, 1)(b),
    "tridiagonal": lambda a, b: lax.linalg.tridiagonal_solve(a[1], 4 + a[2], a[3], b),
}


@pytest.mark.structure
@pytest.mark.parametrize("name", SYSTEMS_WITH_THE_SAME_MATRIX)
def test_threads_solve_different_systems(name):
    """A loop is executed for parts of the right-hand sides, because these are independent of each other."""

    def program(a, b):
        return lax.fori_loop(0, 100, lambda _, x: SYSTEMS_WITH_THE_SAME_MATRIX[name](a, jnp.tanh(x)), b)

    a, b = np.tril(matrices((30, 30), float)) / 30 + 2 * np.eye(30), matrices((30, 64), float)
    with interceptor.override(num_threads=4):
        loops = compare_repeatedly(program, a, b)
    assert any("batch of 64 in" in loop and "parallel parts" in loop for loop in loops), loops


# -- several matrices whose elements alternate in memory --------------------------------------


def factorize(name, matrix, is_stored_by_columns=True, **options):
    """Call a function of LAPACK, whose last result is the number of the first column that failed or zero."""
    jax.jit(jnp.linalg.inv).lower(np.eye(2))  # Before version 0.12.2, jaxlib does not load LAPACK earlier.
    *batch, rows, columns = matrix.shape
    pivots = [jax.ShapeDtypeStruct((*batch, min(rows, columns)), np.int32)] if name == "getrf" else []
    results = [jax.ShapeDtypeStruct(matrix.shape, matrix.dtype), *pivots, jax.ShapeDtypeStruct(batch, np.int32)]
    layout = [*range(matrix.ndim)]
    if is_stored_by_columns:
        layout[-2:] = reversed(layout[-2:])
    call = jax.ffi.ffi_call(
        f"lapack_{'s' if matrix.dtype == np.float32 else 'd'}{name}_ffi",
        results,
        input_layouts=[layout],
        output_layouts=[layout] + [None] * (len(results) - 1),
    )
    return call(matrix, **options)


def factorize_definite(triangle, matrix):
    """LAPACK does not define what remains of a matrix that is not positive definite."""
    factor, failed_column = factorize("potrf", matrix, uplo=np.uint8(ord(triangle)))
    return jnp.where(failed_column[..., None, None] == 0, factor, 0), failed_column


def with_failures(matrix):
    """Neighboring matrices fail in different columns, or not at all."""
    count, _, columns = matrix.shape
    matrix = matrix.copy()
    second_value = np.nan if jaxlib.version.__version_info__ >= (0, 12, 2) else 0  # before, it handled NaN differently
    for number in range(0, count, 3):
        matrix[number, :, number % columns] = [0, second_value][number % 2]
    return matrix


def compare_with_registers(solve, *arrays):
    """A batch of problems is solved with registers that contain numbers of several problems."""
    program = jax.jit(lambda *arrays: solve(*(array * 2 for array in arrays)))
    compare_repeatedly(program, *arrays, tolerance=tolerance(arrays[0].dtype))
    register = f"<{matrix_kernel.lane_count(arrays[0].itemsize)} x {'float' if arrays[0].itemsize == 4 else 'double'}>"
    assert any(f"load {register}" in text for text in compile_only(program, *arrays).llvm_texts)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rows, columns", [(1, 4), (2, 2), (3, 3), (3, 5), (6, 4), (8, 8), (16, 16)])
def test_factorizations_of_several_matrices(rows, columns, dtype, every_layout_changed):
    """The numbers of matrices are not multiples of the size of a register."""
    matrix = matrices((29, rows, columns), dtype)
    for problem in matrix, with_failures(matrix):
        compare_with_registers(functools.partial(factorize, "getrf"), problem)
    if rows == columns:
        definite = matrix @ matrix.mT + np.eye(rows, dtype=dtype)
        for problem, triangle in itertools.product((definite, with_failures(definite)), "LU"):
            compare_with_registers(functools.partial(factorize_definite, triangle), problem)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("rows, columns", [(1, 4), (2, 2), (3, 3), (3, 5), (20, 3), (8, 8)])
def test_reflections_of_several_matrices(rows, columns, dtype, every_layout_changed):
    compare_with_registers(reflections, matrices((29, rows, columns), dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_several_matrices_with_unusual_columns(dtype, every_layout_changed):
    """Neighboring matrices need different treatment."""
    matrix = with_unusual_columns(dtype) / 2
    compare_with_registers(reflections, np.concatenate([matrix, matrix[::-1]]))  # enough for registers of 64 bytes


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("size, system_count", [(1, 5), (2, 3), (3, 1), (5, 2), (8, 4), (4, 11), (16, 3)])
@pytest.mark.parametrize("is_left", [True, False])
def test_triangular_systems_of_several_matrices(is_left, size, system_count, dtype, every_layout_changed):
    compare_with_registers(*triangular_problem((21,), size, system_count, is_left, dtype))


@pytest.mark.parametrize("count", [1, 3, 9])
def test_registers_that_right_hand_sides_do_not_fill(count, every_layout_changed):
    """The last matrix of a batch is alone in its register, and has 37 right-hand sides."""
    assert_matches_jax(*triangular_problem((count,), 21, 37, True, np.float32), tolerance=1e-3)


@pytest.mark.parametrize("batch", [(144, 4), (40, 3), (3, 40)])
def test_batches_with_two_dimensions(batch, every_layout_changed):
    """Both dimensions are divided one after the other, but only one of them can be stored last."""

    def solve(matrices):
        inverses = jax.vmap(jnp.linalg.inv)(matrices + 5 * jnp.eye(2))
        return jnp.einsum("nij,njk->nik", inverses, matrices) * jnp.linalg.det(matrices)[:, None, None]

    assert_matches_jax(jax.vmap(solve), matrices((*batch, 2, 2), np.float64))


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("size, count", [(4, 1000), (8, 40), (8, 1000)])
def test_repeated_solutions_with_the_same_matrices(size, count, threads):
    """A loop solves the systems of one tile, whose matrices begin anywhere in an array with all of them."""
    batch = matrices((count, size, size), np.float64) + 4 * size * np.eye(size)

    def program(batch, vectors):
        return lax.fori_loop(0, 10, lambda _, x: jax.vmap(jnp.linalg.solve)(batch, x), vectors)

    with interceptor.override(num_threads=threads):
        assert_matches_jax(program, batch, matrices((count, size), np.float64))


@pytest.mark.parametrize("rows, columns", [(40, 4), (3, 50), (1, 200)])
def test_batches_of_long_matrices(rows, columns, every_layout_changed):
    """They are small enough to be stored in another way, but only for some solvers."""
    matrix = matrices((29, rows, columns), np.float64)
    compare_repeatedly(lambda a: lax_linalg.lu(a * 2), matrix, tolerance=1e-8)
    compare_with_registers(reflections, matrix)


def test_matrices_stored_by_rows():
    """LAPACK regards their elements as those of other matrices."""
    matrix = matrices((4, 3, 5), np.float64)
    assert_matches_jax(functools.partial(factorize, "getrf", is_stored_by_columns=False), matrix)


def test_registers_of_other_processors(other_processor, every_layout_changed):
    matrix = matrices((29, 5, 5), np.float64)
    compare_with_registers(functools.partial(factorize, "getrf"), matrix)
    compare_with_registers(*triangular_problem((29,), 5, 1, True, np.float64))


# -- programs from other places ------------------------------------------------------------


@pytest.mark.parametrize("name", ["cholesky", "lu", "solve", "qr", "eigh_vectors", "svd", "eigenvalues"])
def test_exported_programs(name):
    """If the size of the batch is variable, the calls of solvers do not contain it."""
    x = matrices((3, 4, 4), np.float64)
    variable = jax.ShapeDtypeStruct(export.symbolic_shape("batch, 4, 4"), x.dtype)
    assert_matches_jax(export.export(jax.jit(FUNCTIONS[name]))(variable).call, x)


@pytest.mark.parametrize("name", ["cholesky", "lu", "qr"])
def test_programs_for_several_platforms(name):
    """They call solvers that only exist on other platforms, but not on this one."""
    x = matrices((64, 5, 5), np.float64)
    exported = export.export(jax.jit(FUNCTIONS[name]), platforms=["cuda", "cpu"])(x)
    assert_matches_jax(exported.call, x)


def test_eigenvalues_of_empty_matrices():
    assert_matches_jax(lambda x: lax_linalg.eig(x), np.zeros((3, 0, 0)))


def test_small_singular_matrices():
    singular = np.array([[[1.0, 2, 3], [2, 4, 6], [1, 1, 1]], [[0, 0, 0], [0, 1, 2], [0, 3, 4]]])
    assert_matches_jax(lax_linalg.lu, singular)
    indefinite = np.array([[[1.0, 2], [2, 1]], [[4, 2], [2, 3]], [[np.nan, 2], [2, 3]]])
    assert_matches_jax(jnp.linalg.cholesky, indefinite)
