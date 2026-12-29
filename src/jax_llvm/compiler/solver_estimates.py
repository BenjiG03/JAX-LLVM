"""Estimates how long solvers for matrices take, and which implementation is the best one.

Generated code is faster than the libraries for small matrices, because it knows
their size and is not called in a complicated way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..constants import Constant, constant, size_constant
from . import mlir_reader as reader
from .tensors import element_count

# Generated code is used for LU and Cholesky factorizations of matrices with at most this many rows and columns ...
LARGEST_FACTORIZED_MATRIX = constant(
    "solver_estimates.largest_factorized_matrix",
    32,
    (1, 256),
    "rows up to which generated code factorizes matrices (LU, Cholesky)",
)
# ... for Householder reflections if their vectors have at most this many real or complex elements together ...
MANY_REFLECTED_ELEMENTS = constant(
    "solver_estimates.many_reflected_elements",
    4096,
    (16, 1_000_000),
    "elements up to which generated code computes reflections (QR)",
)
MANY_COMPLEX_REFLECTED_ELEMENTS = constant(
    "solver_estimates.many_complex_reflected_elements", 512, (16, 1_000_000), "the same for complex numbers"
)
# ... and for most triangular systems.  The exceptions are large numbers of systems with the same matrix if it does not
# fit into the cache of a processor core, or if it is complex: then the generated code has no SIMD instructions.
MANY_SYSTEMS = constant(
    "solver_estimates.many_systems",
    64,
    (1, 10_000),
    "systems from which on the library solves those with a large triangular matrix",
)
LARGEST_CACHED_MATRIX = size_constant(
    "solver_estimates.largest_cached_matrix", 2 << 20, (32 << 10, 256 << 20), "of a triangular matrix that is not large"
)
MANY_COMPLEX_SYSTEMS = constant(
    "solver_estimates.many_complex_systems", 8, (1, 10_000), "like many_systems, for complex numbers"
)
LARGEST_COMPLEX_MATRIX = constant(
    "solver_estimates.largest_complex_matrix", 32, (1, 1024), "rows of a complex triangular matrix that is not large"
)
REFLECTIONS = {"geqrf", "orgqr", "ormqr", "ungqr", "unmqr"}


def _factorization_times(routine: str, cubic: float, quadratic: float) -> tuple[Constant[float], Constant[float]]:
    """Rough estimates for matrices with n rows and columns of 64-bit numbers: ``n**2 * (cubic * n + quadratic)``."""
    name = f"solver_estimates.{routine}"
    return (
        constant(f"{name}_cubic_time", cubic, (0.0001, 100), "ns for a matrix, multiplied by the cube of its rows"),
        constant(f"{name}_quadratic_time", quadratic, (0.01, 10_000), "ns, multiplied by the square of its rows"),
    )


FACTORIZATION_TIMES = {
    routine: _factorization_times(routine, *times)
    for routine, times in {
        "potrf": (0.01, 1.0), "getrf": (0.02, 2.5),
        "geqp3": (0.13, 8.0), "gehrd": (0.13, 5.0), "sytrd": (0.06, 4.0), "hetrd": (0.06, 4.0),
        "syevd": (0.2, 30.0), "heevd": (0.2, 30.0), "gesdd": (0.4, 40.0), "geev": (1.0, 100.0), "gees": (0.75, 75.0),
    }.items()
}  # fmt: skip
OTHER_FACTORIZATION_TIME = _factorization_times("other", 0.2, 10.0)
LIBRARY_CALL_TIME = constant(
    "solver_estimates.library_call_time", 200.0, (10, 100_000), "ns for calling a function of the library"
)
# If the elements of several matrices alternate in memory, each of them takes less time, by this factor.  Larger
# matrices should not be stored in this way, because groups of them would not fit into the fastest cache.
INTERLEAVED_TIME_SHARE = constant(
    "solver_estimates.interleaved_time_share",
    0.4,
    (0, 1),
    "of the time that matrices take if their elements alternate in memory",
)
LARGEST_INTERLEAVED_MATRIX = size_constant(
    "solver_estimates.largest_interleaved_matrix",
    2 << 10,
    (64, 64 << 10),
    "of matrices up to which this is an advantage",
)
# Reflections consist of loops over the elements of a column.
REFLECTED_ELEMENT_TIME = constant(
    "solver_estimates.reflected_element_time", 0.12, (0.001, 10), "ns for each element of a reflected column"
)
REFLECTED_COLUMN_TIME = constant(
    "solver_estimates.reflected_column_time", 1.5, (0.01, 100), "ns for each reflected column"
)
# For triangular systems
FEWEST_SYSTEMS_PER_REGISTER = constant(
    "solver_estimates.fewest_systems_per_register",
    4,
    (1, 16),
    "systems from which on registers contain numbers of several systems",
)
MULTIPLICATION_TIME = constant(
    "solver_estimates.multiplication_time", 0.04, (0.001, 10), "ns if registers contain numbers of several systems"
)
SINGLE_SYSTEM_TIME = constant(
    "solver_estimates.single_system_time", 0.1, (0.001, 10), "ns for each multiplication if they do not"
)
UNKNOWN_TIME = constant(
    "solver_estimates.unknown_time", 0.2, (0.001, 10), "ns for each unknown, in addition to the multiplications"
)
TRIDIAGONAL_MATRIX_TIME = constant(
    "solver_estimates.tridiagonal_matrix_time", 10.0, (0.1, 1000), "ns for each unknown of a tridiagonal system"
)
TRIDIAGONAL_SYSTEM_TIME = constant(
    "solver_estimates.tridiagonal_system_time", 5.0, (0.1, 1000), "ns in addition for each system with the same matrix"
)
COMPLEX_TIME_FACTOR = constant(
    "solver_estimates.complex_time_factor", 4.0, (1, 16), "times as long as for real numbers if they are complex"
)


@dataclass(frozen=True)
class SystemSizes:
    """Numbers of the unknowns and of the systems of equations that have the same matrix."""

    unknown_count: int
    system_count: int

    @classmethod
    def of(cls, operation) -> SystemSizes:
        right_hand_sides = reader.right_hand_sides(operation)
        assert right_hand_sides is not None
        array = operation.operands[right_hand_sides.operand]
        system_count = reader.tensor_type(array)[0][right_hand_sides.dimension]
        return cls(element_count(reader.problem_shape(operation, array)) // max(1, system_count), system_count)


def suits_generated_code(operation) -> bool:
    if reader.solver_routine(operation) != "trsm":
        return _suits_generated_code(operation, reader.problem_shape(operation, operation.operands[0]))
    sizes, (_, element_type) = SystemSizes.of(operation), reader.tensor_type(operation.operands[0])
    if element_type.is_complex:
        return sizes.unknown_count <= LARGEST_COMPLEX_MATRIX.value or sizes.system_count < MANY_COMPLEX_SYSTEMS.value
    is_cached = sizes.unknown_count**2 * element_type.byte_size <= LARGEST_CACHED_MATRIX.value
    return is_cached or sizes.system_count < MANY_SYSTEMS.value


def _suits_generated_code(operation, matrix_shape: Sequence[int]) -> bool:
    routine, (_, element_type) = reader.solver_routine(operation), reader.tensor_type(operation.operands[0])
    if routine in REFLECTIONS:
        limit = MANY_COMPLEX_REFLECTED_ELEMENTS.value if element_type.is_complex else MANY_REFLECTED_ELEMENTS.value
        return element_count(matrix_shape) <= limit
    return routine in ("getrf", "potrf") and max(matrix_shape) <= LARGEST_FACTORIZED_MATRIX.value


def suits_interleaved_matrices(operation, matrix_shape: Sequence[int]) -> bool:
    """Whether the generated code can use SIMD registers with elements of several matrices of this shape."""
    _, element_type = reader.tensor_type(operation.operands[0])
    byte_size = element_count(matrix_shape) * element_type.byte_size
    if element_type.mlir_name not in ("f32", "f64") or not 0 < byte_size <= LARGEST_INTERLEAVED_MATRIX.value:
        return False
    return reader.solver_routine(operation) == "trsm" or _suits_generated_code(operation, matrix_shape)


def time_saved_by_interleaving(operation) -> float:
    """How many nanoseconds a solver takes less if the elements of its matrices alternate in memory."""
    uses_registers = reader.solver_routine(operation) == "trsm" and _has_registers(SystemSizes.of(operation))
    return 0 if uses_registers else (1 - INTERLEAVED_TIME_SHARE.value) * solver_time(operation)


def _has_registers(sizes: SystemSizes) -> bool:
    """Whether registers contain numbers of several systems with the same matrix."""
    return sizes.system_count >= FEWEST_SYSTEMS_PER_REGISTER.value


def _reflection_time(operation, routine: str) -> float:
    """The time for reflections that are found one after the other, or whose product is multiplied by a matrix."""
    rows, count = reader.problem_shape(operation, operation.operands[0])
    if routine in ("ormqr", "unmqr"):
        target = reader.problem_shape(operation, operation.operands[2])
        loops_per_reflection = 2 * element_count(target) / max(1, rows)
    else:
        columns, count = count, min(rows, count)
        # A reflection changes the columns behind its own one, for which some more loops are necessary.
        loops_per_reflection = 2 * (columns - count / 2) + (3 if routine == "geqrf" else 1)
    average_length = rows - count / 2
    return count * loops_per_reflection * (REFLECTED_COLUMN_TIME.value + average_length * REFLECTED_ELEMENT_TIME.value)


def solver_time(operation) -> float:
    """Estimated duration in nanoseconds if a single thread solves all problems of a batch."""
    routine, (_, element_type) = reader.solver_routine(operation), reader.tensor_type(operation.operands[0])
    time: float = 0 if suits_generated_code(operation) else LIBRARY_CALL_TIME.value
    if routine == "trsm":
        sizes = SystemSizes.of(operation)
        multiplications = sizes.unknown_count / 2  # on average for each unknown
        time_per_multiplication = MULTIPLICATION_TIME.value if _has_registers(sizes) else SINGLE_SYSTEM_TIME.value
        time_per_unknown = UNKNOWN_TIME.value + multiplications * time_per_multiplication
        time += sizes.unknown_count * sizes.system_count * time_per_unknown
    elif routine == "gtsv":
        sizes = SystemSizes.of(operation)
        time_per_unknown = TRIDIAGONAL_MATRIX_TIME.value + TRIDIAGONAL_SYSTEM_TIME.value * sizes.system_count
        time += sizes.unknown_count * time_per_unknown
    elif routine in REFLECTIONS:
        time += _reflection_time(operation, routine)
    else:
        rows, columns = reader.problem_shape(operation, operation.operands[0])
        cubic, quadratic = FACTORIZATION_TIMES.get(routine, OTHER_FACTORIZATION_TIME)
        time += rows * columns * (cubic.value * min(rows, columns) + quadratic.value)
    time *= element_type.component_bytes / 8 * (COMPLEX_TIME_FACTOR.value if element_type.is_complex else 1)
    if reader.has_batch_last(operation):
        time *= INTERLEAVED_TIME_SHARE.value * reader.tensor_type(operation.operands[0])[0][-1]
    return element_count(reader.batch_shape(operation)) * time
