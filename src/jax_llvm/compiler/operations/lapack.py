"""Solvers for matrices.

There are three implementations: generated code for small matrices, functions
of jaxlib, which only use one thread, and SciPy's library.  The latter solves
parts of large problems in several threads, see ``large_matrices``.
"""

from __future__ import annotations

import ctypes
import functools
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from ...constants import constant
from ...element_types import INT32, ElementType
from ...native_functions import address
from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Value
from ..solver_estimates import SystemSizes, solver_time, suits_generated_code
from ..tensors import BufferTensor, InterleavedTensor, Storage, element_count
from . import large_matrices
from .blas import BLAS_PREFIXES, call_fortran, symbol_of
from .foreign_calls import CustomCall, lower_foreign_call
from .matrix_kernel import lane_count
from .reflections import apply_reflections, factorize_qr, multiply_reflections
from .small_matrices import factorize_cholesky, factorize_lu
from .triangular_systems import (
    SystemGroups,
    TriangularMatrix,
    divide_systems,
    divided,
    solve_triangular,
    transposed,
)

# Nanoseconds that a problem has to take, so that the library may use threads of its own.  They are not very efficient,
# and afterwards they wait actively for some time, which disturbs our threads.
MINIMUM_TIME_FOR_LIBRARY_THREADS = constant(
    "lapack.minimum_time_for_library_threads",
    10_000_000.0,
    (100_000, 1_000_000_000),
    "ns from which on the library uses its own threads",
)
SYSTEMS_PER_LIBRARY_CALL = constant(
    "lapack.systems_per_library_call", 128, (1, 100_000), "systems with the same matrix that a call solves at least"
)


def lower_solver(lowering, entry) -> None:
    operation, results = entry.operation, [reader.tensor_type(value) for value in entry.results]
    if all(element_count(shape) == 0 or shape == reader.batch_shape(operation) for shape, _ in results):
        # There is nothing to compute apart from error codes, and some routines do not accept empty matrices.
        zeros = [lowering.uniform(shape, type_, lowering.constant_element(0, type_)) for shape, type_ in results]
        lowering.bind_results(entry, zeros)
        return
    routine = reader.solver_routine(operation)
    if suits_generated_code(operation):
        lowering.bind_results(entry, GENERATED_ROUTINES[routine](GeneratedSolver(lowering, entry)))
        return
    call = LibrarySolver(lowering, entry)
    if (
        routine in FASTER_ROUTINES
        or (routine in DIVIDED_ROUTINES and call.should_be_divided())
        or (routine in ROUTINES_WITH_THREADS and call.should_use_library_threads())
    ):
        lowering.bind_results(entry, LIBRARY_ROUTINES[routine](call))
    else:
        lower_foreign_call(lowering, entry, call.time)


class MatrixCall(CustomCall):
    """Solves a problem for every matrix of a batch."""

    def __init__(self, lowering, entry):
        super().__init__(lowering, entry)
        self.element_type = reader.tensor_type(self.operation.operands[0])[1]
        self.options = reader.dictionary_attribute(self.operation, "mhlo.backend_config")
        self.time = solver_time(self.operation)

    def option(self, name: str) -> str:
        """An option that is encoded as a character, e.g. ``uplo = 76``."""
        return chr(self.options[name])

    def copy_by_rows(self, position: int) -> BufferTensor:
        """A copy of an operand in the usual order of the elements."""
        (tensor,) = self.lowering.fusable(self.operation.operands[position])
        return self.lowering.copy(tensor)

    def copy_by_columns(self, position: int) -> BufferTensor:
        """A copy of matrices where neighbors in memory belong to the same column."""
        rank = len(self.batch_shape)
        return self.copy_of_operand(position, [rank, rank + 1, *reversed(range(rank))])


class SystemsPart(NamedTuple):
    """Triangular systems, whose arrays have the dimensions [*batch, group, equation, unknown or system]."""

    coefficients: BufferTensor
    right_hand_sides: BufferTensor  # to be replaced by the solution
    batch_shape: list[int]  # including the number of groups
    time: float  # for all of them


class TriangularSystems:
    """What a call of ``trsm`` computes, no matter on which side of the unknowns the matrix is."""

    def __init__(self, call: MatrixCall, coefficients: BufferTensor):
        side, triangle, transposition, diagonal = (call.option(name) for name in ("side", "uplo", "trans_x", "diag"))
        matrix = TriangularMatrix(coefficients, triangle == "L", transposition == "C", diagonal == "U")
        self.call, self.sizes, self.rank = call, SystemSizes.of(call.operation), len(call.batch_shape)
        # x a = b is the same as transpose(a) transpose(x) = transpose(b).
        self.matrix = matrix if (transposition == "N") == (side == "L") else matrix.transposed(self.rank)
        self.has_solutions_in_rows = side == "R"

    def copy_right_hand_sides(self, has_neighboring_systems: bool) -> BufferTensor:
        """Memory for the solution where either numbers of all systems are neighbors, or the unknowns of each one."""
        neighbors = self.rank + int(has_neighboring_systems != self.has_solutions_in_rows)
        others = 2 * self.rank + 1 - neighbors
        return self.call.copy_of_operand(1, [neighbors, others, *reversed(range(self.rank))])

    def parts(self, solution: BufferTensor, groups: Sequence[SystemGroups]) -> Iterator[SystemsPart]:
        """Parts that can be solved independently of each other."""
        coefficients, unknown_count = self.matrix.elements, self.sizes.unknown_count
        *batch_strides, unknown_stride, system_stride = solution.strides
        if self.has_solutions_in_rows:
            unknown_stride, system_stride = system_stride, unknown_stride
        for first, group_count, systems_per_group in groups:
            batch_shape, group_stride = [*self.call.batch_shape, group_count], systems_per_group * system_stride
            yield SystemsPart(
                BufferTensor(
                    coefficients.storage,
                    [*batch_shape, unknown_count, unknown_count],
                    coefficients.element_type,
                    coefficients.offset,
                    [*coefficients.strides[: self.rank], 0, *coefficients.strides[self.rank :]],
                ),
                BufferTensor(
                    solution.storage,
                    [*batch_shape, unknown_count, systems_per_group],
                    solution.element_type,
                    first * system_stride,
                    [*batch_strides, group_stride, unknown_stride, system_stride],
                ),
                batch_shape,
                self.call.time * group_count * systems_per_group / self.sizes.system_count,
            )


# -- generated code ------------------------------------------------------------------------


class GeneratedSolver(MatrixCall):
    """Calls functions made for matrices of a certain size."""

    def __init__(self, lowering, entry):
        super().__init__(lowering, entry)
        self.has_batch_last = reader.has_batch_last(self.operation)

    def matrix(self, position: int) -> BufferTensor:
        """An operand for reading only, whose rows or columns can have any distances in memory."""
        tensor = self.lowering.materialize(self.lowering.tensor(self.operation.operands[position]))
        return self.copy_by_rows(position) if self.has_batch_last and tensor.strides[-1] != 1 else tensor

    def copy_by_columns(self, position: int) -> BufferTensor:
        """Neighbors in memory belong to different matrices if the batch is the last dimension."""
        return self.copy_by_rows(position) if self.has_batch_last else super().copy_by_columns(position)

    def apply(self, name: str, generate: Callable, *tensors: BufferTensor) -> None:
        """Solve all problems; ``generate`` defines a function for one of them, or for some at the same time."""
        if not self.has_batch_last:
            self.apply_to_parts(name, generate, tensors, self.batch_shape, self.time)
            return
        problem_count = tensors[0].shape[-1]
        for group in _registers(problem_count, lane_count(self.element_type.byte_size)):
            time = self.time * group.group_count * group.systems_per_group / problem_count
            parts = [_with_registers(self.builder, tensor, len(self.batch_shape), group) for tensor in tensors]
            self.apply_to_parts(name, generate, parts, [*self.batch_shape, group.group_count], time)

    def apply_to_parts(
        self, name: str, generate: Callable, tensors: Sequence[BufferTensor], batch_shape: Sequence[int], time: float
    ) -> None:
        """Solve problems, all of which take the given time together.

        If the batch used to be the last dimension, this is a SIMD register now.
        """
        module, rank = self.lowering.module, len(batch_shape)
        layouts = [(tensor.shape[rank:], tensor.strides[rank:], tensor.element_type) for tensor in tensors]
        description = str([(*layout, type_.mlir_name) for *layout, type_ in layouts])
        symbol = f"{name}{re.sub(r'\W+', '_', description.replace('-', 'minus'))}"
        if symbol not in module.functions:
            builder = FunctionBuilder(module, self.builder.float_flags)
            pointers = [Value("ptr", f"%matrix{position}") for position in range(len(tensors))]
            arrays = [
                BufferTensor(Storage(pointer, 0), shape, element_type, 0, strides)
                for pointer, (shape, strides, element_type) in zip(pointers, layouts)
            ]
            matrices = map(InterleavedTensor if self.has_batch_last else InterleavedTensor.of_one, arrays)
            generate(builder, *matrices)
            builder.emit_void("ret void")
            builder.finish(symbol, [f"ptr noalias {pointer.name}" for pointer in pointers])
        self.for_each_problem(
            lambda: self.builder.call("void", symbol, [self.pointer(tensor) for tensor in tensors], "nounwind"),
            batch_shape,
            time,
        )


def _registers(count: int, lanes: int) -> list[SystemGroups]:
    """How to distribute the elements of a batch over SIMD registers, the last of which may be smaller."""
    groups, first = [], 0
    while first < count:
        while lanes > count - first:
            lanes //= 2
        groups.append(SystemGroups(first, (count - first) // lanes, lanes))
        first += groups[-1].group_count * lanes
    return groups


def _with_registers(
    builder: FunctionBuilder, tensor: BufferTensor, batch_rank: int, group: SystemGroups
) -> BufferTensor:
    """The last dimension is divided: the groups become another dimension of the batch, the registers stay there."""
    *shape, _ = tensor.shape
    *strides, distance = tensor.strides
    return BufferTensor(
        tensor.storage,
        [*shape[:batch_rank], group.group_count, *shape[batch_rank:], group.systems_per_group],
        tensor.element_type,
        builder.index_add(tensor.offset, group.first * distance),
        [*strides[:batch_rank], group.systems_per_group * distance, *strides[batch_rank:], distance],
    )


def _generated_potrf(call: GeneratedSolver) -> list[BufferTensor]:
    triangle, matrix, info = call.option("uplo"), call.copy_by_rows(0), call.result(1)
    call.apply(f"potrf_{triangle}", functools.partial(factorize_cholesky, is_lower=triangle == "L"), matrix, info)
    return [matrix, info]


def _generated_getrf(call: GeneratedSolver) -> list[BufferTensor]:
    matrix, pivots, info = call.copy_by_rows(0), call.result(1), call.result(2)
    call.apply("getrf", factorize_lu, matrix, pivots, info)
    return [matrix, pivots, info]


def _generated_trsm(call: GeneratedSolver) -> list[BufferTensor]:
    systems = TriangularSystems(call, call.matrix(0))
    matrix, sizes = systems.matrix, systems.sizes

    def generate(builder: FunctionBuilder, coefficients: BufferTensor, right_hand_sides: InterleavedTensor) -> None:
        solve_triangular(builder, replace(matrix, elements=coefficients), right_hand_sides)

    name = f"trsm_{'UL'[matrix.is_lower]}{'NC'[matrix.is_conjugate]}{'NU'[matrix.has_unit_diagonal]}"
    if call.has_batch_last:
        solution = call.copy_by_rows(1)
        columns = transposed(solution, systems.rank) if systems.has_solutions_in_rows else solution
        call.apply(name, generate, matrix.elements, columns)
        return [solution]
    groups = divide_systems(sizes.unknown_count, sizes.system_count, call.element_type)
    solution = systems.copy_right_hand_sides(has_neighboring_systems=groups[0].systems_per_group > 1)
    for part in systems.parts(solution, groups):
        call.apply_to_parts(name, generate, [part.coefficients, part.right_hand_sides], part.batch_shape, part.time)
    return [solution]


def _generated_geqrf(call: GeneratedSolver) -> list[BufferTensor]:
    matrix, factors = call.copy_by_columns(0), call.result(1)
    call.apply("geqrf", factorize_qr, matrix, factors)
    return [matrix, factors]


def _generated_orgqr(call: GeneratedSolver) -> list[BufferTensor]:
    matrix, factors = call.copy_by_columns(0), call.operand(1)
    call.apply("orgqr", multiply_reflections, matrix, factors)
    return [matrix]


def _generated_ormqr(call: GeneratedSolver) -> list[BufferTensor]:
    vectors, factors = call.matrix(0), call.operand(1)
    is_left, is_transposed = call.options["left"], call.options["transpose"]
    # From the right side, reflections change each row of the matrix independently of the others.
    target = call.copy_by_columns(2) if is_left else call.copy_by_rows(2)
    generate = functools.partial(apply_reflections, is_left=is_left, is_transposed=is_transposed)
    call.apply(f"ormqr_{'RL'[is_left]}{'NC'[is_transposed]}", generate, vectors, factors, target)
    return [target]


GENERATED_ROUTINES: dict[str, Callable[[GeneratedSolver], list[BufferTensor]]] = {
    "geqrf": _generated_geqrf,
    "getrf": _generated_getrf,
    "orgqr": _generated_orgqr,
    "ormqr": _generated_ormqr,
    "potrf": _generated_potrf,
    "trsm": _generated_trsm,
    "ungqr": _generated_orgqr,
    "unmqr": _generated_ormqr,
}


# -- SciPy's library -----------------------------------------------------------------------


class Query:
    """Marks a workspace argument whose optimal size is requested from LAPACK."""


def optimal_workspaces(routine: str, dtype: np.dtype, *arguments) -> list[int]:
    """Sizes of all ``Query`` arguments, determined by a workspace query while compiling."""
    references: list = []
    queries: list[np.ndarray] = []
    for argument in arguments:
        if isinstance(argument, str):
            references.append(ctypes.c_char(argument.encode()))
        elif isinstance(argument, int):
            references.append(ctypes.c_int(argument))
        elif argument is Query or isinstance(argument, np.dtype):
            buffer = np.zeros(4, dtype if argument is Query else argument)
            references.append((ctypes.c_char * buffer.nbytes).from_buffer(buffer))
            queries.append(buffer)
        else:
            references.append((ctypes.c_double * 4)())
    function = ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * len(references))(address(symbol_of(routine)))
    function(*[ctypes.addressof(reference) for reference in references])
    return [max(1, int(buffer[0].real)) for buffer in queries]


@dataclass(frozen=True, eq=False)
class Workspace:
    """An argument for memory that a routine only needs while it works on one matrix."""

    byte_size: int


class LibrarySolver(MatrixCall):
    """Applies routines of SciPy's library to every matrix of a batch."""

    def __init__(self, lowering, entry):
        super().__init__(lowering, entry)
        self.problem_count = element_count(self.batch_shape)
        self.problem_shape = reader.problem_shape(self.operation, self.operation.operands[0])
        self.time_per_problem = self.time / self.problem_count
        self.component_type = self.element_type.real

    @property
    def is_complex(self) -> bool:
        return self.element_type.is_complex

    def should_be_divided(self) -> bool:
        """Whether several threads should solve each of the problems together."""
        threads_per_problem = self.lowering.parallel.thread_count // self.problem_count
        return threads_per_problem > 1 and min(self.problem_shape) >= large_matrices.SMALLEST_DIVIDED_MATRIX.value

    def should_use_library_threads(self) -> bool:
        has_all_threads = self.lowering.parallel.thread_count > 1 and self.lowering.device_count == 1
        return has_all_threads and self.problem_count == 1 and self.time >= MINIMUM_TIME_FOR_LIBRARY_THREADS.value

    def routine(self, name: str) -> str:
        return BLAS_PREFIXES[self.element_type.mlir_name] + name

    def number(self, value: complex) -> Value:
        """Address of a constant."""
        return self.lowering.module.number_reference(value, self.element_type)

    def workspace(self, count: int, element_type: ElementType | None = None) -> Workspace:
        return Workspace(max(1, count) * (element_type or self.element_type).byte_size)

    def divide(self, solve: Callable[..., None], *tensors: BufferTensor) -> None:
        """Let one of the functions in ``large_matrices`` solve every problem."""
        self.for_each_problem(lambda: solve(self, *tensors), self.batch_shape, self.time)

    def apply(self, name: str, *arguments, uses_threads: bool = False) -> None:
        self.apply_to_parts(name, arguments, self.batch_shape, self.time, uses_threads)

    def apply_to_parts(
        self, name: str, arguments: Sequence, batch_shape: Sequence[int], time: float, uses_threads: bool = False
    ) -> None:
        """Call the routine for some problems, all of which take the given time together.

        Arrays and workspaces stand for their parts that belong to the current problem.
        """

        def solve() -> None:
            storages = {a: self.lowering.scratch(a.byte_size) for a in arguments if isinstance(a, Workspace)}
            converted = [
                self.pointer(a)
                if isinstance(a, BufferTensor)
                else storages[a].pointer
                if isinstance(a, Workspace)
                else a
                for a in arguments
            ]
            call_fortran(self.lowering, self.routine(name), *converted, uses_threads=uses_threads)
            for storage in storages.values():
                storage.unpin()

        self.for_each_problem(solve, batch_shape, time)


def _potrf(call: LibrarySolver) -> list[BufferTensor]:
    # Fortran regards the rows of a matrix as its columns, and thus the lower triangle as the upper one.
    matrix = call.copy_by_rows(0) if call.option("uplo") == "L" else call.copy_by_columns(0)
    info, size = call.result(1), matrix.shape[-1]
    if call.should_be_divided():
        call.divide(large_matrices.factorize_cholesky, matrix, info)
    else:
        call.apply("potrf", "U", size, matrix, size, info)
    return [matrix, info]


def _getrf(call: LibrarySolver) -> list[BufferTensor]:
    matrix, pivots, info = call.copy_by_columns(0), call.result(1), call.result(2)
    call.divide(large_matrices.factorize_lu, matrix, pivots, info)
    return [matrix, pivots, info]


def _geqrf(call: LibrarySolver) -> list[BufferTensor]:
    matrix, factors = call.copy_by_columns(0), call.result(1)
    call.divide(large_matrices.factorize_qr, matrix, factors)
    return [matrix, factors]


def _orgqr(call: LibrarySolver) -> list[BufferTensor]:
    vectors, factors, result = call.operand(0), call.operand(1), call.result(0)
    call.divide(large_matrices.multiply_reflections, vectors, factors, result)
    return [result]


def _syevd(call: LibrarySolver) -> list[BufferTensor]:
    vectors, values, info = call.result(0, copied_from=0), call.result(1), call.result(2)
    size = vectors.shape[-1]
    leading = max(1, size)
    mode, triangle = call.option("mode"), call.option("uplo")
    name = "heevd" if call.is_complex else "syevd"
    real_query = [call.component_type.dtype, -1] if call.is_complex else []
    lengths = optimal_workspaces(
        call.routine(name), call.element_type.dtype,
        mode, triangle, size, None, leading, None, Query, -1, *real_query, INT32.dtype, -1, None,
    )  # fmt: skip
    types = [call.element_type, *([call.component_type] if call.is_complex else []), INT32]
    workspaces = [
        argument for length, type_ in zip(lengths, types) for argument in (call.workspace(length, type_), length)
    ]
    call.apply(name, mode, triangle, size, vectors, leading, values, *workspaces, info, uses_threads=True)
    return [vectors, values, info]


def _trsm(call: LibrarySolver) -> list[BufferTensor]:
    coefficients = call.lowering.materialize(call.lowering.tensor(call.operation.operands[0]))
    if not _is_accepted_by_fortran(coefficients):
        coefficients = call.copy_by_rows(0)
    systems = TriangularSystems(call, coefficients)
    matrix, sizes = systems.matrix, systems.sizes
    # Fortran expects matrices to be stored by columns.  Others are the transposes of what it finds in memory.  If there
    # are neighboring systems, this applies to the solution, too: x**T a**T = b**T is solved instead of a x = b.
    has_columns = matrix.elements.strides[-2] == 1
    # There is an option for the conjugate of the transposed matrix, but not for that of the matrix itself.
    has_neighboring_systems = has_columns or not matrix.is_conjugate
    solution = systems.copy_right_hand_sides(has_neighboring_systems)
    is_transposed = has_columns == has_neighboring_systems
    options = [
        "R" if has_neighboring_systems else "L",
        "L" if matrix.is_lower == has_columns else "U",
        "C" if matrix.is_conjugate else "T" if is_transposed else "N",
        "U" if matrix.has_unit_diagonal else "N",
    ]
    thread_count = call.lowering.parallel.thread_count
    systems_per_call = max(SYSTEMS_PER_LIBRARY_CALL.value, -(-sizes.system_count // thread_count))
    for coefficients, right_hand_sides, batch_shape, time in systems.parts(
        solution, divided(sizes.system_count, systems_per_call)
    ):
        rows, columns = right_hand_sides.shape[-2:]
        if has_neighboring_systems:
            rows, columns = columns, rows
        distances = [max(tensor.strides[-2:]) for tensor in (coefficients, right_hand_sides)]
        arguments = [rows, columns, call.number(1), coefficients, distances[0], right_hand_sides, distances[1]]
        call.apply_to_parts("trsm", [*options, *arguments], batch_shape, time)
    return [solution]


def _is_accepted_by_fortran(matrices: BufferTensor) -> bool:
    """Whether the rows or the columns consist of neighboring elements."""
    return min(matrices.strides[-2:]) == 1 and max(matrices.strides[-2:]) >= matrices.shape[-1]


LIBRARY_ROUTINES = {
    "potrf": _potrf,
    "getrf": _getrf,
    "geqrf": _geqrf,
    "orgqr": _orgqr,
    "ungqr": _orgqr,
    "syevd": _syevd,
    "heevd": _syevd,
    "trsm": _trsm,
}
FASTER_ROUTINES = {"potrf", "trsm"}  # than those of jaxlib, even in a single thread
DIVIDED_ROUTINES = {"geqrf", "getrf", "orgqr", "ungqr"}  # by our own parallel loops
ROUTINES_WITH_THREADS = {"heevd", "syevd"}  # that belong to the library
