"""Solves systems of linear equations with a triangular matrix (``trsm``).

The unknowns are determined in blocks: the products of all previous unknowns
with their coefficients are subtracted from the right-hand sides, then the few
equations of the block are solved.  Almost all of the time is needed for the
sums of these products, which can stay in registers meanwhile.

Registers contain numbers of several systems if there are enough right-hand
sides for the same matrix.  Otherwise each system is solved on its own, and SIMD
instructions process neighboring coefficients.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

from ...constants import constant
from ...element_types import ElementType
from ..ir_builder import FunctionBuilder, Index, Value
from ..solver_estimates import FEWEST_SYSTEMS_PER_REGISTER
from ..tensors import BufferTensor, Element, InterleavedTensor, transpose_view
from .matrix_kernel import BlockSize, best_block_size, lane_count, sums_of_products
from .small_matrices import Arithmetic, Variable

UNKNOWNS_PER_BLOCK = constant(
    "triangular_systems.unknowns_per_block", 4, (1, 32), "unknowns of a single system that are determined at once"
)
LARGEST_BLOCK = constant("triangular_systems.largest_block", 8, (1, 32), "the same if there are several systems")
# Up to this size, it does not matter whether the coefficients of an equation are neighbors in memory.
LARGEST_MATRIX_IN_ANY_ORDER = constant(
    "triangular_systems.largest_matrix_in_any_order",
    256,
    (8, 4096),
    "rows up to which it does not matter whether a matrix is stored by rows",
)


@dataclass(frozen=True)
class TriangularMatrix:
    """The coefficients of equations that can be solved one after the other."""

    elements: BufferTensor  # rows are equations, and columns are unknowns; there may be dimensions for a batch
    is_lower: bool  # otherwise only the last equation has a single unknown
    is_conjugate: bool = False
    has_unit_diagonal: bool = False

    def transposed(self, batch_rank: int) -> TriangularMatrix:
        return replace(self, elements=transposed(self.elements, batch_rank), is_lower=not self.is_lower)


def transposed(matrices: BufferTensor, batch_rank: int) -> BufferTensor:
    """Exchange the first two dimensions after those of a batch."""
    order = list(range(matrices.rank))
    order[batch_rank : batch_rank + 2] = batch_rank + 1, batch_rank
    return transpose_view(matrices, order)


class SystemGroups(NamedTuple):
    """Groups of neighboring right-hand sides whose systems are solved at the same time."""

    first: int
    group_count: int
    systems_per_group: int


def divided(system_count: int, systems_per_group: int, first: int = 0) -> list[SystemGroups]:
    """Groups of equal size, and perhaps a smaller one."""
    group_count, rest = divmod(system_count, systems_per_group)
    groups = [SystemGroups(first, group_count, systems_per_group)] if group_count else []
    return [*groups, SystemGroups(first + system_count - rest, 1, rest)] if rest else groups


def divide_systems(size: int, system_count: int, element_type: ElementType) -> list[SystemGroups]:
    """How to divide right-hand sides for the same matrix, which has ``size`` rows."""
    is_simple = element_type.mlir_name in ("f32", "f64")
    if not is_simple or system_count < FEWEST_SYSTEMS_PER_REGISTER.value:
        return [SystemGroups(0, system_count, 1)]
    lanes = lane_count(element_type.byte_size)
    largest, first = best_block_size(size, system_count, max(1, size // 2), lanes).columns, 0
    groups = []
    while (remaining := system_count - first) > 0:
        while lanes > remaining:
            lanes //= 2
        systems = min(largest, remaining // lanes * lanes)
        groups.append(SystemGroups(first, remaining // systems, systems))
        first += remaining // systems * systems
    return groups


@dataclass(frozen=True)
class _Block:
    """Some unknowns that are determined at once."""

    first: Index
    count: int
    first_known: Index  # of all unknowns that have been determined before
    known_count: Index
    first_remaining: Index  # of those that are determined afterwards
    remaining_count: Index


def solve_triangular(builder: FunctionBuilder, matrix: TriangularMatrix, solution: InterleavedTensor) -> None:
    """Replace the right-hand sides of a group, the columns of ``solution``, by the unknowns.

    The elements of several matrices, and of their solutions, can alternate in memory.
    """
    size, systems = solution.shape
    is_stored_by_rows = matrix.elements.strides[1] < matrix.elements.strides[0]
    lanes = min(lane_count(solution.element_type.byte_size), systems)
    # The caller has divided the systems into groups that fill registers, unless their matrices alternate in memory.
    if systems == 1 or systems % lanes or solution.lanes > 1 or solution.strides[1] > 1:
        solve_one = _SystemByRows if is_stored_by_rows else _SystemByColumns

        def solve(system: Index) -> None:
            solve_one(builder, matrix, solution.column(builder, system), UNKNOWNS_PER_BLOCK.value).solve_all()

        builder.loop(systems, solve, unroll=False)
        return
    rows = best_block_size(min(size, LARGEST_BLOCK.value), systems, max(1, size // 2), lanes).rows
    uses_rows = is_stored_by_rows or size <= LARGEST_MATRIX_IN_ANY_ORDER.value
    solve_group = _SystemsByRows if uses_rows else _SystemsByColumns
    solve_group(builder, matrix, solution, rows, lanes).solve_all()


class _Solver:
    """Determines one block of unknowns after the other.

    There are two ways to take care of the known ones.  If the coefficients of
    an equation are neighbors in memory, their products are subtracted when the
    equation is about to be solved.  If the coefficients of an unknown are
    neighbors, they are subtracted from all remaining equations at once.
    """

    def __init__(
        self,
        builder: FunctionBuilder,
        matrix: TriangularMatrix,
        solution: InterleavedTensor,
        block_size: int,
        lanes: int = 1,  # systems with the same matrix whose numbers are in a register
    ):
        self.builder, self.matrix, self.solution = builder, matrix, solution
        self.block_size, self.lanes = block_size, lanes
        self.arithmetic = Arithmetic(builder, solution.element_type, solution.lanes)

    def solve_all(self) -> None:
        size, builder = self.solution.shape[0], self.builder
        first_count = size % self.block_size
        if first_count:
            self.solve(self._block(0, first_count))

        def solve_next(number: Index) -> None:
            known_count = builder.index_add(builder.index_multiply(number, self.block_size), first_count)
            self.solve(self._block(known_count, self.block_size))

        builder.loop(size // self.block_size, solve_next)

    def _block(self, known_count: Index, count: int) -> _Block:
        size, subtract = self.solution.shape[0], self.builder.index_subtract
        remaining_count = subtract(size - count, known_count)
        end = self.builder.index_add(known_count, count)
        if self.matrix.is_lower:
            return _Block(known_count, count, 0, known_count, end, remaining_count)
        return _Block(remaining_count, count, subtract(size, known_count), known_count, 0, remaining_count)

    def solve(self, block: _Block) -> None:
        raise NotImplementedError

    def coefficient(self, equation: Index, unknown: Index) -> Element:
        element = self.matrix.elements.element(self.builder, [equation, unknown])
        return self.arithmetic.conjugate(element) if self.matrix.is_conjugate else element

    def solved(self, block: _Block, values: Sequence[Sequence[Element]]) -> list[list[Element]]:
        """The unknowns of a block whose equations do not depend on others any more.

        The values, a list for each equation, are numbers or registers with those of several systems.
        """
        add, results = self.builder.index_add, [list(row) for row in values]
        order = range(block.count) if self.matrix.is_lower else range(block.count - 1, -1, -1)
        for position, row in enumerate(order):
            equation = add(block.first, row)
            for known in order[:position]:
                coefficient = self._repeated(self.coefficient(equation, add(block.first, known)))
                results[row] = [
                    self.arithmetic.subtract_product(value, coefficient, factor)
                    for value, factor in zip(results[row], results[known])
                ]
            if not self.matrix.has_unit_diagonal:
                inverse = self._repeated(self.arithmetic.inverse(self.coefficient(equation, equation)))
                results[row] = [self.arithmetic.multiply(value, inverse) for value in results[row]]
        return results

    def _repeated(self, element: Element) -> Element:
        return element if self.lanes == 1 else self.builder.repeat(element, self.lanes)


# -- a single system -----------------------------------------------------------------------


class _SystemByRows(_Solver):
    def solve(self, block: _Block) -> None:
        builder, add = self.builder, self.builder.index_add
        equations = self._numbers(block)
        values = [
            Variable(builder, self.solution.element_type, self.solution.element(builder, [equation, 0]))
            for equation in equations
        ]

        def subtract_known(index: Index) -> None:
            unknown = add(block.first_known, index)
            known = self.solution.element(builder, [unknown, 0])
            for equation, value in zip(equations, values):
                coefficient = self.coefficient(equation, unknown)
                value.set(self.arithmetic.subtract_product(value.get(), coefficient, known))

        with builder.extra_float_flags("reassoc"):
            builder.loop(block.known_count, subtract_known)
        self._store(equations, self.solved(block, [[value.get()] for value in values]))

    def _numbers(self, block: _Block) -> list[Index]:
        return [self.builder.index_add(block.first, row) for row in range(block.count)]

    def _store(self, equations: Sequence[Index], values: Sequence[Sequence[Element]]) -> None:
        for equation, (value,) in zip(equations, values):
            self.solution.store(self.builder, value, [equation, 0])


class _SystemByColumns(_SystemByRows):
    def solve(self, block: _Block) -> None:
        builder, equations = self.builder, self._numbers(block)
        values = self.solved(block, [[self.solution.element(builder, [equation, 0])] for equation in equations])
        self._store(equations, values)

        def subtract_new(index: Index) -> None:
            remaining = builder.index_add(block.first_remaining, index)
            value = self.solution.element(builder, [remaining, 0])
            for unknown, (known,) in zip(equations, values):
                value = self.arithmetic.subtract_product(value, self.coefficient(remaining, unknown), known)
            self.solution.store(builder, value, [remaining, 0])

        builder.loop(block.remaining_count, subtract_new)


# -- several systems at the same time ------------------------------------------------------


class _SystemsByRows(_Solver):
    """Uses registers with a number of each system, which are neighbors in memory."""

    def solve(self, block: _Block) -> None:
        values = self._load(block.first, block.count)
        if block.known_count != 0:
            values = self._without_products(values, block.first, block.first_known, block.known_count)
        self._store(self.solved(block, values), block.first)

    def _without_products(
        self, values: list[list[Value]], first_equation: Index, first_known: Index, known_count: Index
    ) -> list[list[Value]]:
        """Subtract the products of some unknowns from the values of a few equations."""
        builder, matrix, solution = self.builder, self.matrix.elements, self.solution
        systems = solution.shape[1]
        size = BlockSize(len(values), systems // self.lanes, self.lanes)
        # Coefficients and unknowns as arrays with the dimensions equation, system and unknown
        positions = (
            matrix.position(builder, [first_equation, first_known]),
            solution.position(builder, [first_known, 0]),
        )
        strides = (matrix.strides[0], 0, matrix.strides[1]), (0, 1, solution.strides[0])
        factors = [
            BufferTensor(array.storage, (len(values), systems, 1), array.element_type, position, array_strides, False)
            for array, position, array_strides in zip((matrix, solution), positions, strides)
        ]
        sums = sums_of_products(
            builder, size, factors, lambda add: builder.loop(known_count, lambda index: add([index]))
        )
        return [
            [builder.binary("fsub", value, sums[row, column * self.lanes]) for column, value in enumerate(row_values)]
            for row, row_values in enumerate(values)
        ]

    def _load(self, first_equation: Index, count: int) -> list[list[Value]]:
        element_type = self.solution.element_type
        register_type = f"<{self.lanes} x {element_type.llvm}>"
        return [
            [self.builder.load(register_type, address, element_type.byte_size) for address in addresses]
            for addresses in self._addresses(first_equation, count)
        ]

    def _store(self, values: Sequence[Sequence[Value]], first_equation: Index) -> None:
        for row_values, addresses in zip(values, self._addresses(first_equation, len(values))):
            for value, address in zip(row_values, addresses):
                self.builder.store(value, address, self.solution.element_type.byte_size)

    def _addresses(self, first_equation: Index, count: int) -> list[list[Value]]:
        columns = range(0, self.solution.shape[1], self.lanes)
        equations = [self.builder.index_add(first_equation, row) for row in range(count)]
        return [
            [self.solution.address(self.builder, [equation, column]) for column in columns] for equation in equations
        ]


class _SystemsByColumns(_SystemsByRows):
    def solve(self, block: _Block) -> None:
        builder = self.builder
        self._store(self.solved(block, self._load(block.first, block.count)), block.first)

        def subtract_new(number: Index) -> None:
            first = builder.index_add(block.first_remaining, builder.index_multiply(number, self.block_size))
            values = self._load(first, self.block_size)
            self._store(self._without_products(values, first, block.first, block.count), first)

        builder.loop(builder.index_divide(block.remaining_count, self.block_size), subtract_new)
