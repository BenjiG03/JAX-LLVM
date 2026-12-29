"""Fourier transforms along some axes of a tensor.

Real vectors take half as much time as complex ones, because pairs of their
elements are treated as complex numbers.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ...constants import constant
from ...element_types import ElementType, from_mlir_name
from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Index, Value
from ..registry import lowers
from ..tensors import BufferTensor, ComplexValue, LazyTensor, Tensor, element_count
from .elementwise import complex_multiply
from .fourier_kernel import (
    Load,
    Store,
    UnitRoots,
    VectorBlock,
    add,
    arrays_per_block,
    conjugate,
    convolution_length,
    for_size_of_block,
    has_small_factors,
    load_neighbors,
    negated,
    register_lanes,
    repeated,
    scaled,
    scratch_arrays,
    store_neighbors,
    subtract,
    times_i,
    transform_time,
    transform_vector,
)

COMPLEX_TYPES = {"f32": "complex<f32>", "f64": "complex<f64>"}
# Duration relative to that for several vectors that fill the registers and fit into the fastest cache
DIVIDED_VECTOR_TIME = constant(
    "fourier.divided_vector_time", 1.3, (0.1, 10), "times as long as for several vectors that fill the registers"
)
LARGE_BLOCK_TIME = constant(
    "fourier.large_block_time", 2.0, (0.1, 10), "times as long as for vectors that fit into the fastest cache"
)


def _estimated_time(operation) -> float:
    kind = reader.enum_attribute(operation, "fft_type")
    lengths = reader.integer_list(reader.attribute_text(operation, "fft_length"))
    shape, _ = reader.tensor_type((operation.operands if kind == "IRFFT" else operation.results)[0])
    if 0 in (*shape, *lengths):
        return 0
    if kind in ("RFFT", "IRFFT") and lengths[-1] % 2 == 0:
        lengths[-1] //= 2
    axes = shape[len(shape) - len(lengths) :]
    return sum(math.prod(shape) / size * transform_time(length) for size, length in zip(axes, lengths))


@lowers("stablehlo.fft", time=_estimated_time)
def lower_fft(lowering, entry) -> None:
    operation = entry.operation
    kind = reader.enum_attribute(operation, "fft_type")
    lengths = reader.integer_list(reader.attribute_text(operation, "fft_length"))
    shape, element_type = reader.tensor_type(operation.results[0])
    if element_count(shape) == 0 or reader.size_of(operation.operands[0]) == 0:
        zero = lowering.constant_element(0, element_type)
        lowering.bind_results(entry, [lowering.uniform(shape, element_type, zero)])
        return
    if kind == "IRFFT" and len(lengths) == 1 and lengths[0] % 2 == 1:
        tensor = lowering.random_access(operation.operands[0])  # because every element is needed twice
    else:
        (tensor,) = lowering.fusable(operation.operands[0])
    axes = list(range(tensor.rank - len(lengths), tensor.rank))
    is_temporary = kind == "RFFT"
    if kind == "RFFT":
        tensor = transform_real_vectors(lowering, tensor, axes.pop())
    for axis in axes[:-1] if kind == "IRFFT" else axes:
        target = tensor if is_temporary else lowering.allocate(tensor.shape, tensor.element_type)
        AxisTransform(lowering, tensor, target, axis, is_inverse=kind[0] == "I").evaluate()
        tensor, is_temporary = target, True
    if kind == "IRFFT":
        tensor = transform_to_real_vectors(lowering, tensor, axes[-1], lengths[-1])
    lowering.bind_results(entry, [tensor])


# -- real vectors ---------------------------------------------------------------------------


def transform_real_vectors(lowering, tensor: Tensor, axis: int) -> BufferTensor:
    """The first half of the spectra, which determines the second one."""
    length, complex_type = tensor.shape[axis], from_mlir_name(COMPLEX_TYPES[tensor.element_type.mlir_name])
    result = lowering.allocate(_replaced(tensor.shape, axis, length // 2 + 1), complex_type)
    if length % 2 == 0:
        AxisTransform(lowering, Pairs(tensor, axis), result, axis, is_inverse=False).evaluate()
        return result

    def element(builder: FunctionBuilder, indices) -> ComplexValue:
        return ComplexValue(tensor.element(builder, indices), builder.constant(0, tensor.element_type))

    numbers = LazyTensor(tensor.shape, complex_type, (tensor,), element, aligned=True)
    AxisTransform(lowering, numbers, FirstElements(result, axis), axis, is_inverse=False).evaluate()
    return result


def transform_to_real_vectors(lowering, tensor: Tensor, axis: int, length: int) -> BufferTensor:
    """The inverse transform for the first half of spectra."""
    shape = _replaced(tensor.shape, axis, length)
    result = lowering.allocate(shape, tensor.element_type.real)
    if length % 2 == 0:
        AxisTransform(lowering, tensor, Pairs(result, axis), axis, is_inverse=True).evaluate()
        return result

    def element(builder: FunctionBuilder, indices) -> ComplexValue:
        """The second half contains the complex conjugates of the first one in reverse order."""
        index = builder.index_as_value(indices[axis])
        is_first, is_mirrored = builder.icmp("eq", index, 0), builder.icmp("sgt", index, length // 2)
        mirrored = builder.index_as_value(builder.index_subtract(length, index))
        position = builder.select(is_mirrored, mirrored, index)
        value = tensor.element(builder, _replaced(indices, axis, position))
        imag = builder.select(is_mirrored, negated(builder, value.imag), value.imag)
        # Real vectors have spectra that begin with a real number, so its imaginary part is ignored.
        return ComplexValue(value.real, builder.select(is_first, builder.constant(0, result.element_type), imag))

    spectrum = LazyTensor(shape, tensor.element_type, (tensor,), element, aligned=False)
    AxisTransform(lowering, spectrum, RealParts(result), axis, is_inverse=True).evaluate()
    return result


def _buffer(tensor) -> BufferTensor | None:
    """The memory that contains a tensor."""
    if isinstance(tensor, Pairs):
        return _buffer(tensor.tensor)
    if isinstance(tensor, LazyTensor):
        return tensor.buffer
    return tensor if isinstance(tensor, BufferTensor) else None


def _replaced(indices: Sequence, axis: int, index: Index) -> list:
    return [*indices[:axis], index, *indices[axis + 1 :]]


class Pairs:
    """Neighbors along an axis of a real tensor are the parts of complex numbers."""

    def __init__(self, tensor: Tensor, axis: int):
        self.tensor, self.axis = tensor, axis
        self.shape, self.element_type = _replaced(tensor.shape, axis, tensor.shape[axis] // 2), tensor.element_type

    def _positions(self, builder: FunctionBuilder, indices: Sequence[Index]) -> list[list[Index]]:
        first = builder.index_multiply(indices[self.axis], 2)
        return [_replaced(indices, self.axis, builder.index_add(first, part)) for part in (0, 1)]

    def element(self, builder: FunctionBuilder, indices: Sequence[Index]) -> ComplexValue:
        real, imag = (self.tensor.element(builder, position) for position in self._positions(builder, indices))
        return ComplexValue(real, imag)

    def store(self, builder: FunctionBuilder, value: ComplexValue, indices: Sequence[Index]) -> None:
        assert isinstance(self.tensor, BufferTensor)
        for part, position in zip((value.real, value.imag), self._positions(builder, indices)):
            self.tensor.store(builder, part, position)


@dataclass(frozen=True)
class FirstElements:
    """Stores the beginning of vectors that are longer than the axis of the tensor."""

    tensor: BufferTensor
    axis: int

    def store(self, builder: FunctionBuilder, value: ComplexValue, indices: list) -> None:
        exists = builder.icmp("slt", builder.index_as_value(indices[self.axis]), self.tensor.shape[self.axis])
        builder.when(exists, lambda: self.tensor.store(builder, value, indices))


@dataclass(frozen=True)
class RealParts:
    """Stores the real parts of complex numbers."""

    tensor: BufferTensor

    def store(self, builder: FunctionBuilder, value: ComplexValue, indices: list) -> None:
        self.tensor.store(builder, value.real, indices)


# -- transforms of all vectors along an axis ------------------------------------------------


class AxisTransform:
    """Transforms all vectors along one axis of a tensor: blocks of several vectors, or one after the other.

    If the source or the target consists of ``Pairs``, the other one contains the first half of the spectra of all
    real numbers.  Source and target may be the same tensor.
    """

    def __init__(self, lowering, source, target, axis: int, is_inverse: bool):
        self.lowering, self.builder = lowering, lowering.builder
        self.source, self.target, self.axis, self.is_inverse = source, target, axis, is_inverse
        self.from_pairs, self.to_pairs = isinstance(source, Pairs), isinstance(target, Pairs)
        self.length: int = (target if self.to_pairs else source).shape[axis]
        self.component: ElementType = source.element_type.real
        number_count = 2 * self.length if self.to_pairs else self.length
        self.scale = self.builder.constant(1 / number_count, self.component) if is_inverse else None
        # A block consists of neighbors along another dimension, which should have enough of them.
        self.outer_shape: list[int] = _replaced(source.shape, axis, 1)
        lanes = register_lanes(self.component)
        self.block_dimension = max(range(len(self.outer_shape)), key=lambda d: (min(self.outer_shape[d], lanes), d))
        self.vector_count = self.outer_shape[self.block_dimension]
        while self.vector_count <= lanes // 2:
            lanes //= 2
        self.lanes = lanes
        array_length = self.length if has_small_factors(self.length) else convolution_length(self.length)
        self.array_bytes = 2 * self.component.byte_size * lanes * array_length
        self.reads_rows, self.writes_rows = self._has_rows(source), self._has_rows(target)
        self.array_count = 1
        if not (self.reads_rows or self.writes_rows):
            distance = source.element_type.byte_size * math.prod(source.shape[axis + 1 :])
            wanted_count = arrays_per_block(lowering, self.array_bytes, distance)
            self.array_count = min(wanted_count, math.ceil(self.vector_count / lanes))
        self.block_count = math.ceil(self.vector_count / (self.array_count * lanes))
        self.block_shape = _replaced(self.outer_shape, self.block_dimension, self.block_count)

    def _has_rows(self, tensor) -> bool:
        """Whether the elements of a vector are next to each other in memory."""
        buffer = _buffer(tensor)
        return buffer is not None and buffer.strides[self.axis] == 1

    def _row(self, tensor, position: Sequence[Index]) -> Value:
        """Address of the first element of a vector."""
        buffer = _buffer(tensor)
        assert buffer is not None
        return buffer.address(self.builder, _replaced(position, self.axis, 0))

    def evaluate(self) -> None:
        parallel, time = self.lowering.parallel, element_count(self.outer_shape) * transform_time(self.length)
        if not self._should_divide_vectors(time):
            self._for_all(self.block_shape, self._transform_block, time)
        elif parallel.has_enough_iterations(element_count(self.outer_shape), time):
            self._for_all(self.outer_shape, self._transform_vector, time)
        else:  # several threads work on one vector after the other
            self.builder.loop_nest(self.outer_shape, self._transform_vector, unroll=False)

    def _should_divide_vectors(self, time: float) -> bool:
        """Whether vectors are transformed one after the other, instead of several at the same time."""
        lanes = register_lanes(self.component)
        if self.length < lanes * lanes:
            return False
        if not self.lowering.parallel.has_enough_iterations(element_count(self.block_shape), time):
            return True
        if not (self.reads_rows or self.writes_rows) and self.vector_count >= lanes:
            return False  # because vectors that are neighbors in memory should be read together
        block_time = LARGE_BLOCK_TIME.value if 2 * self.array_bytes > self.lowering.tile_bytes else 1
        return self.vector_count * DIVIDED_VECTOR_TIME.value < math.ceil(self.vector_count / lanes) * lanes * block_time

    def _for_all(self, shape: Sequence[int], body: Callable[[list], None], time: float) -> None:
        self.lowering.parallel.loop_nest(shape, body, time / math.prod(shape), unroll=False)

    def _store_scaled(self, value: ComplexValue, indices: Sequence[Index]) -> None:
        if self.scale is not None:
            real, imag = (self.builder.binary("fmul", part, self.scale) for part in (value.real, value.imag))
            value = ComplexValue(real, imag)
        self.target.store(self.builder, value, indices)

    def _transform_vector(self, position: list) -> None:
        builder = self.builder

        def load(index: Index) -> ComplexValue:
            return self.source.element(builder, _replaced(position, self.axis, index))

        def load_result(index: Index) -> ComplexValue:
            return self.target.element(builder, _replaced(position, self.axis, index))

        def store_result(index: Index, value: ComplexValue) -> None:
            self.target.store(builder, value, _replaced(position, self.axis, index))

        if self.to_pairs:
            rows = (
                [self._row(t, position) for t in (self.source, self.target)]
                if self.reads_rows and self.writes_rows
                else None
            )
            self._combine_halves(load, store_result, rows)
        transform_vector(
            self.lowering,
            self.length,
            self.is_inverse,
            self.component,
            load_result if self.to_pairs else load,
            lambda index, value: self._store_scaled(value, _replaced(position, self.axis, index)),
        )
        if self.from_pairs:
            rows = [self._row(self.target, position)] * 2 if self.writes_rows else None
            self._combine_halves(load_result, store_result, rows)

    def _transform_block(self, position: list) -> None:
        builder, block, vectors_per_block = self.builder, position[self.block_dimension], self.array_count * self.lanes
        first_vector = builder.index_multiply(block, vectors_per_block)

        def indices(index: Index, vector: Index) -> list[Index]:
            """Position of an element of one of the vectors."""
            vector = builder.index_add(first_vector, vector)
            return _replaced(_replaced(position, self.block_dimension, vector), self.axis, index)

        def transform(count: int) -> None:
            array_count = math.ceil(count / self.lanes)
            source_length, target_length = self.length + self.to_pairs, self.length + self.from_pairs
            with scratch_arrays(self.lowering, self.component, self.lanes, self.length + 1, 2 * array_count) as arrays:
                vectors = VectorBlock(arrays[:array_count], count)
                if self.reads_rows and 2 * source_length >= self.lanes:
                    rows = [self._row(self.source, indices(0, vector)) for vector in range(count)]
                    vectors.fill_from_rows(source_length, rows)
                else:
                    vectors.fill(
                        source_length, lambda index, vector: self.source.element(builder, indices(index, vector))
                    )
                if self.to_pairs:
                    for array in vectors.arrays:
                        self._combine_halves(array.load, array.store, lanes=self.lanes)
                vectors = vectors.transformed(self.lowering, arrays[array_count:], self.length, self.is_inverse)
                if self.from_pairs:
                    for array in vectors.arrays:
                        self._combine_halves(array.load, array.store, lanes=self.lanes)
                if self.writes_rows and 2 * target_length >= self.lanes:
                    rows = [self._row(self.target, indices(0, vector)) for vector in range(count)]
                    vectors.copy_to_rows(target_length, rows, self.scale)
                else:
                    vectors.read(
                        target_length, lambda index, vector, value: self._store_scaled(value, indices(index, vector))
                    )

        for_size_of_block(builder, block, self.vector_count, vectors_per_block, transform)

    def _combine_halves(self, load: Load, store: Store, rows: Sequence[Value] | None = None, lanes: int = 1) -> None:
        """Turn spectra of pairs into the first half of those of all real numbers, or the other way around.

        The spectrum of pairs is ``even + 1j * odd``, where ``even`` and ``odd`` are the spectra of the real numbers
        with even and with odd indices.  That of all numbers is ``even + roots * odd``.  Both terms can be found, as
        the elements at mirrored positions are complex conjugates.

        ``rows`` are the addresses of the source and the target if their elements are next to each other in memory.
        """
        builder, length, component = self.builder, self.length, self.component
        first = load(0)
        terms = (first.real, first.imag) if self.from_pairs else (first.real, load(length).real)
        total, difference = (builder.binary(operation, *terms) for operation in ("fadd", "fsub"))
        if self.from_pairs:
            zero = builder.repeat(builder.constant(0, component), lanes)
            store(0, ComplexValue(total, zero))
            store(length, ComplexValue(difference, zero))
        else:
            store(0, ComplexValue(total, difference))

        def combined(number: ComplexValue, mirrored: ComplexValue, root: ComplexValue) -> list[ComplexValue]:
            image = conjugate(builder, mirrored)
            even = add(builder, number, image)
            odd = times_i(builder, complex_multiply(builder, subtract(builder, number, image), root))
            if self.from_pairs:
                even, odd = (scaled(builder, term, 0.5, component) for term in (even, odd))
            return [add(builder, even, odd), conjugate(builder, subtract(builder, even, odd))]

        def combine(index: Index, root: ComplexValue) -> None:
            position = builder.index_add(index, 1 + neighbor_blocks * neighbors)
            mirrored = builder.index_subtract(length, position)
            values = combined(load(position), load(mirrored), repeated(builder, root, lanes))
            for index, value in zip((position, mirrored), values):
                store(index, value)

        def combine_neighbors(block: Index, root: ComplexValue) -> None:
            assert rows is not None
            position = builder.index_add(builder.index_multiply(block, neighbors), 1)
            mirrored = builder.index_subtract(length + 1 - neighbors, position)
            source, target = ([row(address, index) for index in (position, mirrored)] for address in rows)
            number = load_neighbors(builder, source[0], component, neighbors)
            image = load_neighbors(builder, source[1], component, neighbors, is_reversed=True)
            for pointer, value, is_reversed in zip(target, combined(number, image, root), (False, True)):
                store_neighbors(builder, value, pointer, component, neighbors, is_reversed)

        def row(address: Value, index: Index) -> Value:
            return builder.element_pointer(address, component.llvm, builder.index_multiply(index, 2))

        neighbors = register_lanes(component)
        neighbor_blocks = (length - 1) // (2 * neighbors) if rows else 0  # until both halves meet
        count, time = length // 2, transform_time(length) / 2
        exponents = range(length - 1, length - 1 - count, -1) if self.from_pairs else range(1, count + 1)
        by_blocks, by_elements = exponents[: neighbor_blocks * neighbors], exponents[neighbor_blocks * neighbors :]
        make_roots = functools.partial(UnitRoots, builder, length=2 * length, component=component)
        if by_blocks:
            make_roots(by_blocks, lanes=neighbors).for_all(self.lowering.parallel, combine_neighbors, time)
        if by_elements:
            make_roots(by_elements).for_all(self.lowering.parallel, combine, time)
