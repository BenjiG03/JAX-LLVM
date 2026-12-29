"""Compile-time representations of tensors.

While a function is lowered, every tensor is one of:

* ``ScalarTensor``  - rank 0, held in an LLVM register,
* ``UniformTensor`` - all elements equal to one scalar (e.g. a broadcast constant),
* ``BufferTensor``  - a strided view of memory,
* ``LazyTensor``    - an element expression that is evaluated when needed, which
  is how chains of elementwise operations are fused into a single loop.  This
  includes ``PiecewiseTensor`` for arrays that are joined together or padded.

Reference counts mirror the lifetime of values in the program.  They decide
when memory can be reused and when an update can be performed in place.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence, Set
from typing import Any, overload

from ..constants import constant, size_constant
from ..element_types import ElementType
from .ir_builder import FunctionBuilder, Index, Value
from .llvm_module import register_type


class ComplexValue:
    """A complex number held as two registers."""

    __slots__ = ("real", "imag")

    def __init__(self, real: Value, imag: Value):
        self.real = real
        self.imag = imag


Element = Any  # a Value, or a ComplexValue if the element type is complex

# Rough estimates in nanoseconds, which decide what is worth running in parallel.
SIMPLE_OPERATION_TIME = constant(
    "tensors.simple_operation_time", 0.05, (0.001, 10), "ns for an addition or another simple operation"
)
MEMORY_TIME_PER_BYTE = constant("tensors.memory_time_per_byte", 0.0125, (0.0001, 1), "ns for reading or writing a byte")

STACK_ARRAY_LIMIT = size_constant(
    "tensors.stack_array_limit",
    1024,
    (64, 64 << 10),
    "of arrays that live on the stack, so that LLVM can keep them in registers",
)


class LinearIndex:
    """A row-major position into a tensor, used instead of one index per dimension."""

    __slots__ = ("index",)

    def __init__(self, index: Index):
        self.index = index


Indices = list | LinearIndex

# Chooses memory for a tensor (or None); the argument lists memory that can be overwritten.
Destination = Callable[[Collection["Storage"]], "BufferTensor | None"]


def row_major_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides, stride = [], 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


def element_count(shape: Sequence[int]) -> int:
    count = 1
    for size in shape:
        count *= size
    return count


def _index_key(indices: Indices) -> tuple:
    if isinstance(indices, LinearIndex):
        index = indices.index
        return ("linear", index if isinstance(index, int) else index.name)
    return tuple(index if isinstance(index, int) else index.name for index in indices)


class Storage:
    """A region of memory together with its compile-time ownership state.

    ``reference_count`` counts the tensors that may still read the memory;
    ``pins`` keep it alive without reading it (e.g. loop-carried state while
    the loop body is being lowered).  If the program only finds out at run time
    which of several storages this is, ``candidates`` lists all of them.

    ``shared_by`` is a loop whose iterations update different elements of the
    memory at the same time.  They must not store any other elements, not even
    with the values that they have read there before.
    """

    __slots__ = (
        "pointer",
        "byte_size",
        "reference_count",
        "was_used",
        "pins",
        "on_free",
        "shared_by",
        "_other_aliases",
    )

    def __init__(
        self,
        pointer: Value,
        byte_size: int,
        on_free: Callable | None = None,
        candidates: Iterable[Storage] = (),
        shared_by=None,
    ):
        self.pointer = pointer
        self.byte_size = byte_size
        self.reference_count = 0
        self.was_used = False  # whether it has ever contained a tensor
        self.pins = 0
        self.on_free = on_free
        self.shared_by = shared_by
        self._other_aliases: frozenset[Storage] = frozenset().union(*(storage.aliases for storage in candidates))

    @property
    def aliases(self) -> frozenset[Storage]:
        """All storages that may be the same memory, including this one."""
        return self._other_aliases | {self}

    @property
    def is_unused(self) -> bool:
        return self.reference_count == 0 and self.pins == 0

    def retain(self) -> None:
        self.reference_count += 1
        self.was_used = True

    def release(self) -> None:
        assert self.reference_count > 0
        self.reference_count -= 1
        self._free_if_unused()

    def pin(self) -> None:
        self.pins += 1
        self.was_used = True

    def unpin(self) -> None:
        assert self.pins > 0
        self.pins -= 1
        self._free_if_unused()

    def _free_if_unused(self) -> None:
        if self.is_unused and self.on_free is not None:
            self.on_free(self)


class Tensor:
    """Base class; ``element`` returns the register value at ``indices``."""

    is_cheap = True  # evaluating an element costs at most a load
    is_linear = True  # can be evaluated with a LinearIndex
    depth = 0  # nesting depth of deferred computations
    time_per_element = 0.0  # estimate in nanoseconds, without the operands

    def __init__(self, shape: Sequence[int], element_type: ElementType):
        self.shape = tuple(shape)
        self.element_type = element_type
        self.reference_count = 0

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return element_count(self.shape)

    @property
    def has_seams(self) -> bool:
        """Whether elements come from different places, see ``PiecewiseTensor``."""
        return False

    def element(self, builder: FunctionBuilder, indices: Indices) -> Element:
        raise NotImplementedError

    # -- lifetime -------------------------------------------------------------

    def retain(self) -> None:
        self.reference_count += 1
        if self.reference_count == 1:
            self._acquire()

    def release(self) -> None:
        self.reference_count -= 1
        if self.reference_count == 0:
            self._dispose()

    def _acquire(self) -> None:
        pass

    def _dispose(self) -> None:
        pass

    # -- memory dependencies ----------------------------------------------------

    def storages(self) -> Set[Storage]:
        """All memory this tensor reads when evaluated."""
        return frozenset()

    def unaligned_storages(self) -> Set[Storage]:
        """Memory read at a position other than the evaluated index."""
        return frozenset()


class ScalarTensor(Tensor):
    def __init__(self, element_type: ElementType, value: Element):
        super().__init__((), element_type)
        self.value = value

    def element(self, builder: FunctionBuilder, indices: Indices) -> Element:
        return self.value


class UniformTensor(Tensor):
    def __init__(self, shape: Sequence[int], scalar: ScalarTensor):
        super().__init__(shape, scalar.element_type)
        self.scalar = scalar

    def element(self, builder: FunctionBuilder, indices: Indices) -> Element:
        return self.scalar.value


class BufferTensor(Tensor):
    """A strided view of a storage; strides and offset are counted in elements."""

    def __init__(
        self,
        storage: Storage,
        shape: Sequence[int],
        element_type: ElementType,
        offset: Index = 0,
        strides: Sequence[int] | None = None,
        writable: bool = True,
    ):
        super().__init__(shape, element_type)
        self.storage = storage
        self.writable = writable  # whether the program owns this memory and may overwrite it
        self.offset = offset
        self.strides = tuple(row_major_strides(shape) if strides is None else strides)
        expected = row_major_strides(shape)
        self.is_contiguous = all(
            size == 1 or stride == packed for size, stride, packed in zip(self.shape, self.strides, expected)
        )
        self.is_linear = self.is_contiguous
        self.time_per_element = MEMORY_TIME_PER_BYTE.value * element_type.byte_size

    def covers_storage(self) -> bool:
        """Whether this view is the storage itself, so it may be updated in place."""
        return (
            isinstance(self.offset, int)
            and self.offset == 0
            and self.is_contiguous
            and self.size * self.element_type.byte_size == self.storage.byte_size
        )

    def with_shape(self, shape: Sequence[int]) -> BufferTensor:
        """The same elements in row-major order, which have to be next to each other in memory."""
        assert self.is_contiguous and element_count(shape) == self.size
        return BufferTensor(self.storage, shape, self.element_type, self.offset, writable=self.writable)

    def position(self, builder: FunctionBuilder, indices: Indices) -> Index:
        if isinstance(indices, LinearIndex):
            return builder.index_add(self.offset, indices.index)
        return builder.linear_index(indices, self.strides, self.offset)

    def pointer_to(self, builder: FunctionBuilder, position: Index) -> Value:
        components = 2 if self.element_type.is_complex else 1
        return builder.element_pointer(
            self.storage.pointer, self.element_type.memory, builder.index_multiply(position, components)
        )

    def address(self, builder: FunctionBuilder, indices: Indices) -> Value:
        return self.pointer_to(builder, self.position(builder, indices))

    def element(self, builder: FunctionBuilder, indices: Indices) -> Element:
        return load_element(builder, self.element_type, self.address(builder, indices))

    def store(self, builder: FunctionBuilder, value: Element, indices: Indices) -> None:
        if isinstance(value, ComplexValue):
            value = ComplexValue(builder.without_masked_store(value.real), builder.without_masked_store(value.imag))
        else:
            value = builder.without_masked_store(value)
        store_element(builder, self.element_type, value, self.address(builder, indices))

    def _acquire(self) -> None:
        self.storage.retain()

    def _dispose(self) -> None:
        self.storage.release()

    def storages(self) -> Set[Storage]:
        return self.storage.aliases

    def unaligned_storages(self) -> Set[Storage]:
        return frozenset() if self.covers_storage() else self.storage.aliases


class InterleavedTensor(BufferTensor):
    """Several arrays of the same shape, whose elements alternate in memory.

    An element is a SIMD register with those of all arrays, or simply a number
    if there is only one array.
    """

    def __init__(self, arrays: BufferTensor):
        """The last dimension numbers the arrays."""
        *shape, self.lanes = arrays.shape
        *strides, distance = arrays.strides
        assert distance == 1 or self.lanes == 1
        super().__init__(arrays.storage, shape, arrays.element_type, arrays.offset, strides, arrays.writable)

    @classmethod
    def of_one(cls, array: BufferTensor) -> InterleavedTensor:
        shape, strides = [*array.shape, 1], [*array.strides, 1]
        return cls(BufferTensor(array.storage, shape, array.element_type, array.offset, strides, array.writable))

    def element(self, builder: FunctionBuilder, indices: Indices) -> Element:
        return load_element(builder, self.element_type, self.address(builder, indices), self.lanes)

    def transposed(self) -> InterleavedTensor:
        return self._view(self.shape[::-1], self.strides[::-1])

    def column(self, builder: FunctionBuilder, number: Index) -> InterleavedTensor:
        """One column of each matrix, as a matrix with a single one."""
        offset = builder.index_add(self.offset, builder.index_multiply(number, self.strides[1]))
        return self._view([self.shape[0], 1], self.strides, offset)

    def _view(self, shape: Sequence[int], strides: Sequence[int], offset: Index | None = None) -> InterleavedTensor:
        offset = self.offset if offset is None else offset
        arrays = [*shape, self.lanes], self.element_type, offset, [*strides, 1], self.writable
        return InterleavedTensor(BufferTensor(self.storage, *arrays))


class LazyTensor(Tensor):
    """An unevaluated element expression over ``operands``.

    ``aligned`` states that element ``i`` only depends on elements ``i`` of the
    operands.  Once materialized, the tensor simply reads its buffer.
    """

    def __init__(
        self,
        shape: Sequence[int],
        element_type: ElementType,
        operands: Sequence[Tensor],
        compute: Callable[[FunctionBuilder, Any], Element],  # receives a LinearIndex only if ``is_linear``
        aligned: bool,
        is_cheap: bool = False,
        is_linear: bool = False,
        time_per_element: float | None = None,
    ):
        super().__init__(shape, element_type)
        self.time_per_element = SIMPLE_OPERATION_TIME.value if time_per_element is None else time_per_element
        self.operands = tuple(operands)
        self.compute = compute
        self.aligned = aligned
        self.is_cheap = is_cheap
        self.is_linear = is_linear
        self.depth = 1 + max((operand.depth for operand in self.operands), default=0)
        self._contains_seams = any(operand.has_seams for operand in self.operands)
        self.buffer: BufferTensor | None = None
        self.is_shared = False  # whether to store it as soon as a loop needs it, see ``shared_results``
        self.region_depth: int | None = None  # loop/branch nesting of the defining operation
        self.destination: Destination | None = None  # where the result should be stored

    @property
    def has_seams(self) -> bool:
        # Operands may have been stored in the meantime.
        return self._contains_seams and any(isinstance(other, PiecewiseTensor) for other in computation_graph([self]))

    def element(self, builder: FunctionBuilder, indices: Indices) -> Element:
        """Computes an element, starting with the innermost expressions to avoid a deep recursion."""
        if self.buffer is not None:
            return self.buffer.element(builder, indices)
        index_key, memo = _index_key(indices), builder.memo
        pending = [self]
        while pending:
            tensor = pending[-1]
            missing = [
                operand
                for operand in (tensor.operands if tensor.aligned else ())
                if isinstance(operand, LazyTensor) and operand.buffer is None and (id(operand), index_key) not in memo
            ]
            pending += missing
            if not missing:
                pending.pop()
                if (id(tensor), index_key) not in memo:
                    # The tensor itself is stored too, so its id cannot be recycled.
                    memo[id(tensor), index_key] = (tensor.compute(builder, indices), tensor)
        return memo[id(self), index_key][0]

    def _attach_buffer(self, buffer: BufferTensor) -> Sequence[Tensor]:
        """See ``attach_buffers``; returns the operands that have to be released."""
        operands, self.operands = self.operands, ()
        self.buffer = buffer
        self.compute = buffer.element  # forgets what the previous function refers to
        self.destination = None
        self.is_cheap = True
        self.is_linear = True
        self.depth = 0
        if self.reference_count == 0:
            return ()
        buffer.retain()
        return operands

    def _acquire(self) -> None:
        if self.buffer is not None:
            self.buffer.retain()
        for operand in self.operands:
            operand.retain()

    def _dispose(self) -> None:
        if self.buffer is not None:
            self.buffer.release()
        for operand in self.operands:
            operand.release()

    def storages(self) -> Set[Storage]:
        buffers = (tensor for tensor in computation_graph([self]) if isinstance(tensor, BufferTensor))
        return frozenset().union(*(buffer.storage.aliases for buffer in buffers))

    def unaligned_storages(self) -> Set[Storage]:
        result: set[Storage] = set()
        for tensor in aligned_graph([self]):
            if not isinstance(tensor, LazyTensor):
                result |= tensor.unaligned_storages()
            elif not tensor.aligned:
                result |= tensor.storages()
        return result


class PiecewiseTensor(LazyTensor):
    """Tensors that follow each other along an axis and are cheap to evaluate.

    The code is simple if loops over the elements are divided at the seams.
    Otherwise, it has to choose one of the parts at run time.
    """

    def __init__(self, shape: Sequence[int], element_type: ElementType, parts: Sequence[Tensor], axis: int):
        times = [sum(tensor.time_per_element for tensor in computation_graph([part])) for part in parts]
        super().__init__(
            shape,
            element_type,
            parts,
            self._read_one_part,
            aligned=False,
            is_cheap=all(part.is_cheap for part in parts),
            time_per_element=max(times) - sum(times),  # only one of the parts is evaluated
        )
        self._contains_seams = True
        self.axis = axis
        self.starts = list(itertools.accumulate((part.shape[axis] for part in parts[:-1]), initial=0))

    def _read_one_part(self, builder: FunctionBuilder, indices: Indices) -> Element:
        assert not isinstance(indices, LinearIndex)
        axis, index = self.axis, indices[self.axis]
        low, high = builder.range_of(index) or (0, self.shape[axis] - 1)
        parts = [
            (start, resolved(part))
            for start, part in zip(self.starts, self.operands)
            if start <= high and low < start + part.shape[axis]
        ]
        views = [part for _, part in parts if isinstance(part, BufferTensor)]
        share_memory = len(views) == len(parts) and all(
            view.storage is views[0].storage and view.strides == views[0].strides for view in views
        )
        array_count = sum(not isinstance(part, UniformTensor) for _, part in parts)
        for start, _ in parts[1:]:
            builder.report_seam(index, start, is_disturbing=array_count > 1 and not share_memory)

        def choose(candidates: Sequence[Element]) -> Element:
            """The candidate for the part to which the index belongs."""
            chosen = candidates[-1]
            for (start, _), candidate in zip(parts[:0:-1], candidates[-2::-1]):
                chosen = select(builder, builder.icmp("slt", index, start), candidate, chosen)
            return chosen

        if share_memory:  # the parts only differ in how far their elements are from those of the memory
            storage, strides = views[0].storage, views[0].strides
            offsets = [builder.index_add(view.offset, -start * strides[axis]) for (start, _), view in zip(parts, views)]
            offset = offsets[0] if len(parts) == 1 else choose([builder.index_as_value(offset) for offset in offsets])
            return BufferTensor(storage, self.shape, self.element_type, offset, strides).element(builder, indices)
        elements = []
        for start, part in parts:
            position, size = builder.index_add(index, -start), part.shape[axis]
            if low < start:
                position = builder.index_max(position, 0)
            if high >= start + size:
                position = builder.index_min(position, size - 1)
            elements.append(part.element(builder, [*indices[:axis], position, *indices[axis + 1 :]]))
        return choose(elements)


class RearrangedTensor(LazyTensor):
    """An array whose dimensions have another order than those of its operand; dimension ``i`` was ``permutation[i]``.

    The operand can also be a view of memory where the elements have another
    order.  Loops over all elements may copy such arrays first, see
    ``transposition``.
    """

    def __init__(self, operand: Tensor, permutation: Sequence[int]):
        def compute(builder: FunctionBuilder, indices: Indices) -> Element:
            assert not isinstance(indices, LinearIndex)
            operand_indices: list[Index] = [0] * len(permutation)
            for dimension, operand_dimension in enumerate(permutation):
                operand_indices[operand_dimension] = indices[dimension]
            return operand.element(builder, operand_indices)

        super().__init__(
            [operand.shape[dimension] for dimension in permutation],
            operand.element_type,
            [operand],
            compute,
            aligned=list(permutation) == sorted(permutation),
            is_cheap=operand.is_cheap,
        )
        self.permutation = tuple(permutation)

    @property
    def strides(self) -> tuple[int, ...]:
        """Distances between the elements in memory if the operand is stored."""
        operand = resolved(self.operands[0])
        strides = operand.strides if isinstance(operand, BufferTensor) else row_major_strides(operand.shape)
        return tuple(strides[dimension] for dimension in self.permutation)


def computation_graph(
    tensors: Iterable[Tensor], includes_operands: Callable[[LazyTensor], bool] = lambda tensor: True
) -> Iterator[Tensor]:
    """Every tensor from which others are computed, once; optionally without the operands of some of them."""
    visited, pending = set(), list(tensors)
    while pending:
        tensor = resolved(pending.pop())
        if id(tensor) not in visited:
            visited.add(id(tensor))
            yield tensor
            if isinstance(tensor, LazyTensor) and includes_operands(tensor):
                pending += tensor.operands


def aligned_graph(tensors: Iterable[Tensor]) -> Iterator[Tensor]:
    """The part of the computation graph whose elements are needed at the same index as those of ``tensors``."""
    return computation_graph(tensors, lambda tensor: tensor.aligned)


def attach_buffers(tensors: Sequence[LazyTensor], buffers: Sequence[BufferTensor]) -> None:
    """Replace deferred computations by memory holding their results."""
    operands = [tensor._attach_buffer(buffer) for tensor, buffer in zip(tensors, buffers)]
    for operand in itertools.chain(*operands):  # not earlier, because their memory may belong to the results now
        operand.release()


def replaceable_storages(results: Sequence[LazyTensor]) -> list[Storage]:
    """Memory of operands that nobody needs any more after one loop has computed ``results``.

    It can hold results of the same size, because an element of these operands
    is only needed for the elements of the results with the same index.
    """
    identities = {id(result) for result in results}
    references: Counter = Counter()  # from tensors that are given up
    readers: dict[Storage, list[BufferTensor]] = {}
    pending = [operand for result in results if result.reference_count for operand in result.operands]
    while pending:
        tensor = pending.pop()
        references[id(tensor)] += 1
        if references[id(tensor)] < tensor.reference_count or id(tensor) in identities:
            continue
        if isinstance(tensor, BufferTensor):
            readers.setdefault(tensor.storage, []).append(tensor)
        elif isinstance(tensor, LazyTensor):
            pending += tensor.operands if tensor.buffer is None else [tensor.buffer]
    candidates = [
        storage
        for storage, tensors in readers.items()
        if len(tensors) == storage.reference_count and all(t.writable and t.covers_storage() for t in tensors)
    ]
    if candidates:
        needed_elsewhere = set().union(*(result.unaligned_storages() for result in results))
        candidates = [s for s in candidates if s not in needed_elsewhere and s.shared_by is None]
    return candidates


def load_element(builder: FunctionBuilder, element_type: ElementType, pointer: Value, lanes: int = 1) -> Element:
    """An element, or a SIMD register with several neighboring ones."""
    alignment = element_type.component_bytes
    if lanes > 1:
        return builder.load(register_type(element_type.memory, lanes), pointer, alignment)
    if element_type.is_complex:
        imaginary_pointer = builder.element_pointer(pointer, element_type.memory, 1)
        return ComplexValue(
            builder.load(element_type.memory, pointer, alignment),
            builder.load(element_type.memory, imaginary_pointer, alignment),
        )
    value = builder.load(element_type.memory, pointer, alignment)
    return builder.cast("trunc", value, element_type.llvm)  # only booleans have another type in memory


def select(builder: FunctionBuilder, condition: Value, if_true: Element, if_false: Element) -> Element:
    if isinstance(if_true, ComplexValue):
        return ComplexValue(
            builder.select(condition, if_true.real, if_false.real),
            builder.select(condition, if_true.imag, if_false.imag),
        )
    return builder.select(condition, if_true, if_false)


def store_element(builder: FunctionBuilder, element_type: ElementType, value: Element, pointer: Value) -> None:
    alignment = element_type.component_bytes
    if isinstance(value, ComplexValue):
        builder.store(value.real, pointer, alignment)
        builder.store(value.imag, builder.element_pointer(pointer, element_type.memory, 1), alignment)
        return
    if element_type.is_bool:
        value = builder.cast("zext", value, element_type.memory)
    builder.store(value, pointer, alignment)


# -- views -------------------------------------------------------------------
#
# Views never copy.  Reading through a view of a deferred computation evaluates
# it at remapped indices; callers materialize the operand first when that would
# repeat work.


def _remapped(tensor: Tensor, shape: Sequence[int], map_indices: Callable) -> LazyTensor:
    def compute(builder: FunctionBuilder, indices: Indices) -> Element:
        return tensor.element(builder, map_indices(builder, indices))

    return LazyTensor(shape, tensor.element_type, [tensor], compute, aligned=False, is_cheap=tensor.is_cheap)


def read_only(tensor: Tensor) -> Tensor:
    """The same tensor for code that may not update it in place."""
    if isinstance(tensor, BufferTensor):
        return BufferTensor(
            tensor.storage, tensor.shape, tensor.element_type, tensor.offset, tensor.strides, writable=False
        )
    return tensor


def resolved(tensor: Tensor) -> Tensor:
    """Look through lazy tensors that already live in memory."""
    if isinstance(tensor, LazyTensor) and tensor.buffer is not None:
        return tensor.buffer
    return tensor


def _uniform_scalar(tensor: Tensor) -> ScalarTensor | None:
    if isinstance(tensor, ScalarTensor):
        return tensor
    if isinstance(tensor, UniformTensor):
        return tensor.scalar
    return None


def broadcast_view(tensor: Tensor, shape: Sequence[int], dimensions: Sequence[int]) -> Tensor:
    """``broadcast_in_dim``: operand dimension ``i`` becomes output dimension ``dimensions[i]``."""
    tensor = resolved(tensor)
    if tensor.shape == tuple(shape) and list(dimensions) == sorted(dimensions):
        return tensor
    scalar = _uniform_scalar(tensor)
    if scalar is not None:
        return UniformTensor(shape, scalar)
    if isinstance(tensor, BufferTensor):
        strides = [0] * len(shape)
        for operand_dimension, output_dimension in enumerate(dimensions):
            if tensor.shape[operand_dimension] == shape[output_dimension]:
                strides[output_dimension] = tensor.strides[operand_dimension]
        return BufferTensor(tensor.storage, shape, tensor.element_type, tensor.offset, strides, tensor.writable)

    def map_indices(builder, indices):
        return [
            indices[output_dimension] if tensor.shape[operand_dimension] == shape[output_dimension] else 0
            for operand_dimension, output_dimension in enumerate(dimensions)
        ]

    return _remapped(tensor, shape, map_indices)


@overload
def transpose_view(tensor: BufferTensor, permutation: Sequence[int]) -> BufferTensor: ...
@overload
def transpose_view(tensor: Tensor, permutation: Sequence[int]) -> Tensor: ...
def transpose_view(tensor, permutation):
    """Output dimension ``i`` is operand dimension ``permutation[i]``."""
    tensor = resolved(tensor)
    if list(permutation) == sorted(permutation):
        return tensor
    shape = [tensor.shape[dimension] for dimension in permutation]
    if isinstance(tensor, UniformTensor):
        return UniformTensor(shape, tensor.scalar)
    if isinstance(tensor, BufferTensor):
        strides = [tensor.strides[dimension] for dimension in permutation]
        return BufferTensor(tensor.storage, shape, tensor.element_type, tensor.offset, strides, tensor.writable)
    if isinstance(tensor, RearrangedTensor):
        return transpose_view(tensor.operands[0], [tensor.permutation[dimension] for dimension in permutation])
    return RearrangedTensor(tensor, permutation)


@overload
def slice_view(
    builder: FunctionBuilder, tensor: BufferTensor, starts: Sequence[Index], shape: Sequence[int], steps: Sequence[int]
) -> BufferTensor: ...
@overload
def slice_view(
    builder: FunctionBuilder, tensor: Tensor, starts: Sequence[Index], shape: Sequence[int], steps: Sequence[int]
) -> Tensor: ...
def slice_view(builder, tensor, starts, shape, steps):
    """Elements ``starts + index * steps``; ``starts`` may be runtime values."""
    tensor = resolved(tensor)
    if isinstance(tensor, UniformTensor):
        return UniformTensor(shape, tensor.scalar)
    if isinstance(tensor, BufferTensor):
        offset = builder.linear_index(starts, tensor.strides, tensor.offset)
        strides = [stride * step for stride, step in zip(tensor.strides, steps)]
        return BufferTensor(tensor.storage, shape, tensor.element_type, offset, strides, tensor.writable)

    def map_indices(element_builder, indices):
        return [
            element_builder.index_add(start, element_builder.index_multiply(index, step))
            for start, index, step in zip(starts, indices, steps)
        ]

    return _remapped(tensor, shape, map_indices)


@overload
def range_view(
    builder: FunctionBuilder, tensor: BufferTensor, dimension: int, start: Index, size: int
) -> BufferTensor: ...
@overload
def range_view(builder: FunctionBuilder, tensor: Tensor, dimension: int, start: Index, size: int) -> Tensor: ...
def range_view(builder, tensor, dimension, start, size):
    """The elements from ``start`` to ``start + size`` in one dimension."""
    starts: list[Index] = [0] * tensor.rank
    shape = list(tensor.shape)
    starts[dimension], shape[dimension] = start, size
    return slice_view(builder, tensor, starts, shape, [1] * tensor.rank)


def reverse_view(builder: FunctionBuilder, tensor: Tensor, dimensions: Sequence[int]) -> Tensor:
    starts = [size - 1 if axis in dimensions else 0 for axis, size in enumerate(tensor.shape)]
    steps = [-1 if axis in dimensions else 1 for axis in range(tensor.rank)]
    if any(size == 0 for size in tensor.shape):
        starts = [0] * tensor.rank
    return slice_view(builder, tensor, starts, tensor.shape, steps)


def reshape_view(tensor: Tensor, shape: Sequence[int]) -> Tensor | None:
    """Reinterpret in row-major order, or None if that needs a contiguous copy first."""
    tensor = resolved(tensor)
    shape = tuple(shape)
    if tensor.shape == shape:
        return tensor
    scalar = _uniform_scalar(tensor)
    if scalar is not None:
        return UniformTensor(shape, scalar) if shape else scalar
    if isinstance(tensor, BufferTensor):
        strides = _reshaped_strides(tensor, shape)
        if strides is None:
            return None
        return BufferTensor(tensor.storage, shape, tensor.element_type, tensor.offset, strides, tensor.writable)
    if _without_unit_dimensions(tensor.shape) == _without_unit_dimensions(shape):
        kept_outputs = [axis for axis, size in enumerate(shape) if size != 1]
        kept_operands = [axis for axis, size in enumerate(tensor.shape) if size != 1]

        def map_indices(builder, indices):
            operand_indices = [0] * tensor.rank
            for operand_axis, output_axis in zip(kept_operands, kept_outputs):
                operand_indices[operand_axis] = indices[output_axis]
            return operand_indices

    elif tensor.is_linear:
        packed_strides = row_major_strides(shape)

        def map_indices(builder, indices):
            return LinearIndex(builder.linear_index(indices, packed_strides))

    else:
        return None
    result = _remapped(tensor, shape, map_indices)
    if tensor.is_linear:
        result.compute = _linear_aware(tensor, result.compute)
        result.is_linear = True
    return result


def _linear_aware(tensor: Tensor, compute: Callable) -> Callable:
    """Reshapes keep the row-major position, so linear evaluation passes straight through."""

    def element(builder: FunctionBuilder, indices: Indices) -> Element:
        return tensor.element(builder, indices) if isinstance(indices, LinearIndex) else compute(builder, indices)

    return element


def _without_unit_dimensions(shape: Sequence[int]) -> tuple[int, ...]:
    return tuple(size for size in shape if size != 1)


def _reshaped_strides(tensor: BufferTensor, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    """Strides that view ``tensor`` with a new shape without copying, if they exist.

    Both shapes are split into the smallest groups of dimensions with equal
    products; the dimensions within a group of the old shape must be contiguous.
    """
    if tensor.is_contiguous or tensor.size == 0:
        return row_major_strides(shape)
    old = [(size, stride) for size, stride in zip(tensor.shape, tensor.strides) if size != 1]
    new = [size for size in shape if size != 1]
    new_strides: list[int] = []
    old_position = new_position = 0
    while old_position < len(old):
        old_end, new_end = old_position + 1, new_position + 1
        old_product, new_product = old[old_position][0], new[new_position]
        while old_product != new_product:
            if old_product < new_product:
                old_product *= old[old_end][0]
                old_end += 1
            else:
                new_product *= new[new_end]
                new_end += 1
        for (_, outer_stride), (size, stride) in zip(old[old_position:old_end], old[old_position + 1 : old_end]):
            if outer_stride != size * stride:
                return None
        innermost_stride = old[old_end - 1][1]
        new_strides += [innermost_stride * stride for stride in row_major_strides(new[new_position:new_end])]
        old_position, new_position = old_end, new_end
    remaining = iter(new_strides)
    return tuple(next(remaining) if size != 1 else 0 for size in shape)
