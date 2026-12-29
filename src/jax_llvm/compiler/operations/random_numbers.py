"""Random bits from Philox4x32-10 and ThreeFry2x32-20, exactly as XLA generates them on CPUs."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...constants import constant
from ...element_types import ElementType, from_mlir_name
from .. import mlir_reader as reader
from ..ir_builder import FunctionBuilder, Value
from ..registry import lowers
from ..tensors import BufferTensor, LazyTensor, Tensor, element_count, row_major_strides, slice_view

PHILOX_MULTIPLIERS = 0xD2511F53, 0xCD9E8D57
PHILOX_KEY_INCREMENTS = 0x9E3779B9, 0xBB67AE85
PHILOX_ROUNDS = 10
THREEFRY_ROTATIONS = (13, 15, 26, 6), (17, 29, 16, 24)
THREEFRY_PARITY = 0x1BD11BDA
THREEFRY_ROUND_GROUPS = 5
TIME_PER_BLOCK = constant("random_numbers.time_per_block", 2.0, (0.01, 100), "ns for a block of random bits")


def _word(number: int) -> Value:
    return Value("i32", str(number))


def _split(builder: FunctionBuilder, value: Value) -> list[Value]:
    """Lower and upper half of a 64-bit integer."""
    upper = builder.binary("lshr", value, Value("i64", "32"))
    return [builder.cast("trunc", value, "i32"), builder.cast("trunc", upper, "i32")]


def _join(builder: FunctionBuilder, lower: Value, upper: Value) -> Value:
    lower, upper = builder.cast("zext", lower, "i64"), builder.cast("zext", upper, "i64")
    return builder.binary("or", lower, builder.binary("shl", upper, Value("i64", "32")))


def _philox(builder: FunctionBuilder, counter: Sequence[Value], key: Sequence[Value]) -> Sequence[Value]:
    """Turn a counter of four 32-bit words into as many random words."""
    for _ in range(PHILOX_ROUNDS):
        products = []
        for word, multiplier in zip(counter[::2], PHILOX_MULTIPLIERS):
            wide = builder.binary("mul", builder.cast("zext", word, "i64"), Value("i64", str(multiplier)))
            products.append(_split(builder, wide))
        (low0, high0), (low1, high1) = products
        first = builder.binary("xor", builder.binary("xor", high1, counter[1]), key[0])
        third = builder.binary("xor", builder.binary("xor", high0, counter[3]), key[1])
        counter = first, low1, third, low0
        key = [builder.binary("add", word, _word(step)) for word, step in zip(key, PHILOX_KEY_INCREMENTS)]
    return counter


def _threefry(builder: FunctionBuilder, counter: Sequence[Value], key: Sequence[Value]) -> Sequence[Value]:
    """Turn a counter of two 32-bit words into as many random words."""

    def add(x: Value, y: Value) -> Value:
        return builder.binary("add", x, y)

    def xor(x: Value, y: Value) -> Value:
        return builder.binary("xor", x, y)

    keys = [*key, xor(xor(key[0], key[1]), _word(THREEFRY_PARITY))]
    first, second = add(counter[0], keys[0]), add(counter[1], keys[1])
    for group in range(1, THREEFRY_ROUND_GROUPS + 1):
        for rotation in THREEFRY_ROTATIONS[(group - 1) % 2]:
            first = add(first, second)
            second = xor(builder.call("i32", "llvm.fshl.i32", [second, second, _word(rotation)]), first)
        first = add(first, keys[group % 3])
        second = add(add(second, keys[(group + 1) % 3]), _word(group))
    return first, second


def _philox_numbers(
    lowering, key: Value, counter: Value, shape: Sequence[int], element_type: ElementType
) -> tuple[Tensor, int]:
    """Random integers and the number of counter values spent on them."""
    builder = lowering.builder
    numbers_per_block = 2 if element_type.bit_width == 64 else 4
    count = element_count(shape)
    block_count = -(-count // numbers_per_block)
    blocks = lowering.allocate((block_count, numbers_per_block), element_type)
    key_words = _split(builder, key)

    def fill_block(indices: list) -> None:
        # The key is also the upper half of the 128-bit counter.
        lower = builder.binary("add", counter, builder.index_as_value(indices[0]))
        carry = builder.cast("zext", builder.icmp("ult", lower, counter), "i64")
        upper = builder.binary("add", key, carry)
        numbers = _philox(builder, [*_split(builder, lower), *_split(builder, upper)], key_words)
        if element_type.bit_width == 64:
            numbers = [_join(builder, *numbers[:2]), _join(builder, *numbers[2:])]
        for position, number in enumerate(numbers):
            blocks.store(builder, builder.cast("trunc", number, element_type.llvm), [*indices, position])

    lowering.parallel.loop_nest((block_count,), fill_block, TIME_PER_BLOCK.value)
    return BufferTensor(blocks.storage, shape, element_type), block_count


def _threefry_numbers(
    lowering, key: Value, counter: Value, shape: Sequence[int], element_type: ElementType
) -> tuple[Tensor, int]:
    """Random integers and the number of counter values spent on them.

    XLA halves the first dimension with an even size, or else the largest one,
    since every counter value yields two 32-bit numbers.
    """
    builder = lowering.builder
    halved = None
    if element_type.bit_width < 64 and shape:
        even = [dimension for dimension, size in enumerate(shape) if size % 2 == 0]
        halved = even[0] if even else shape.index(max(shape))
    block_shape = [(size + 1) // 2 if dimension == halved else size for dimension, size in enumerate(shape)]
    padded_shape = [2 * size if dimension == halved else size for dimension, size in enumerate(block_shape)]
    padded = lowering.allocate(padded_shape, element_type)
    key_words = _split(builder, key)

    def fill_block(indices: list) -> None:
        position = builder.linear_index(indices, row_major_strides(block_shape))
        block_counter = builder.binary("add", counter, builder.index_as_value(position))
        words = _threefry(builder, _split(builder, block_counter), key_words)
        if halved is None:
            number = _join(builder, *words)
            padded.store(builder, builder.cast("trunc", number, element_type.llvm), indices)
            return
        for offset, word in enumerate(words):
            target = list(indices)
            target[halved] = builder.index_add(builder.index_multiply(indices[halved], 2), offset)
            padded.store(builder, builder.cast("trunc", word, element_type.llvm), target)

    lowering.parallel.loop_nest(block_shape, fill_block, TIME_PER_BLOCK.value)
    return slice_view(builder, padded, [0] * len(shape), shape, [1] * len(shape)), math.prod(block_shape)


@lowers("stablehlo.rng_bit_generator", time=TIME_PER_BLOCK)
def lower_bit_generator(lowering, entry) -> None:
    operation, builder = entry.operation, lowering.builder
    state = lowering.random_access(operation.operands[0])
    if state.shape != (2,):
        raise NotImplementedError("the state of rng_bit_generator has to consist of a key and a counter")
    key, counter = (state.element(builder, [position]) for position in range(2))
    is_threefry = reader.enum_attribute(operation, "rng_algorithm") == "THREE_FRY"
    generate = _threefry_numbers if is_threefry else _philox_numbers
    numbers, block_count = generate(lowering, key, counter, *reader.tensor_type(operation.results[1]))
    new_state = lowering.allocate((2,), state.element_type)
    new_state.store(builder, key, [0])
    new_state.store(builder, builder.binary("add", counter, Value("i64", str(block_count))), [1])
    lowering.bind_results(entry, [new_state, numbers])


@lowers("stablehlo.rng", time=TIME_PER_BLOCK)
def lower_uniform_generator(lowering, entry) -> None:
    """Uniform numbers from an unspecified stream; every execution continues it."""
    operation = entry.operation
    shape, element_type = reader.tensor_type(operation.results[0])
    is_uniform = reader.enum_attribute(operation, "rng_distribution") == "UNIFORM"
    if not is_uniform or element_type.is_complex or element_type.bit_width not in (32, 64):
        raise NotImplementedError("rng only supports uniform numbers with 32 or 64 bits")
    lower, upper = lowering.scalar(operation.operands[0]), lowering.scalar(operation.operands[1])
    word_type = from_mlir_name(f"ui{element_type.bit_width}")
    count = Value("i64", str(element_count(shape)))
    counter = lowering.parallel.call_runtime("jax_llvm_take_random_numbers", [count], "i64")
    words, _ = _philox_numbers(lowering, Value("i64", "0"), counter, shape, word_type)

    def compute(builder: FunctionBuilder, indices) -> Value:
        word = words.element(builder, indices)
        if element_type.is_integer:
            remainder = builder.binary("urem", word, builder.binary("sub", upper, lower))
            return builder.binary("add", lower, remainder)
        unused_bits = {32: 8, 64: 11}[element_type.bit_width]  # more than the significand can hold
        scale = builder.constant(2.0 ** (unused_bits - element_type.bit_width), element_type)
        word = builder.binary("lshr", word, Value(word.type, str(unused_bits)))
        fraction = builder.binary("fmul", builder.cast("uitofp", word, element_type.llvm), scale)
        return builder.binary("fadd", lower, builder.binary("fmul", fraction, builder.binary("fsub", upper, lower)))

    lowering.bind_results(entry, [LazyTensor(shape, element_type, [words], compute, aligned=True, is_linear=True)])
