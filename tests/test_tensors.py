"""Views of strided buffers, checked against NumPy."""

import random

import numpy as np

from jax_llvm.compiler.ir_builder import Value
from jax_llvm.compiler.tensors import BufferTensor, Storage, reshape_view
from jax_llvm.element_types import FLOAT64


def random_factorization(size: int, rank: int) -> tuple[int, ...]:
    dimensions, factor = [1] * rank, 2
    while size > 1:
        while size % factor == 0:
            dimensions[random.randrange(rank)] *= factor
            size //= factor
        factor += 1
    return tuple(dimensions)


def test_reshaped_views_match_numpy():
    random.seed(0)
    view_count = 0
    for _ in range(5000):
        size = random.choice([1, 2, 3, 4, 6, 8, 12, 24, 36])
        old_shape, new_shape = (random_factorization(size, random.randint(1, 5)) for _ in range(2))
        # A slice of a transposed array has gaps and permuted strides.
        permutation = random.sample(range(len(old_shape)), len(old_shape))
        padded = [old_shape[permutation.index(axis)] + random.randint(0, 1) for axis in range(len(old_shape))]
        base = np.arange(np.prod(padded)).reshape(padded).transpose(permutation)
        array = base[tuple(slice(0, extent) for extent in old_shape)]
        strides = [stride // array.itemsize for stride in array.strides]
        tensor = BufferTensor(Storage(Value("ptr", "%x"), base.nbytes), old_shape, FLOAT64, 0, strides)
        view = reshape_view(tensor, new_shape)
        if view is None:  # needs a copy
            assert not array.flags.c_contiguous
            continue
        view_count += 1
        byte_strides = [stride * array.itemsize for stride in view.strides]
        ours = np.lib.stride_tricks.as_strided(array, new_shape, byte_strides)
        np.testing.assert_array_equal(ours, array.reshape(new_shape))
    assert view_count > 1000
