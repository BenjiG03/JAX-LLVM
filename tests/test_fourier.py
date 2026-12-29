"""Fourier transforms of all kinds of lengths, compared with NumPy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from comparison import assert_matches_jax, compare_repeatedly, jit

RANDOM = np.random.default_rng(0)
SMALL_FACTORS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 21, 32, 49, 64, 100, 128, 210, 243, 1024, 5000]
LARGE_FACTORS = [11, 13, 17, 34, 97, 121, 169, 289, 1009, 2018]  # products of prime numbers above 7


def check(name, numbers, **options):
    actual = np.asarray(jit(lambda x: getattr(jnp.fft, name)(x, **options))(numbers))
    expected = getattr(np.fft, name)(numbers, **options)
    assert actual.shape == expected.shape
    assert actual.dtype.itemsize // (2 if actual.dtype.kind == "c" else 1) == numbers.real.dtype.itemsize
    tolerance = 1e-14 if numbers.real.dtype == np.float64 else 1e-6
    largest = np.max(np.abs(expected), initial=0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance * np.log2(4 + numbers.size) * largest)


def numbers_of_type(shape, dtype):
    numbers = RANDOM.normal(size=shape) + 1j * RANDOM.normal(size=shape)
    return (numbers if np.dtype(dtype).kind == "c" else numbers.real).astype(dtype)


@pytest.mark.parametrize(
    ("length", "register_bytes"),
    [(length, 32) for length in SMALL_FACTORS + LARGE_FACTORS] + [(length, 64) for length in (4, 15, 49, 97, 128)],
)
def test_lengths(length, register_bytes, registers):
    registers(register_bytes, 32)
    double, single = (np.float64, np.complex128), (np.float32, np.complex64)
    # Several transforms are computed at once by means of SIMD instructions.
    for shape, axis, (real, complex_type) in (
        ((1, length), 1, double),
        ((3, length), 1, single),
        ((length, 17), 0, single),
        ((length, 5), 0, double),
    ):
        check("fft", numbers_of_type(shape, complex_type), axis=axis)
        check("ifft", numbers_of_type(shape, complex_type), axis=axis)
        check("rfft", numbers_of_type(shape, real), axis=axis)
        for output_length in (2 * length - 2, 2 * length - 1):
            if output_length > 0:
                check("irfft", numbers_of_type(shape, complex_type), axis=axis, n=output_length)


@pytest.mark.parametrize(
    ("shape", "axis"), [((64, 40), 0), ((100, 17), 0), ((34, 21), 0), ((16, 3, 64), 0), ((4, 90, 7), 1), ((9, 2048), 1)]
)
def test_blocks_of_vectors(shape, axis, other_processor):
    """Neighboring vectors fill several registers, but not always completely."""
    numbers = numbers_of_type(shape, np.complex128)
    for name in ("fft", "ifft"):
        check(name, numbers, axis=axis)
    check("rfft", numbers.real, axis=axis)
    check("irfft", numbers, axis=axis, n=2 * shape[axis] - 2)
    # Elements of a vector are neighbors in memory, although the axis is not the last one, or they are not stored.
    assert_matches_jax(lambda x: jnp.fft.fft(jnp.moveaxis(x, axis, -1), axis=0), numbers)
    assert_matches_jax(lambda x: jnp.fft.rfft(jnp.sin(x), axis=axis), numbers.real)


@pytest.mark.parametrize("shape", [(6, 10), (16, 16), (13, 9), (3, 4, 5), (2, 16, 9), (17, 6, 3), (5, 1, 8)])
def test_several_dimensions(shape, thread_mode):
    for name in ("fftn", "ifftn", "irfftn", "fft2", "ifft2", "irfft2"):
        check(name, numbers_of_type(shape, np.complex128))
    for name in ("rfftn", "rfft2"):
        check(name, numbers_of_type(shape, np.float64))
    check("fftn", numbers_of_type(shape, np.complex128), axes=(-1, 0))
    check("fftn", numbers_of_type(shape, np.complex64), axes=(0,))


@pytest.mark.parametrize("length", [64, 1000, 4096, 20_000])
def test_long_transforms_on_several_threads(length, parallelize_all):
    signal = RANDOM.normal(size=length)
    filtered = lambda x: jnp.fft.irfft(jnp.fft.rfft(x) * 0.5, length) + jnp.fft.fft(x).real  # noqa: E731
    compare_repeatedly(filtered, signal, tolerance=1e-9)
    compare_repeatedly(lambda x: jnp.fft.fft(x, axis=1).real, RANDOM.normal(size=(5, length)), tolerance=1e-9)


@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("length", [6, 15, 16, 34, 64, 300])
def test_vectors_do_not_influence_each_other(length):
    magnitudes = np.array([1, np.nan, 1e-30, np.inf, 1e30, 1, 0, 1e-30, 1, np.nan, 1e30, 1])[:, None]
    signals = magnitudes * RANDOM.normal(size=(12, length))
    spectra = magnitudes * numbers_of_type((12, length // 2 + 1), np.complex128)
    for name, numbers in (("rfft", signals), ("fft", signals + 1j * signals[:, ::-1]), ("irfft", spectra)):
        options = {"n": length} if name == "irfft" else {}
        actual = np.asarray(jit(lambda x: getattr(jnp.fft, name)(x, **options))(numbers))
        expected = getattr(np.fft, name)(numbers, **options)
        is_finite = np.isfinite(magnitudes[:, 0])
        assert np.isfinite(actual[is_finite]).all()
        assert not np.isfinite(actual[~is_finite]).all(axis=1).any()
        errors = np.max(np.abs(actual - expected)[is_finite], axis=1)
        assert np.all(errors <= 1e-14 * np.max(np.abs(expected)[is_finite], axis=1)), name


def test_transforms_within_programs():
    x = RANDOM.normal(size=(12, 30))
    assert_matches_jax(lambda x: jnp.fft.ifft2(jnp.fft.fft2(x) * jnp.fft.fftfreq(30)), x)
    assert_matches_jax(jax.vmap(lambda x: jnp.fft.irfft(jnp.fft.rfft(x) ** 2)), x)
    assert_matches_jax(lambda x: jnp.fft.fft(x.T[::-1] * 2, axis=0) + 1, x)
    assert_matches_jax(jax.grad(lambda x: jnp.sum(jnp.abs(jnp.fft.rfft(x)) ** 2 + jnp.cos(x[:, :16]))), x)
    assert_matches_jax(
        lambda x: jax.lax.scan(lambda s, _: (jnp.fft.ifft(jnp.fft.fft(s)).real * 0.9, s[0]), x, None, 4), x
    )


def test_lengths_that_llvm_cannot_unroll(capfd):
    """Nobody wants to see LLVM's warnings about loops."""
    check("irfft", numbers_of_type((1, 243), np.complex64), n=485)
    assert not capfd.readouterr().err
