# Compatibility

## Versions and platforms

| | Supported |
|---|---|
| Operating systems | Linux with glibc 2.27 or newer (since 2018), Windows 10 or newer |
| Processors | x86-64 with AVX2 and FMA (since 2013 or 2015), or AVX-512; ARM (64 bits) on Linux |
| Python | 3.12 or newer |
| JAX | 0.10.0 or newer |

The tests have been run on Linux with an x86-64 processor for all of these versions of JAX, and on AlmaLinux 8, Debian 12, Ubuntu
24.04, Fedora 45, openSUSE 16.1 and Arch Linux. The wheels for Windows and ARM have been tested with Wine and QEMU. The
performance on such computers has not been measured yet.

Versions of JAX before 0.10 are not supported. With 0.10.0, the compiler does not merge duplicate calculations.

JAX-LLVM replaces internal functions of JAX, which may change with any release. It checks these functions when it
starts. If they are not as expected, there is a warning, and XLA compiles all programs as usual.

## What is left to XLA

The following are not supported by JAX-LLVM:

* `jax.jit` with arguments that are distributed over several devices, unless the program uses `shard_map`; programs with
  several replicas or processes; `shard_map` inside of loops, or with axes that are not manual, on several devices
* Numbers with 8 bits or less that are not integers (`float8_*`, `float4_*`, …), and integers with 2 or 4 bits
* A few rare operations. Functions that have been registered with
  `jax.ffi` are supported.

## Differences

* The last digits of results may differ from those of XLA (they can also vary between XLA versions). Executing a program again gives identical results.
* The order in which several threads call Python functions (`jax.pure_callback`) is not specified. Functions with side effects are called in the usual order.
* Options in `XLA_FLAGS` have no effect on generated code.
* Executables that have been stored with `jax.experimental.serialize_executable` can only be loaded if `JAX_LLVM=1`, with the same version of JAX-LLVM and a processor that has all required instructions.
  Exported programs (`jax.export`) do not depend on JAX-LLVM.
* `jax.profiler` treats each program as a single operation (`custom-call`), as do `as_text()`
  and `cost_analysis()`. Before the compilation, `jax.jit(f).lower(…).cost_analysis()` reports the
  number of calculations. The code that is really executed can be stored with `JAX_LLVM_DUMP_TO`.
* If one of several devices fails while the others are waiting for it (for example, if it cannot allocate enough memory), the others wait forever.
* On branch cuts, functions of complex numbers follow the C standard, which considers the sign of zero.
* The QR decomposition of a column that contains infinity gives NaN, where XLA gives infinity on the diagonal.
* If a convolution multiplies padding by NaN or infinity, the result is NaN. XLA does the same for 32-bit numbers, but
  ignores the padding for 64-bit numbers.

## Known gaps

The results of these programs are correct, but they are slower than they should be:

* The first call takes 1.4 times as long as with XLA on average, and up to three times for large programs (see
  [design](design.md#compile-time)). JAX's persistent cache works.
* Powers of complex numbers take two to three times as long as with XLA, and Fourier transforms of some lengths, for
  example those with large prime factors, up to a fifth longer.
* With many threads, `x @ y.T` for thin factors is slower than with XLA if the result has more than 100 MB.
* On Windows, single eigenvalue problems of large symmetric matrices are solved by one thread.
* Eigenvalue and singular value problems of small matrices are left to the functions of jaxlib, which use no SIMD across
  matrices.

Tests on real computers with Windows or ARM, and with AVX-512, have only been prepared: the workflow `test.yml` contains
them. So far, emulators have executed these wheels. Wine lacks some functions of Windows for complex numbers, so the
tests that need them have never run for Windows.

## Accuracy

The largest errors of mathematical functions for a wide range of arguments, in units in the last place. XLA uses more
accurate approximations for the following functions:

| | XLA | JAX-LLVM |
|---|---:|---:|
| `sin`, double precision | 0.5 | 3.2 |
| `log`, single precision | 0.9 | 3.8 |
| `tan`, single precision | 0.9 | 3.4 |
| `cbrt`, single precision | 0.9 | 2.8 |
| `log10`, single precision | 2.0 | 5.4 |

All others are equally accurate or better. `digamma(0)` is infinite as in SciPy, whereas in XLA it can vary between versions.
