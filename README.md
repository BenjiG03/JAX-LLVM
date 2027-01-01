# JAX-LLVM

JAX-LLVM makes small to medium-sized JAX programs faster on CPUs. It compiles them with LLVM instead of XLA and autoparallelizes loops, without any code changes.

```
pip install jax-llvm
JAX_LLVM=1 python your_script.py
```

It targets non-ML scientific and engineering programs with vector lengths of O(1000) or less: simulations, PDE solves, sampling, optimization, loops
over many small problems. XLA executes these with little parallelism, or spends most of the time on starting loops
instead of on their content. On my machine I observed speedups (compared to JAX) from 1.6x on a single thread to 12x on 8 cores.

## Usage

Set `JAX_LLVM=1` before JAX is used for the first time, in the shell or at the beginning of a program:

```python
import os

os.environ["JAX_LLVM"] = "1"

import jax
```

On Windows, use `set JAX_LLVM=1` or, in PowerShell, `$env:JAX_LLVM = "1"`.

Everything else in JAX works as usual: `jit`, `grad`, `vmap`, `shard_map`, callbacks, donated buffers, exported
programs, the persistent cache, `jax_debug_nans`. If a program contains something that JAX-LLVM does not support, there
is a warning, and the program is compiled with XLA instead.

| Variable | Default | Meaning |
|---|---|---|
| `JAX_LLVM` | `0` | `1` compiles programs for CPUs with JAX-LLVM |
| `JAX_LLVM_NUM_THREADS` | all processors | Threads that programs may use |
| `JAX_LLVM_FAST_MATH` | `0` | `1` permits transformations that change rounding, like `-ffast-math` |
| `JAX_LLVM_FALLBACK` | `warn` | What to do if XLA has to compile a program: `warn`, `log` or `error` |
| `JAX_LLVM_COMPILE_PROCESSES` | `0` | Other processes that compile large programs, for programs that compile in several threads |
| `JAX_LLVM_DUMP_TO` | | Directory for the code of all programs |
| `JAX_LLVM_TILE_SIZE` | `64KiB` | Size of the intermediate results when breaking up large arrays. |
| `JAX_LLVM_THREAD_START_TIME` | `1` | How long it takes an awake thread to start work on a loop, used for cost analysis (µs) |
| `JAX_LLVM_ACTIVE_WAITING_TIME` | `5000` | How long worker threads stay awake after finishing a loop (µs) |
| `JAX_LLVM_PROFILE` | | Path to compiler settings file |

[docs/options.md](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/options.md) goes into more depth on these options. Most of the time- and memory-related options feed into the cost model, which estimates whether threading/tiling is worth the overhead on any given program.

### Tuning performance

The defaults suit many programs, but the best values are hardware- and workload-specific. JAX-LLVM comes with a tuner to help you discover the best settings for your machine. Put the programs you want to tune for in a file, for example `my_programs.py`, with a function `programs()` that returns a name for each program, followed by a callable and its arguments:

```python
import jax
import jax.numpy as jnp


def simulate(state):
    return jax.lax.fori_loop(0, 100, lambda _, y: y + 0.01 * jnp.sin(y), state)


def programs():
    return {
        "simulation": (jax.vmap(simulate), jnp.ones((1000, 3))),
        "gradient": (jax.grad(lambda y: simulate(y).sum()), jnp.ones(50)),
    }
```

The tuner will write the best settings it finds to a TOML file, which you can apply directly:

```
python -m jax_llvm.tune my_programs.py --output profile.toml
JAX_LLVM=1 JAX_LLVM_PROFILE=profile.toml python your_script.py
```

Any setting can be included in or excluded from the tuning, and you can inspect and edit the resulting file.

JAX-LLVM also comes with 24 pre-built programs to benchmark on, which you can add to your own:

```python
from jax_llvm.tune.programs import programs as built_in_programs


def programs():
    return built_in_programs() | {"simulation": (jax.vmap(simulate), jnp.ones((1000, 3)))}
```

Every program is weighted equally for the purposes of tuning. [docs/options.md](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/options.md#the-tuner) has more information on how to include or exclude settings and how to set their ranges.

## Parallel execution

The thread pool automatically parallelizes:

* **loops with independent iterations**: `lax.map`, `lax.scan`, `lax.fori_loop`, and `lax.while_loop`, nested loops included;
* **sequences of operations** on batches, grids, or arrays, which are executed in tiles.

`JAX_LOG_COMPILES=1` reports which loops JAX-LLVM found:

```
JAX-LLVM compiled jit_simulate in 85.3 ms (18624 bytes); loops: example.py:12: 1000 independent iterations in 64
parallel chunks; example.py:7: one iteration after the other
```

Work stays in one thread if the cost model determines it isn't worth starting threads for, or if every iteration needs the results of the previous one.
Repeated executions give identical results. The last digits of some operations may depend on the number of threads, because sums are
computed in parts.

For more control over the parallelization, use `jax.shard_map` with `AbstractMesh`. Each device represents one thread.

```python
from jax.sharding import AbstractMesh, AxisType, PartitionSpec as P


def normalize(x):  # every thread receives a part of the array
    total = jax.lax.psum(jnp.sum(x), "thread")
    return x / total, total


mesh = AbstractMesh((8,), ("thread",), (AxisType.Auto,))
distributed = jax.shard_map(normalize, mesh=mesh, in_specs=P("thread"), out_specs=(P("thread"), P()))
jax.jit(distributed)(jnp.arange(1.0, 80_001))
```

## Performance

These are the shortest run times of repeated calls on a Ryzen 7 5700X (8 cores, 16 threads, 64 GB DDR4) with Linux, JAX
0.12.2 and Python 3.12. "One thread" and "all threads" only apply to JAX-LLVM. JAX may always use all threads.
Compilation is excluded from the speedup, but included in "first call". "Peak memory" is the
largest size of a process that only compiles and runs this program, including Python and JAX. `A → B` compares JAX with JAX-LLVM.

| ms                                       |  JAX | one thread | all threads | speedup | first call, s | peak memory, MB |
| ---------------------------------------- | ---: | ---------: | ----------: | ------: | ------------: | --------------: |
| JAX-Fluids: shock tube, 1000 cells       | 0.55 |       0.25 |       0.088 |   6.32× |     0.6 → 0.9 |       449 → 467 |
| JAX-Fluids: explosion, 256 x 256 cells   | 90.9 |       22.1 |         3.4 |   26.7× |     1.4 → 2.5 |       699 → 615 |
| JAX-Fluids: vortices, 64 x 64 x 64 cells |  864 |        186 |        48.8 |   17.7× |     3.4 → 8.2 |     1670 → 1026 |
| NumPyro: regression, 4 chains            | 98.4 |       60.1 |        19.4 |   5.08× |     1.9 → 2.7 |       445 → 416 |
| BlackJAX: 100 chains                     | 96.8 |       43.9 |        7.21 |   13.4× |     1.7 → 1.7 |       438 → 396 |
| Flax and Optax: convolutional network    | 2.84 |       4.21 |        1.24 |   2.29× |     0.2 → 0.5 |       468 → 401 |
| MuJoCo MJX: 128 humanoids                | 4.56 |       2.23 |        0.36 |   12.6× |     4.6 → 7.9 |       649 → 698 |
| OTT: optimal transport of 1000 points    |  284 |        788 |         121 |   2.35× |     0.5 → 0.7 |       530 → 444 |
| tinygp: time series, gradient            | 20.6 |       1.19 |        1.13 |   18.3× |     0.4 → 0.5 |       357 → 355 |
| JAX MD: 4000 particles                   | 78.1 |       81.1 |        13.2 |   5.91× |     0.3 → 0.9 |       580 → 717 |

JAX MD does not support JAX 0.12.2 yet, so it was measured with 0.12.1.

| ms                                   |  JAX | one thread | all threads | speedup |  busy cores |
| ------------------------------------ | ---: | ---------: | ----------: | ------: | ----------: |
| attention layer                      |  0.2 |       0.28 |       0.062 |   3.28× |  5.3 → 14.1 |
| attention layer, gradient            | 0.65 |        0.6 |        0.12 |    5.4× |  5.0 → 14.0 |
| Equinox, 20 training steps           | 33.6 |       24.9 |        4.91 |   6.84× |   2.1 → 8.1 |
| Gaussian process, gradient           | 7.33 |       5.91 |        1.55 |   4.74× |  3.3 → 13.1 |
| Hamiltonian Monte Carlo, 1000 chains | 40.9 |       22.5 |        3.09 |   13.2× |  1.6 → 15.2 |
| Kalman filter, 1000 time series      | 0.59 |       0.25 |       0.051 |   11.5× |  1.5 → 15.0 |
| Kalman filter, gradient              | 0.85 |       0.33 |       0.069 |   12.4× |  1.4 → 15.1 |
| particle filter, 20,000 particles    | 40.9 |       17.4 |        3.65 |   11.2× |  1.7 → 15.8 |
| logistic regression, 20,000 x 20     | 6.33 |       5.24 |        1.05 |   6.02× |   2.1 → 8.4 |
| kernel density, 5000 samples         |  0.4 |       2.08 |        0.28 |   1.44× | 14.0 → 15.8 |
| k-means, 20,000 points               | 3.67 |       1.31 |        0.25 |   14.4× |  12.7 → 9.5 |
| bootstrap, 1000 times                | 13.9 |       8.19 |           1 |   13.9× |  4.0 → 15.4 |
| conjugate gradients, 500 x 500       | 25.9 |       19.3 |        5.12 |   5.05× |  4.3 → 15.8 |
| Burgers' equation, 1000 points       |  3.2 |       2.51 |        2.51 |   1.27× |   1.0 → 1.0 |
| gravity, 500 bodies                  | 12.7 |       26.6 |        3.42 |   3.71× | 13.5 → 15.3 |
| Ising model, 512 x 512               | 47.9 |       26.5 |        3.86 |   12.4× | 10.0 → 15.8 |
| Navier-Stokes, 256 x 256             | 3.19 |       5.23 |        1.41 |   2.26× |  8.5 → 15.3 |
| Diffrax, 200 gradients               | 5.12 |       1.74 |        0.57 |   8.98× |   1.9 → 9.6 |
| dynamic programming, 500 x 2000      | 0.51 |       0.25 |        0.26 |   1.99× |   1.4 → 1.1 |
| Lineax, 1000 tridiagonal systems     | 0.59 |       1.17 |        0.11 |   5.48× |  2.2 → 15.9 |
| Optimistix, 10,000 roots             | 0.22 |        0.2 |       0.036 |   6.18× |  1.0 → 14.6 |
| Lorenz system, 1000 trajectories     | 6.94 |       1.33 |        0.21 |   32.8× |  1.0 → 14.2 |
| rigid bodies, 1000 rotations         | 27.7 |       4.05 |        0.53 |   52.6× |  1.0 → 14.0 |
| Newton's method, 1000 regressions    | 20.7 |       3.76 |        0.58 |   35.8× |  2.0 → 15.3 |
| gas dynamics, 256 x 256              | 56.4 |       12.9 |        2.37 |   23.8× |  4.2 → 15.4 |

The shooting method for a Schrödinger equation (2000 Runge-Kutta steps per solution), compared with handwritten
programs in Numba and Rust. With one core:

| ms                       | sequential (8) | batched (256) |
| ------------------------ | -------------: | ------------: |
| NumPy                    |           2781 |          3093 |
| JAX                      |           4.56 |          33.3 |
| **JAX-LLVM**             |            4.7 |          22.3 |
| Numba                    |            5.9 |          31.4 |
| Numba, `fastmath`        |           4.76 |          20.4 |
| Rust                     |           5.85 |            31 |
| Rust, explicit `mul_add` |           4.54 |          25.3 |

With 8 cores:

| ms                          | `lax.map` (1024) | `vmap` (1024) |
| --------------------------- | ---------------: | ------------: |
| JAX                         |              582 |           139 |
| **JAX-LLVM**                |             55.7 |            14 |
| Numba, `prange`             |             69.5 |          17.4 |
| Numba, `prange`, `fastmath` |             49.8 |          12.4 |
| Rust, rayon                 |             57.1 |          14.2 |

Overall, JAX-LLVM, once compiled, provides performance on par with Numba and Rust for many engineering problems, without sacrificing the mature autodiff capabilities that make JAX useful for these kinds of problems in the first place.
[docs/development.md](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/development.md) explains how to run your own benchmarks.

Do not expect gains when:

* **calls are very short.**
* **every step in a loop needs the previous one** and is short itself, as in Burgers' equation above. Such programs run in one thread.
* **memory is the bottleneck**, for example if large arrays are only added or copied. The same is true for some stencils
  with periodic boundaries (`jnp.roll`) on grids that do not fit into the cache.
* **a program is compiled for a few calls only.** The first call took 1.4 times as long as with XLA on average, and 8.2
  instead of 3.4 seconds for the largest program tested. With `JAX_COMPILATION_CACHE_DIR`, compiled programs are kept for
  the next start.

## Compatibility

Linux (x86-64 with AVX2, or ARM) and Windows (x86-64 with AVX2), Python 3.12 or newer, JAX 0.10 or newer. Programs for
GPUs and TPUs are not affected. [docs/compatibility.md](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/compatibility.md) lists what is left to XLA, and small
differences between the results.

If something goes wrong, `JAX_LLVM=0` switches back to XLA. Please report the problem with the files that
`JAX_LLVM_DUMP_TO=directory` creates.

## Size

I tried to keep this package relatively lightweight. The wheel has 0.5 MB: 22,000 lines of Python and 1,500 lines of C++. It does require llvmlite, which has another 60 MB.

## Documentation

* [Options and tuning](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/options.md)
* [Compatibility and limitations](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/compatibility.md)
* [How it works](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/design.md)
* [Development](https://github.com/BenjiG03/JAX-LLVM/blob/main/docs/development.md)
