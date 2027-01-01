# Options

All options are environment variables, which are read when JAX is used for the first time, like those of JAX and XLA.
Unknown names and invalid values stop the program with an explanation.

| Variable | Default | Meaning |
|---|---|---|
| `JAX_LLVM` | `0` | `1` compiles the programs of JAX for CPUs with JAX-LLVM |
| `JAX_LLVM_NUM_THREADS` | all processors | Threads that programs may use; `1` disables parallel execution |
| `JAX_LLVM_FAST_MATH` | `0` | `1` permits transformations that change rounding, infinite results and NaN, like `-ffast-math` |
| `JAX_LLVM_FALLBACK` | `warn` | What happens if XLA has to compile a program: `warn` once for each reason, `log` it, or `error` |
| `JAX_LLVM_COMPILE_PROCESSES` | `0` | Other processes that compile large programs, [see below](#compiling-several-programs-at-the-same-time) |
| `JAX_LLVM_DUMP_TO` | | Directory for the StableHLO, LLVM IR and machine code of all programs, and a report about their loops |
| `JAX_LLVM_TILE_SIZE` | `64KiB` | Memory for the intermediate results of a tile, [see below](#tuning-jax-llvm) |
| `JAX_LLVM_THREAD_START_TIME` | `1` | Microseconds until other threads begin to work on a loop, [see below](#tuning-jax-llvm) |
| `JAX_LLVM_ACTIVE_WAITING_TIME` | `5000` | Microseconds until idle threads sleep, [see below](#tuning-jax-llvm) |
| `JAX_LLVM_PROFILE` | | File with values for these three and all other constants, [see below](#profiles) |

If you choose fewer threads than there are processors, and SciPy uses the variant of OpenBLAS that is based on OpenMP
(as it may with conda-forge), set `OMP_NUM_THREADS` to the same number. Otherwise large eigenvalue problems are limited to a single thread.

Options of JAX work as usual. These are useful together with JAX-LLVM:

| Variable | Meaning |
|---|---|
| `JAX_LOG_COMPILES=1` | Reports every compiled program with its compile time and how its loops are executed |
| `JAX_COMPILATION_CACHE_DIR=…` | Keeps compiled programs for the next start; programs of XLA and JAX-LLVM do not get mixed up |
| `JAX_ENABLE_X64=1` | Double precision |

`JAX_LOG_COMPILES=1` prints a line for every program:

```
JAX-LLVM compiled jit_simulate in 85.3 ms (18624 bytes); loops: example.py:12: 1000 independent iterations in 64
parallel chunks; example.py:7: one iteration after the other
```

If XLA compiles a program because JAX-LLVM does not support something, there is a warning such as `JAX-LLVM leaves
jit_f to XLA: …`. With `JAX_LLVM_FALLBACK=error`, it becomes an exception, whose traceback shows where the program was
compiled.

`JAX_LLVM_DUMP_TO=directory` stores everything that is needed for a bug report.

## Compiling several programs at the same time

Most of JAX-LLVM is written in Python, and a process executes Python code in only one thread at a time. If several
threads compile programs, or one of them compiles while another one traces the next program, they therefore wait for each
other. With `JAX_LLVM_COMPILE_PROCESSES=4`, four other processes compile the programs instead:

- This only helps if your program, or a library that it uses, compiles in several threads (`jax.jit(f).lower(x).compile()`).
  Otherwise there is never more than one program to compile.
- The processes start as soon as JAX is used, which takes one or two seconds, and need about 200 MB of memory each. They
  end together with your program.
- Your script is not executed again, so it does not need `if __name__ == "__main__":`.
- Small programs, those that the other processes cannot compile, and all programs if `JAX_LLVM_DUMP_TO` is set, are still
  compiled in your process. `JAX_LOG_COMPILES=1` shows the time that it took to compile a program, without the time
  that it waited for a process.

## Tuning JAX-LLVM

JAX-LLVM reads the number of processors, their instructions and the size of the memory from the computer. Everything
else that decides how programs are executed is a constant with a default. The defaults have been measured on a single computer (Ryzen 7 5700X) and should be reasonable for most processors. All of them can be changed in a [profile](#profiles), and the
[tuner](#the-tuner) finds out which values suit your computer and your programs. They influence the speed, but not the
results, except for the last digits of some sums.

**`JAX_LLVM_TILE_SIZE`.** Operations on large arrays are executed for one tile of the arrays after the other, so that
the intermediate results stay in the cache. The option is the memory for these results. The other arrays need space,
too, so it should be about an eighth of the L2 cache of a processor core. Values between a quarter and a sixteenth
make sense, for example `128KiB` or `256KiB` for a processor with 1 or 2 MiB per core. On Linux, `lscpu --caches` shows
the sizes. Batches of small systems are divided into smaller tiles, by default a quarter of this size
(`tiles.smallest_cache_share` in a [profile](#profiles)), which suit the L1 cache. If a loop repeats their
calculations, the tiles can be much smaller still, and their size does not depend on this option
(`tiles.register_tile_bytes`).

**`JAX_LLVM_THREAD_START_TIME`.** The time in microseconds until an awake thread begins to work on a loop. Loops that take less than five times this value are executed by a single thread. Larger
values are appropriate for computers with several processors or many cores, and if other programs use the computer at
the same time. `0` distributes all loops, which is only useful for tests.

**`JAX_LLVM_ACTIVE_WAITING_TIME`.** How long one idle thread for each processor core waits for the next
parallel loop, in microseconds, before falling asleep. This makes programs faster that are called again and again with some other work in
between. It takes about 50 µs to wake threads up, and some processors reduce their clock frequency for several
milliseconds if all cores start to work at once. On the other hand, waiting costs energy, and cores with a waiting
thread are slightly slower for other programs. Choose a small value such as `50` if this matters more to you. This is similar to the OpenMP options `KMP_BLOCKTIME` and `GOMP_SPINCOUNT`, whose defaults are between 4 and 200 milliseconds.

## Profiles

A profile is a TOML file with values for the constants. Constants not named in the profile fall back to their default value.

```toml
[parallel]
thread_start_time = 2.5
chunks_per_thread = 8

[execution_estimates]
shared_cache_bytes = "96MiB"
```

```
JAX_LLVM=1 JAX_LLVM_PROFILE=profile.toml python your_script.py
```

JAX-LLVM will not try to discover a profile, so it will only use one if it is set with `JAX_LLVM_PROFILE`. The options
`JAX_LLVM_TILE_SIZE`, `JAX_LLVM_THREAD_START_TIME` and `JAX_LLVM_ACTIVE_WAITING_TIME` take precedence over
`tiles.tile_size`, `parallel.thread_start_time` and `runtime.active_waiting_time` in a profile. Unknown names and values
that are not allowed stop the program with an explanation.

This command prints all constants with their meanings, units, defaults and the ranges in which the tuner looks for
better values:

```
python -m jax_llvm.tune --list
```

The constants belong to the implementation. A new version of JAX-LLVM may rename them or use them differently, so tune
again after an update.

## The tuner

```
python -m jax_llvm.tune --output profile.toml
```

This varies one constant after the other, measures some small programs, and stores the values that make them faster on
average. It needs nothing but JAX and takes a quarter of an hour using the included examples. Do not use the computer for anything else in the
meantime. It is better to use your own programs, because the best values depend on the specific workloads:

```
python -m jax_llvm.tune my_programs.py --output profile.toml
```

The file has to contain a function `programs()`, which returns the programs and their arguments. Programs that take
between some microseconds and some milliseconds are ideal, because they can be repeated often:

```python
import jax.numpy as jnp


def programs():
    x = jnp.ones((1000, 50))
    return {"product": (lambda x: x @ x.T, x), "sum": (jnp.sum, x)}
```

| Argument | Meaning |
|---|---|
| `--include NAME[=RANGE]` | Constant to vary; `*` stands for any characters. |
| `--exclude NAME` | Constant to exclude (exclusion wins if it is also passed to `--include`) |
| `--ranges FILE` | The constants to vary and their ranges as a TOML file |
| `--list` | Prints the selected constants and their ranges in the format of this file, then exits |
| `--minutes 15` | Time for the search |
| `--output FILE` | Where to store the profile |

`--include` and `--exclude` can be repeated. A range is either `low..high` or a list of values, in the unit of the
constant:

```
python -m jax_llvm.tune --output profile.toml \
    --include 'tiles.*' --exclude 'tiles.smallest_*' \
    --include parallel.thread_start_time=0.05..500 --include tiles.tile_size=16KiB,64KiB,1MiB
```

The range is optional. Every constant has a default range, which is usually very wide because the best value can differ a
lot between computers. If several `--include` arguments match the same constant, the last one decides its range. In the
example above, `tiles.*` selects `tiles.tile_size` with its default range, and the last argument then limits it to three
values.

To set the ranges of many constants, it is easier to edit a file. The first command writes the default ranges to
`ranges.toml`. Change them there, then start the tuner with the second command:

```
python -m jax_llvm.tune --include 'tiles.*' --include 'parallel.*' --list > ranges.toml
python -m jax_llvm.tune --ranges ranges.toml --output profile.toml
```

The tuner then only varies the constants in the file. You can still use `--include` to add a constant, or to replace a
range from the file.

Some constants also affect something that the tuner does not measure: the compile time, the memory that programs need,
whether Python waits for a program, how long programs take after a pause, or how much idle threads disturb other
programs. These constants are only varied if you give their full names,
as in `--include lowering.long_time`. `--list` prints them as comments. Remove the `#` to vary them with `--ranges`.

**How it searches.** Constants only influence decisions, so most changes do not make any difference to the code of a
program. The tuner therefore translates each program with values from the whole range, which are distributed
logarithmically unless the range begins at zero, and only measures versions whose code differs. Values with which a
program would become several times larger are skipped, because it would take very long to compile. Then the tuner searches for better values around the best value. A value is adopted if new measurements confirm that it saves at least 1 % of the time on average and does not
make any program clearly slower. Afterwards, all constants are examined again, because they depend on each other. The
search begins with the constants that change most programs, and reports which ones it has not reached when the time is
over. In the end, all changes together are compared with the original values, and the profile is only stored if the
programs are clearly faster.

Each line of the output shows the run times relative to the current value, as an average over all programs. The first
measurements are short, so differences of a few percent may be coincidences. All programs are executed in the calling
thread while they are measured, since the time until a background thread starts varies a lot. If `JAX_LLVM_PROFILE` is
set, the search begins with this profile. A longer search can therefore continue where the last one has ended.

**What to expect.** A profile suits the programs that it was made with, not necessarily others. With the built-in
programs, a quarter of an hour on a Ryzen 7 5700X was enough for 78 of the 240 constants. Five of them changed:

| Run time with the profile relative to the defaults | Average | Best program | Worst program |
|---|---:|---:|---:|
| 24 built-in programs, which the tuner measured | 0.92 | 0.57 | 1.01 |
| 23 programs of the benchmark suite `loops`, which it did not | 1.00 | 0.88 | 1.12 |

The defaults come from this computer, so larger differences are likely on others. Compare the run times of your most
important programs with and without the profile before you keep it.
