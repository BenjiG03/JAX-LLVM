# Development

## Set-up

These commands install everything inside of the project directory:

```
mkdir -p .tools && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C .tools bin/micromamba
export MAMBA_ROOT_PREFIX=$PWD/.tools/mamba CARGO_HOME=$PWD/.tools/cargo
.tools/bin/micromamba create --prefix .venv --file environment.yml
.venv/bin/python -m pip install --editable . --group test --group lint
```

Any other environment with Python 3.12 or newer and a compiler for C++20 works, too. Without the packages in
`environment.yml`, the tests with JAX-FEM and the race detection are skipped or impossible. After changes in
`runtime/`, repeat the last command, which compiles the library.

## Finding your way around

| Directory | Content |
|---|---|
| `src/jax_llvm/` | Connection with JAX: options, interception, the shell, loading of programs |
| `src/jax_llvm/compiler/` | The compiler: analysis, parallel execution, generation of LLVM IR |
| `src/jax_llvm/compiler/operations/` | Rules for the operations of StableHLO |
| `runtime/` | The library that compiled programs need: thread pool, memory, communication |
| `tests/` | Tests; `comparison.py` contains the functions that compare results with XLA |
| `benchmarks/` | Comparisons of speed and memory |
| `packaging/` | Wheels and the conda package |

To support another operation, write a function in the suitable module of `operations/` and register it:

```python
@lowers("stablehlo.name_of_the_operation", time=SIMPLE_OPERATION_TIME)  # nanoseconds per element
def lower_name_of_the_operation(lowering, entry) -> None:
    operand = lowering.tensor(entry.operation.operands[0])
    ...
    lowering.bind_results(entry, [result])
```

## Tests

```
python -m pytest -n 8                         all tests, in about five minutes
python -m pytest -n 8 --parallelize-all       threads work on the shortest loops, too
python -m pytest -n 8 --divide-all            functions are divided into the smallest possible parts
python -m pytest -n 8 --batch-last            batches are the last dimension of arrays, even if this is slower
python -m pytest -n 8 --within vmap           every program is executed for a batch (or: while, map, shard_map)
python -m pytest --detect-races loops FILE    parallel loops must not access the same memory (or: pool)
```

`test_random_programs.py` compares random programs with XLA. `--random-programs 3000 --first-program 1000` tests
others than usual. The workflow `test.yml` tries new ones every night.

`--random-constants N` changes about half of the constants that decide how programs are executed; `N` selects the
values. Some tests in `test_batch_layout.py`, `test_groups.py`, `test_linalg.py` and
`test_tiles.py` will fail because they check the decisions themselves.

After changes to loops, groups or the reuse of memory, use `--parallelize-all`, `--divide-all` and `--detect-races
loops` at least for `test_groups.py`, `test_loop_memory.py` and `test_parallel_loops.py`.

Relevant parts of the test suite of JAX, which is downloaded for the installed version:

```
python tests/jax_suite/run.py                          all files that suite.toml lists
python tests/jax_suite/run.py lax_numpy --x64          one of them in double precision
```

## Benchmarks

```
python benchmarks/run.py SUITE [--only WORDS] [--json FILE] [--baseline FILE]
```

The suites are `loops` (all kinds of loops), `scientific` (complete programs), `small` (programs that take
microseconds) and `packages` (popular packages based on JAX). Each program is measured with XLA, with JAX-LLVM using one
thread, and with JAX-LLVM using all of them. `--baseline` compares with earlier results. With JAX, some programs are up to
twice as fast in one process as in the next, so use at least six `--rounds` for reliable results.

The [tuner](options.md#the-tuner) accepts the suites as well. Packages that are missing are skipped:

```
JAX_ENABLE_X64=1 PYTHONPATH=benchmarks:tests python -m jax_llvm.tune benchmarks/suites/loops.py --output profile.toml
```

The tables in the README show the measurements in `benchmarks/results/`. These commands renew them:

```
python benchmarks/run.py SUITE --rounds 6 --json benchmarks/results/SUITE.json   for each of the four suites
python benchmarks/run_shooting.py --json benchmarks/results/shooting_one_core.json
python benchmarks/run_shooting.py --all-cores --json benchmarks/results/shooting_all_cores.json
python benchmarks/report.py                                                  prints the tables
```
