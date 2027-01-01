# Design of JAX-LLVM

Measurements quoted here were made on a Ryzen 7 5700X (8 cores, 16 threads, AVX2) under Linux.

1. [Goals](#goals)
2. [Taking the place of XLA](#taking-the-place-of-xla)
3. [From StableHLO to LLVM IR](#from-stablehlo-to-llvm-ir)
4. [Loops and memory](#loops-and-memory)
5. [Operations with loops of their own](#operations-with-loops-of-their-own)
6. [Parallel execution](#parallel-execution)
7. [Estimated times](#estimated-times)
8. [Machine code](#machine-code)
9. [Compile time](#compile-time)
10. [Numerical results](#numerical-results)
11. [The runtime library](#the-runtime-library)
12. [Building and platforms](#building-and-platforms)
13. [Tests](#tests)
14. [Where to find what](#where-to-find-what)

## Goals

* **No code changes.** An environment variable decides whether XLA or JAX-LLVM compiles the programs of JAX. Everything
  else in JAX has to work as before: errors, donated buffers, asynchronous execution, the persistent cache, exported
  programs, callbacks and debugging options.
* **Speed for scientific programs on CPUs.** The focus is on loops with small and medium-sized arrays, which XLA
  executes slowly and mostly with a single thread.
* **All processor cores are used without being asked**, as if a careful programmer had used rayon or OpenMP.
* **No surprises.** Programs that JAX-LLVM cannot compile are left to XLA, with a warning that names the reason.
* **Small.** There is a Python package for the compiler and a small C++ library for the execution. Users do not have to
  build any dependency.

## Taking the place of XLA

JAX still traces programs, and XLA still starts them. JAX-LLVM only replaces the step in between, which compiles them:

```
jax.jit(f)(x)
  │ JAX traces f and lowers it to a StableHLO module
  ▼
compiler.backend_compile_and_load  ◄── replaced by interception.Interceptor.compile_and_load
  │
  ├─ compiler.compile_program      StableHLO ─► LLVM IR ─► object files
  ├─ shell.build_shell             a module with the same signature that contains only a custom call,
  │                                whose attribute holds the object files
  ▼
XLA compiles the shell (about 6 ms)
  │ when the executable is created: runtime/program.cc ─► loader.load ─► the machine code is linked
  ▼
XLA executes the custom call ─► jax_llvm_execute ─► entry point of the program ─► thread pool
```

### Installation

The wheel has an entry point in the group `jax_plugins`, so JAX calls `plugin.initialize` when it is used for the first
time. Unless `JAX_LLVM` is set, this function returns at once, and nothing else is imported.

Otherwise, `interception.install` replaces three internal functions of JAX:

* the one that compiles a module,
* the one that reads executables from the persistent cache,
* the hook that adds something to the keys of this cache.

It checks the signatures of these functions first. If they are not as expected, JAX-LLVM issues a warning and does
nothing.

### The shell

JAX expects an executable from XLA. A class of our own would have to imitate everything that `jaxlib` implements for it
in C++: the fast path of `jax.jit`, asynchronous dispatch, donation, ownership of buffers, errors of asynchronous
computations, `memory_analysis`, serialization and profiling. It would also break with every release.

Instead, XLA compiles a *shell*: a module with the same signature as the program, which only contains a custom call of
the typed foreign function interface (FFI). The machine code is an attribute of this call. This has two advantages:

* Serialized executables and JAX's persistent cache automatically contain the machine code.
* XLA owns the state that belongs to the program (`XLA_FFI_State`). The code therefore lives as long as the executable,
  no matter how that was created.

### Running in the background

XLA runs long programs in a background thread, so that Python can continue in the meantime, and short ones directly in
the thread that calls them. It tells them apart by counting their floating-point operations. This does not work for a
shell, because XLA cannot see what the custom call computes and would treat every program as short.

If JAX-LLVM estimates that a program takes at least 50 µs with one thread (`lowering.long_time`), it therefore adds a
branch to the shell that contains a Fourier transform. The branch is never executed, but XLA counts its operations and
runs the program in the background.

### Versions of the FFI

XLA accepts handlers that were built for the same or an older minor version of its interface. The library is built with
the header from jaxlib 0.11.0 (version 0.3), and the same binary works with every JAX since 0.10.0. It does not use
newer features, such as the number of the device in the execution context. The custom call gets this number as an
operand instead.

### XLA fallback

If a program uses something that is not supported, the compiler raises `NotImplementedError`, and XLA compiles the
original module. Internal errors are treated in the same way.

The user is told the reason, once for each one, but only after XLA has succeeded. If the program itself is wrong, only
XLA's error appears. The tests use `JAX_LLVM_FALLBACK=error`, so that nothing is left to XLA without being noticed.

### Several devices

In the body of `jax.shard_map` and `jax.pmap`, the program says what each device does. JAX-LLVM compiles such a body as
a program of its own, which all devices execute at the same time. They communicate through shared memory
(`runtime/shared_memory.cc`), which they find by the program and the number that XLA has given to the run.

With `jit` and sharded arguments, XLA itself has to divide the work among the devices. Such programs are left to XLA.

## From StableHLO to LLVM IR

`lowering.lower_program` works on a copy of the module, in four steps:

1. **Simplify the program** (`legalization`). Passes of StableHLO replace rare operations by common ones, and the calls
   of small functions, such as those of `jnp.where` and `jnp.roll`, by their content. The shapes of exported programs
   have already been refined by JAX. Two rules also [change results](#results-that-programs-expect-from-xla) like XLA.
2. **Move repeated work out of loops** (`loop_invariants`). This applies to computations that every iteration would
   repeat, if reading their results is faster than computing them again. LLVM can only do this for scalars.
3. **Merge equal operations**, with a pass of MLIR. In typical programs, 10 to 20 % of the operations repeat what
   another one has computed already, for example in derivatives. This step is omitted with JAX 0.10.0, whose version of
   the pass crashes.
4. **Generate LLVM IR.** `ProgramLowering` visits the operations in order and calls the rule that is registered for each
   of them (`operations/`, decorator `@lowers`). The rules write textual LLVM IR through `FunctionBuilder`.

Sometimes, JAX-LLVM only finds out that a loop cannot be parallelized while it generates the body of the parallel loop
(`UnsafeParallelLoop`). The lowering then starts again and makes the loop sequential.

The compiler reads MLIR with the bindings that are part of `jaxlib`, so the version of StableHLO always fits. It writes
LLVM IR as text, which `llvmlite` parses. This is a shortcut: the builder classes of llvmlite would create an object for
every instruction, only to turn all of them into text at the end.

### Results that programs expect from XLA

Some programs rely on two ways in which XLA changes results, so `align_results_with_xla` does the same:

* **`mask * x` is zero where the mask is false**, even if `x` is infinite or not a number there. This contradicts the
  standard for floating-point numbers, but it matters if a program multiplies logarithms with a mask, for example.
* **`x / constant` is computed as `x * (1 / constant)`**, which also takes less time. For example, a potential of JAX MD
  in single precision divides by `r / sigma - cutoff / sigma` for all `r < cutoff`. With exact quotients, this divisor
  is sometimes zero.

## Loops and memory

### Deferred operations

Elementwise operations do not generate code when they are visited. Their result is a `LazyTensor`, which knows how to
compute one element. Only when an operation needs an array in memory, everything that the array depends on is evaluated
in one loop. XLA calls this fusion. Here, it needs no pass of its own, and LLVM sees simple loops that it can vectorize.

Two other kinds of operations are deferred in the same way:

* Broadcasts, slices, transposed and reversed arrays are views of other tensors.
* Paddings and concatenations (`PiecewiseTensor`) divide the loop that reads them at the seams between their parts. They
  are stored instead if this would divide a loop that is short anyway.

Functions are inlined, so operations are deferred across their boundaries, too. A function is only compiled separately
if inlining all of its calls would repeat more than 500 operations.

### Shared results

If several operations need a deferred result, it is either stored, or computed again for each of them
(`shared_results`). What matters is not how many operations need it, but how often each element is needed. If three
operations each need another row of an array with three rows, for example, nothing is computed twice.

An analysis therefore goes through the program backwards and counts how often each element is needed on average. The
result is stored if this is more than once, and if the memory accesses are estimated to take less time than the repeated
computations. The same applies to the initial values of loops, which are computed in the memory of the loop variables.

### Memory

* **Reuse.** Reference counts tell when an array is not needed any more. Updates of single elements and slices happen in
  place if nobody else needs the old array. The variables of a loop keep their place or alternate between two.
* **Blocks.** Arrays whose size is known go into blocks planned by `memory_planner`. Arrays that are not needed at the
  same time share a block. One call of the runtime library reserves all blocks of a program together, and the library
  keeps some memory for the next execution.
* **Results.** A block that contains a result in the end is placed in the output buffer that XLA provides. Results are
  therefore neither copied nor stored twice.
* **Small arrays inside of parallel loops** live on the stacks of the threads.

LLVM only uses SIMD instructions if the arrays of a loop do not overlap. If in doubt, it checks this at run time, but
not for loops with less than 16 iterations. We therefore tell LLVM what we know: every block is a separate `noalias`
parameter of the function. The two places of a loop variable cannot be parameters, so their addresses get a scope of
their own (`FunctionBuilder.declare_distinct`).

### Transposed arrays

If the elements of an array have another order in memory than a loop expects, each access needs another cache line. If
the distance between these lines is a large power of two, they also compete for the same places in the cache.

Such arrays are therefore copied in small blocks, whose rows and columns are exchanged in SIMD registers
(`transposition`). A loop over an expression with a transposed operand runs over strips of a few rows. Each strip is
copied right before it is used, so there is never a copy of the whole array. The same applies to results that a library
expects in column-major order. Transpositions that cancel each other cost nothing.

Nanoseconds for each element of a matrix of 64-bit numbers (one thread):

| | 64 x 64 | 512 x 512 | 1024 x 1024 | 2048 x 2048 |
|---|---:|---:|---:|---:|
| XLA | 0.47 | 1.53 | 2.02 | 8.38 |
| simple loop | 0.82 | 4.92 | 5.59 | 7.84 |
| blocks | 0.12 | 0.47 | 0.84 | 2.61 |

## Operations with loops of their own

### Matrix products

`matrix_kernel` generates code for the given sizes (`linear_algebra`). It computes a block of rows and columns of the
result at a time. The block stays in SIMD registers while everything that contributes to it is added up, and several
threads compute different blocks.

The size of the block follows from the number of registers, the sizes of the matrices, and the latency of the
instructions. A processor that begins two additions per cycle, each of which takes four cycles, is busy with eight sums
at a time. More of them would only delay the next block. The loops over blocks and over the steps of the sums must not
be unrolled, since LLVM would run out of registers.

**When OpenBLAS is used instead.** Our kernel reads the factors where they are. OpenBLAS first copies both of them into
a format that suits its loops, and a call takes about 100 ns. This pays off in these cases:

* The kernel would have to load the same elements from slow memory again and again, because the smaller factor does not
  fit into the L2 cache.
* The same happens because rows compete for the same places in this cache. This is the case if their distance is a
  multiple of a large power of two.
* A single thread computes long sums, and the left factor is transposed. A block then only needs parts of the cache
  lines that it loads.
* The matrices are complex, from about 48 x 48 x 48 multiplications on.

Time per multiplication in nanoseconds, for square matrices with 64-bit numbers and one thread:

| Rows and columns | 5 | 16 | 32 | 64 | 128 | 256 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| our kernel | 0.109 | 0.041 | 0.038 | 0.041 | 0.038 | 0.043 | 0.041 |
| OpenBLAS | 0.873 | 0.099 | 0.066 | 0.052 | 0.039 | 0.033 | 0.030 |
| XLA | 0.101 | 0.105 | 0.055 | 0.047 | 0.039 | 0.037 | 0.040 |

**Order of the elements.** A register contains neighboring columns, so the rows of the right factor and of the result
have to be contiguous. If those of the right factor are not, there are two ways, and the estimated times decide between
them: the factor is copied, or the transposed product is computed and its result copied.

JAX often writes products as `transpose(dot_general(a, b))`, for example for batches and gradients. `legalization`
replaces this by `dot_general(b, a)` at the beginning.

**Small products** are deferred like elementwise operations: a sum of up to eight products belongs to the loop of the
operation that needs it, if the right factor is so small that it can be read again for every row.

### Convolutions

The elements of a convolution are sums of products, too, so the same kernel computes them (`convolution_methods`,
`convolutions`).

**One loop nest for all convolutions.** An element of the result is identified by its number in the batch, its group,
its output channel, and the position of the window. Its sum runs over the input channels and the offsets within the
window. With suitable strides, both the input and the weights can be read as arrays that have all of these dimensions,
without being copied. A single loop nest is therefore sufficient for every order of the dimensions in memory. It also
covers the derivatives, which are convolutions of unusual shapes.

**Choosing a method.** The methods differ in two respects: which dimensions are the rows and columns of a block, and
along which dimension the elements of a SIMD register are neighbors. `MethodSearch` estimates how long each of them
takes. This includes copies of the input, which can help in two ways: if the input is surrounded by zeros, there are no
incomplete windows, and other elements can become neighbors. Methods whose registers begin anywhere in the rows of the
input take longer, since the data are not aligned then.

**Transposed convolutions** have gaps between the elements of the input, so each position only needs every n-th weight.
They are divided into several convolutions without gaps.

Some examples with 32-bit numbers, in milliseconds with one thread:

| Convolution | XLA | JAX-LLVM | Gradient: XLA | JAX-LLVM |
|---|---:|---:|---:|---:|
| 8 images 32 x 32, 16 to 32 channels, window 3 x 3 | 0.78 | 0.58 | 2.9 | 1.9 |
| the same with the channels first | 0.84 | 0.58 | 3.0 | 1.9 |
| 64 separate channels | 15.9 | 0.18 | 42.9 | 0.73 |
| transposed, 64 to 32 channels, window 4 x 4, stride 2 | 1.2 | 0.97 | 57.6 | 3.3 |
| a single image, 2000 x 2000, window 5 x 5 | 219 | 2.3 | 507 | 10.1 |

### Sorting

`sorting` is a merge sort without branches that depend on the numbers. A wrong prediction of such a branch would take
longer than all other work for an element.

* Runs of eight elements are sorted by comparing all pairs, then the runs are merged.
* A merge only selects the smaller one of two elements, but each step has to wait for the previous one. Four merges are
  therefore interleaved.
* A binary search finds out where the parts of a merge begin. This also allows several threads to share one merge.
* The order of equal elements never changes.

If a program needs only the first few elements (`top_k`), the best ones so far are kept. The others are examined in
blocks of 16, and a block is skipped if none of its elements comes before the last one of these.

### Linear algebra

There are three implementations (`lapack`, `solver_estimates`):

* **Generated loops** for small matrices. They are made for the given size, and nothing has to be called.
* **Functions of jaxlib**, which XLA calls too.
* **The library that SciPy uses**, see [BLAS and LAPACK](#blas-and-lapack).

For LU and Cholesky factorizations, the libraries are used for more than 32 rows. LAPACK expects the elements of a
column next to each other. Calls that declare another order do not come from JAX itself and mean different matrices, so
they are left to jaxlib.

**Batches of small matrices.** Vectorized loops hardly help if a matrix has only a few rows. If the matrix belongs to a
batch that is stored last (see [Layout of batches](#layout-of-batches)), the registers contain numbers of several
matrices instead, which are factorized at the same time (`small_matrices`). These matrices may need different exchanges
of rows, so the code computes both possibilities for all of them and selects one. This pays off for matrices of up to
2 KB.

Nanoseconds for one of 1000 matrices with n rows and columns within a loop, XLA | JAX-LLVM (one thread):

| | n = 2 | n = 3 | n = 4 | n = 8 | n = 16 | n = 32 |
|---|---:|---:|---:|---:|---:|---:|
| `solve` | 257 \| 4.6 | 414 \| 9.1 | 582 \| 15 | 1340 \| 83 | 3171 \| 534 | 8266 \| 2588 |
| `cho_factor`, `cho_solve` | 272 \| 2.8 | 434 \| 7.3 | 592 \| 13 | 1406 \| 87 | 3384 \| 526 | 9026 \| 3111 |
| `inv` | 265 \| 5.3 | 443 \| 11 | 531 \| 21 | 1286 \| 137 | 3247 \| 841 | 10149 \| 3951 |
| `qr`, `solve_triangular` | 241 \| 4.3 | 422 \| 8.5 | 585 \| 20 | 1524 \| 97 | 4310 \| 879 | 14560 \| 7692 |

**QR decompositions** (`reflections`) consist of loops over two columns. Registers can be filled with the elements of
columns even if the matrix is tall, as in most least-squares problems. With 100 equations and 3 unknowns, such a problem
takes 0.51 µs instead of 1.1. The functions of jaxlib are only better for more than 4096 elements.

The signs of the results are those of LAPACK. The numbers of a column are multiplied by a power of two, so that their
squares neither overflow nor vanish. This does not cause rounding errors.

**Triangular systems** (`triangular_systems`) are often solved again and again with the same matrix, for example in
implicit methods for differential equations. The matrix is therefore never copied, no matter in which order it is
stored.

The unknowns are determined in small blocks. For each block, the products of all previous unknowns with their
coefficients are subtracted first, by the kernel of matrix products. With at least four right-hand sides, the registers
contain numbers of several systems, otherwise neighboring coefficients. Each thread solves other systems. Libraries are
only better if there are many right-hand sides and the matrix is complex or exceeds the L2 cache.

Microseconds for a solution with n unknowns and k right-hand sides within a loop, XLA | JAX-LLVM (one thread):

| | k = 1 | k = 8 | k = 128 |
|---|---:|---:|---:|
| n = 16 | 0.30 \| 0.02 | 0.23 \| 0.07 | 1.12 \| 0.97 |
| n = 64 | 0.95 \| 0.21 | 0.80 \| 0.66 | 9.73 \| 11.8 |
| n = 256 | 8.84 \| 2.69 | 15.6 \| 9.03 | 197 \| 155 |

**Large matrices** (`large_matrices`). Several threads work together on a matrix with at least 96 rows and columns,
unless there are enough matrices to give each thread its own. LU, Cholesky and QR decompositions consist of steps:

1. One thread factorizes a block of columns.
2. All threads apply the result to the columns behind it. One of them begins with the next block and factorizes it as
   soon as it is up to date, so the others rarely have to wait for this.

Every thread calls SciPy's library for its part. The threads of the library itself are less efficient and compete with
ours, so only eigenvalue problems that take more than 10 ms use them.

Milliseconds for matrices with n rows and columns, XLA | JAX-LLVM (16 threads):

| | n = 100 | n = 300 | n = 1000 | n = 3000 |
|---|---:|---:|---:|---:|
| `cholesky` | 0.04 \| 0.03 | 0.29 \| 0.17 | 7.0 \| 2.4 | 190 \| 42 |
| `lu_factor` | 0.05 \| 0.05 | 0.50 \| 0.27 | 13 \| 3.6 | 365 \| 77 |
| `qr` | 0.18 \| 0.14 | 2.5 \| 0.9 | 60 \| 13 | 1620 \| 257 |
| `eigh` | 0.58 \| 0.59 | 5.8 \| 5.9 | 133 \| 54 | 4190 \| 937 |

### Fourier transforms

Fourier transforms are generated as well (`fourier`, `fourier_kernel`). Short ones inside of loops take less time than
the call of a library, and a library would not share our threads.

* **Algorithms.** The Stockham algorithm is used for lengths with prime factors up to 31. For others, Bluestein's
  algorithm replaces the transform by a convolution.
* **Many vectors** are transformed at the same time: every SIMD register contains one element of each of them.
* **Single or long vectors.** A single vector would not fill the registers, and a few long ones do not fit into the
  cache. The elements of such a vector are therefore regarded as a matrix, whose columns and rows are transformed in the
  same way. Several threads do this if there are not enough vectors for them.
* **Real vectors** take about half as long as complex ones, because pairs of their numbers are treated as complex
  numbers. It would be simpler to combine two real vectors to a complex one. But then a NaN or large numbers in one of
  them would spoil the spectrum of the other.

Some examples of a transform and its inverse, in microseconds with one thread and 64-bit numbers:

| Vectors | XLA | JAX-LLVM |
|---|---:|---:|
| 64 real numbers | 2.4 | 0.14 |
| 1,024 complex numbers | 8.0 | 4.2 |
| 1,009 complex numbers (a prime number) | 38 | 25 |
| 100 vectors with 256 real numbers | 65 | 41 |
| 100 vectors with 5,000 real numbers | 1,700 | 1,700 |
| 64 x 64 x 64 real numbers | 1,310 | 940 |
| 1,024 x 1,024 complex numbers | 12,900 | 11,900 |

## Parallel execution

The compiler decides where threads work together. This section uses the following terms:

| Term | Meaning |
|---|---|
| Chunk | Iterations of a parallel loop that one thread executes in one go |
| Group | A sequence of operations that is divided as a whole, along a dimension that their arrays have in common |
| Tile | A part of a group that is so small that its intermediate results stay in a cache |
| Team | Threads that exchange partial results, and therefore have to wait for each other |

There are four ways to divide work, from the outermost to the innermost: independent iterations, batches, groups and
single operations.

### Independent iterations

JAX turns `lax.map`, `lax.scan` and `lax.fori_loop` into sequential loops. Their variables include arrays that every
iteration updates, so the iterations seem to depend on each other. An abstract interpretation of the loop body
(`independent_iterations`) finds out whether they really do. If they only touch different elements, or contribute to
sums and the like, chunks of iterations become a parallel loop.

### Batches

`jax.vmap` leaves no trace of itself; it only adds a dimension to arrays. The compiler has to find out which dimensions
belong to a batch (`batch_splitting`, `dimensions`):

1. For each operation, a rule says which dimensions of its operands and results correspond to each other. Most rules
   come from Shardy, which distributes programs over devices. Only solvers and `top_k` have rules of our own. Shardy has
   none for `top_k`, does not know that solvers treat the right-hand sides of linear systems independently, and does not
   know other layouts of their arrays.
2. Dimensions that are connected by these rules form a class.
3. If no operation combines different elements along a class, copies of the whole computation can run at the same time,
   each for a part of the batch.

This works for loops, including those with an unknown number of iterations: each copy stops when its part is finished.

If some operations do combine elements, such as sums over the batch, the copies form a team that exchanges partial
results. A team has at most one member for each processor core, and no other threads help it. Otherwise, all members
would have to wait for one that shares its core.

### Groups

A sequence of operations on arrays with a common dimension is treated like a loop over a batch (`grouping`,
`region_copies`). This has two advantages over dividing one operation after the other: threads are started only once,
and they find most of the data in their caches.

`grouping` arranges the operations in stages. Those that have nothing to do with the dimension come first, followed by a
group of all others. Results that nobody outside of the group needs never exist as a whole, only in parts. This is
important for simulations that generate many random numbers and reduce them to a few results, because threads would
otherwise exchange whole arrays.

Loops belong to such a group like any other operation, even if they take most of the time. There is one exception: a
single thread treats a loop separately if other tiles are better for the loop than for the whole group.

### Single operations

Everything that remains, such as sorting, reductions or matrix products, starts its own parallel loop if it takes long
enough.

### Tiles

On large grids, the bandwidth of the main memory limits the speed of a sequence of operations. Every operation writes an
array that does not fit into the cache, and the next one reads it again.

Dividing a group among threads is not enough to avoid this. Each thread therefore divides its part again, along another
dimension if necessary, so that the intermediate results of one tile stay in its L2 cache. A single thread does the
same. For one time step of a three-dimensional flow in JAX-Fluids (64 x 64 x 64 cells), this reduces the run time from
341 to 195 ms with one thread, and from 141 to 50 ms with eight.

Some groups need smaller tiles:

| Content of the group | Size of a tile | Its arrays stay in |
|---|---|---|
| Operations on large arrays | `JAX_LLVM_TILE_SIZE` | the L2 cache |
| The same with loops, which read and write their variables in every iteration | a quarter of this | the L1 cache |
| Calculations with a few numbers for each element of a batch, such as the state of a small system | a quarter of this | the L1 cache |
| The same, repeated by a loop, as for the solution of a differential equation | 8 to 32 elements, about 2.5 KB | registers |

In the last case, LLVM unrolls the loops over the elements completely and keeps their values in registers. Even smaller
tiles would be slower: a processor executes several instructions at the same time, but not if each of them needs the
result of the previous one. These sizes are the same for all processors, since most of them have 512 bytes of vector
registers (AVX2 as well as NEON).

**Limitation.** Operations that read neighbors along a dimension, such as stencils and `jnp.roll`, cannot be divided
along it, because the analysis only relates elements with the same index. A group ends at such an operation, and the
arrays in between are stored as a whole. The speed on large grids then depends on the main memory. If a program reads
neighbors along one dimension at a time, like the sweeps of a finite volume method, each sweep can still be divided
along the other dimensions.

### Uneven loops

`jax.vmap` turns a batch of loops into a single one, which runs until the last element of the batch is finished. If the
numbers of iterations are different, much of this work is in vain.

The copies of a loop for different parts of the batch end independently of each other, so small parts avoid much of this
work. A single thread therefore divides the batch into tiles of 16 elements, for which SIMD instructions are still
efficient. Several threads get more parts than usual, and more chunks of independent iterations. This also distributes
the work more evenly.

Milliseconds for irregular loops with 16 threads, compared to parallel iterators of rayon that treat the elements one by
one:

| | rayon | `lax.map` | `jax.vmap` | XLA (`jax.vmap`) |
|---|---:|---:|---:|---:|
| Mandelbrot set, 240,000 points, up to 200 iterations | 1.36 | 1.47 | 1.29 | 51.6 |
| 2,000 loops with 0 to 1,999 iterations | 0.82 | 0.84 | 0.14 | 3.05 |
| 2,000 loops, 2 % with 50,000 iterations, the others with 200 | 1.04 | 1.02 | 1.62 | 76.0 |

### Layout of batches

`jax.vmap` puts the batch first: the states of 1000 systems with three variables are an array of shape [1000, 3].
Whenever a calculation needs one of the variables, the processor has to collect it from many places. This often takes
longer than the calculation itself. In an array of shape [3, 1000], SIMD instructions load several elements of the batch
at once, as in a program that was written for this purpose.

The copies of operations that work on a tile may therefore have the batch as the last dimension of all arrays
(`batch_layout`). Their arguments and results keep the original layout, and so do operations without a rule for this
change. If the arrays are small enough, a single tile contains the whole batch.

Nanoseconds per system and step for 1000 systems of differential equations and the classical Runge-Kutta method with one
thread:

| | Lorenz | pendulum | linear, 4 variables | rigid body |
|---|---:|---:|---:|---:|
| XLA | 7.2 | 18.2 | 10.5 | 27.4 |
| batch first | 4.5 | 6.7 | 10.7 | 17.5 |
| batch last | 2.0 | 4.4 | 3.5 | 6.2 |
| batch last, tiles for registers | 1.4 | 3.9 | 3.2 | 4.5 |

The change does not always pay off. The compiler estimates this by counting three kinds of elements:

* those that calculations do not have to collect any more (a gain),
* those of arguments and results that have to be stored in another order (a loss),
* those that have been neighbors before, as in products of larger matrices (a loss).

There are two special cases:

* If all elements of a batch are multiplied by the same matrix, they become the columns of a product, whose factors need
  not be copied.
* Arguments that do not fit into the cache count more. Calculations hide the time for reading them from the main memory,
  but a separate loop that only copies them does not, in particular if several threads do this at the same time.

### Which way is best

All classes of dimensions are candidates, and the plan with the shortest estimated time is used. For each candidate, a
plan contains the number of parts, the work that every part repeats, and the time for exchanging partial results. The
estimates take the following into account:

* **Contiguous parts are preferred**, since the innermost loops stay long.
* **Repeated work.** Some operations prepare their operands. Matrix products, for example, copy factors or load them
  into the cache. Every part repeats this for those operands that are not divided.
* **Even parts.** If a batch consists of a few hundred elements, the sizes of the parts are chosen such that all threads
  get the same number of elements.
* **Tiles have a cost model of their own** (`tiles`), because a single thread only gains something from arrays that stay
  in its cache or from another layout.

Since the times are only estimates, a plan has to be clearly better: several threads have to save 10 to 30 % of the time
that one of them needs, and tiles 3 %. Between a group and separate parallel loops, however, the group is preferred,
because threads exchange less data then.

Even if several threads are available, a single one may be the best choice. Loops for small batches are often too short,
or their parts would have to exchange results too often.

## Estimated times

The estimates have two purposes: they distinguish work that is worth starting threads for from work that is not, and
they put the plans for dividing it into the right order. Rough estimates are sufficient for this.

Rules register how long their operation takes per element, in nanoseconds with one thread (`registry.OPERATION_TIMES`).
`execution_estimates` derives the times of loops, the size of temporary arrays, and how many parallel loops there would
be. Arrays that exceed the shared cache take additional time, which more threads do not reduce.

Values that depend on the computer are treated as follows:

| Value | Where it comes from |
|---|---|
| Number of threads | Processors that the process may use, including the limits of containers; option `JAX_LLVM_NUM_THREADS` |
| Processor cores | Operating system; teams are not larger, because their members wait for each other |
| Vector registers, instructions | LLVM's description of the processor |
| Memory for intermediate results of a tile | Option `JAX_LLVM_TILE_SIZE` or profile, 64 KiB by default |
| Time until other threads start to work | Option `JAX_LLVM_THREAD_START_TIME` or profile, 1 µs by default |
| Time until idle threads sleep | Option `JAX_LLVM_ACTIVE_WAITING_TIME` or profile, 5 ms by default |
| Durations of operations, sizes of caches, shares, thresholds | Defaults that a profile can change |
| Size of the main memory | Operating system; limits the memory that is kept, and the number of threads if each needs a lot |
| Whether storing single elements of a vector is slow | Name of the processor, see `processor.has_slow_masked_stores` |

The time for starting threads determines most other thresholds of parallel loops (`parallel.ThreadCosts`). The defaults
of all constants have been measured on a single computer (Zen 3), so they are not the best ones for others. They
influence the speed, but never the results apart from rounding.

**How constants work.** Each constant is defined where it is used, with a unit and a wide range (`constants.constant`).
`lower_program` applies the values of the profile to the thread that compiles, by means of a `ContextVar`. Constants of
the group `runtime` are handed over to the C++ library instead. They do not change any code, so they do not belong to
the key of JAX's persistent cache.

The [tuner](options.md#the-tuner) relies on the fact that constants only influence decisions: it lowers a program with
many values, but compiles and measures only those versions whose LLVM IR differs.

**Why the tile size is not derived from the size of the cache.** This would be easy, but sums are computed tile by tile,
so the last digits of results would depend on the computer.

## Machine code

### Compiling with several threads

LLVM compiles a function with a single thread. `function_splitting` therefore divides large functions, at positions
where no loop or branch is open, or at the corresponding positions within a loop. Each part has to meet three
conditions:

* It does not own memory whose address it returns.
* It contains all uses of a mutable variable or none.
* It runs long enough for the call to be negligible.

The division does not depend on the number of threads, so neither do the results.

The functions are then distributed over several modules, which threads optimize and compile at the same time
(`machine_code`). llvmlite protects all of its functions with a lock, so these calls use its C interface directly. Each
thread has its own LLVM context. LLVM inlines functions only within a module, so every module gets copies of the small
functions that it needs.

### Object files

Object files are stored in the shell, and `loader` links them with LLVM's just-in-time linker. This is JITLink on Linux,
and RuntimeDyld on Windows. The object files have the ELF format on Windows, too, because this avoids Windows-specific
limitations for the distance between code and data. Native functions are referred to by names, so an executable from the
cache works in another process.

### Helping LLVM to generate fast code

**Interleaved loops.** A processor core executes several SIMD instructions at the same time, but not if each of them
needs the result of the previous one, as in random number generators and most mathematical functions. LLVM can compute
several vectors of elements at once to avoid this, but only does so if it expects that all values fit into registers.
This limit is too strict: loops with at least 64 iterations are up to 26 % faster if they always treat four vectors at
once. Loops with more than 256 instructions are left as they are, since they contain enough independent instructions.

**Constants.** Threads execute functions that receive the values of the surrounding code in memory. LLVM then does not
know which of them are constant, and cannot replace divisions by multiplications, for example. Numbers that only depend
on constants are therefore computed again in each function (`FunctionBuilder.calculate`). Without this, random integers
would take 50 % longer.

**Reductions of selected elements.** LLVM exchanges `max(x, condition ? y : -inf)` with the selection, and does not
recognize the reduction afterwards. A `freeze` instruction prevents this, so that `nanmax` or a maximum with a mask uses
SIMD instructions, too.

**Masked stores.** LLVM replaces `x[i] = condition ? y : x[i]` by instructions that store only some elements of a
vector. Every `while_loop` under `vmap` contains such code for all of its variables. The instruction takes 18
micro-operations on AMD processors from Zen to Zen 4, and 3 on those of Intel
([uops.info](https://uops.info/html-instr/VMASKMOVPD_M256_YMM_YMM.html)). For these AMD processors, a `freeze`
instruction hides the condition from LLVM.

### Defects of LLVM

LLVM 22 sometimes merges vectors that are stored to the same array on the stack before all of them have been computed
(in its pass SROA). Marking the beginning of the array's lifetime prevents this. Optimized modules are verified
nevertheless, because invalid ones would stop the process. If one is invalid, XLA executes the program.

## Compile time

The first call of the 66 programs in `benchmarks/` took 1.4 times as long as with XLA (geometric mean, December 2026).
These are the shares of the total time:

| Programs | Our Python code | LLVM | Tracing by JAX, and others |
|---|---:|---:|---:|
| Short programs | 16 % | 39 % | 45 % |
| Scientific programs | 20 % | 44 % | 36 % |
| Kinds of loops and large operations | 18 % | 43 % | 39 % |
| Popular packages | 44 % | 36 % | 20 % |
| All | 32 % | 39 % | 29 % |

JAX needs the same time for tracing with XLA. If our Python code took no time at all, the first call would still take
1.1 times as long as with XLA. This is the limit for what a translation into a faster language can achieve.

For the largest program (JAX-Fluids in three dimensions), the first call takes 8.2 seconds instead of 3.4, and almost half
of this is our Python code. One half to two
thirds of it is the analysis that decides how to divide the work (`batch_splitting`, `dimensions`,
`execution_estimates`). It considers the same operations several times, because a tile is divided again, and each time
its operations are copied. These measures limit the cost:

* Operations with the same name, types and attributes share what is known about them (`FunctionAnalyses.facts`). In the
  largest program, this is true for 95 % of the operations.
* Loops are only estimated if the duration of the operations does not suffice for a decision.
* The type of a value, which MLIR has to print, is only read once (`mlir_reader.remembered_types`).
* Python does not search for reference cycles in the meantime (`garbage_collection`), which took 15 % of the time.

**Several programs at once.** LLVM runs in several threads, but our Python code does not. If a program compiles in
several threads, they wait for each other, and for the thread that traces the next function. With
`JAX_LLVM_COMPILE_PROCESSES`, other processes compile large programs (`compile_processes`). They get StableHLO and the
settings through a pipe and return what would be stored in the shell. For a problem of trajectory optimization whose
seven largest programs are compiled in threads, the time until the optimizer has finished three iterations decreased
from 39 to 22 seconds with four processes. Seven were not faster, because the largest program alone takes 17 seconds.

Whatever another process cannot do, for example because a library has registered functions with XLA that it does not
know, is done in the process of the user. Errors are therefore the same. `multiprocessing` is not used, because it
would execute the user's script again on Windows and macOS.

**Reproducible code.** The generated code only depends on the program and the options. In particular, it must not depend
on the order of sets, since that of most objects changes with their addresses. After a change of the compiler that
should not affect the code, one can therefore compare the code before and after it.

## Numerical results

* **Rounding.** A multiplication and an addition may be fused, which omits the rounding of the product. This does not
  happen if another operation needs the product as well, because algorithms that calculate rounding errors rely on it.
  The order of summation in reductions is not specified. XLA does the same. `JAX_LLVM_FAST_MATH` permits further
  transformations.
* **Repeated executions** of a program give identical results: loops are divided in the same way every time, and partial
  results are combined in a fixed order. The results may depend on the number of threads and on the options.
* **Half precision.** Such numbers are computed in single precision and rounded after every operation. Sums are
  accumulated in single precision.
* **Mathematical functions** always give the same result for the same argument, no matter where in an array it stands:
  single elements and the remainders of loops use the same SIMD function as the rest. These functions come from glibc
  (libmvec) if it has them, and from [SLEEF](https://sleef.org) otherwise. Their errors are below 4 units in the last
  place, or 6 for a logarithm in single precision, see [compatibility](compatibility.md#accuracy).
* **Floating-point mode.** Threads of the pool take over the mode of the thread that starts a loop. Python callbacks run
  in the default mode.

## The runtime library

`runtime/` contains about 1,300 lines of C++ (without empty ones): the thread pool, memory, communication between
devices, the FFI handler, and the mathematical functions that some platforms lack.

### The thread pool

A parallel loop in a compiled program often takes only a few microseconds, and there may be thousands of them per
second. Starting one must therefore cost very little. A loop is a job in a fixed table. Workers take chunks from their
own range first, then from others. Loops can be nested, and several threads can start loops at the same time.

Time for a loop with 64 chunks and 16 threads (median, µs):

| Work in the loop | 0 | 5 µs | 20 µs | 100 µs | 1000 µs |
|---|---:|---:|---:|---:|---:|
| our pool | 0.34 | 1.63 | 2.02 | 6.97 | 63.4 |
| LLVM's OpenMP | 1.87 | 1.90 | 2.56 | 7.60 | 64.3 |
| oneTBB | 3.03 | 3.62 | 5.55 | 12.2 | 79.8 |
| rayon | 9.39 | 9.91 | 11.1 | 16.5 | 78.8 |

This difference is why the pool is our own code instead of one of these libraries. OpenMP comes close, but several
packages in the same process may bring along different versions of its runtime, which is a well-known source of trouble.

### Waiting and waking

**Before they sleep, idle workers wait actively.** Those beyond the number of processor cores only do so for 50 µs.
Waiting threads use the processor's instruction for this purpose, and leave the processor to others every 50 µs.

Waking a worker takes about 50 µs, too, but this is not the main reason for waiting. On a Ryzen 7 5700X, the clock
frequency fell from 4.6 to between 1 and 2 GHz for several milliseconds whenever all cores woke up at once and worked on
large arrays. GCC's OpenMP shows the same effect if its threads sleep (`OMP_WAIT_POLICY=passive`).

**Sleeping workers are only woken if this is worthwhile.** The compiler tells how long a loop will take, but this
estimate can be much too short, for example if the number of iterations depends on the data. The thread that has started
a loop therefore looks at the clock after each of its chunks. It wakes the others as soon as the loop, together with
those right before it, has taken 50 µs without their help.

### Teams

If the parts of a loop exchange data, each of them needs a thread of its own, and all of them wait for the slowest one.
Two members that share a processor core would slow down the whole team. The operating system distributes busy threads
over the cores, but only after some milliseconds, and the next team may start much earlier.

Teams therefore consist of the same workers again and again, which stay on the cores that they have once been given.
Others only take their places if they are busy with something else for more than 50 µs.

### BLAS and LAPACK

JAX-LLVM calls the BLAS and LAPACK library that SciPy uses, and loads it when a program needs it for the first time. We
do not have to build and ship a library of our own this way.

**Threads.** The threads of the library would compete with ours, so nearly all calls may only use one, and our loops
divide large problems. Such a loop has at most one thread for each processor core. Two of them would not be faster than
one, because these routines use all that a core offers.

OpenBLAS also accepts a callback that executes its loops, for example in our pool. However, its variant with POSIX
threads (version 0.3.34) then confuses the buffers of simultaneous calls, which leads to wrong results.

**Limiting the threads** works differently for each library (`blas_threads.cc`):

* **OpenBLAS with POSIX threads**, which the wheels of SciPy contain, has one limit for the whole process. The number of
  active loops and calls determines it, and the original value returns after the last one. A limit that somebody else
  has set in the meantime stays as it is. On Windows, simultaneous calls would wait forever or give wrong results if
  this limit changed while the library uses its threads, so it never may use them there.
* **OpenBLAS with OpenMP**, which conda-forge also offers, has a limit for every thread. After a call of
  `openblas_set_num_threads`, for example by threadpoolctl, version 0.3.34 ignores these limits, and would wait forever
  for threads that OpenMP does not provide. In this case, the limit for the process is used here as well.
* **MKL**, which Anaconda installs, also has a limit for every thread.


## Building and platforms

`packaging/build_wheels.py` builds the wheels for Linux (x86-64 and ARM) and Windows on one computer. The Zig compiler
contains the headers and libraries that this requires. The library uses no Python API, so one wheel per platform fits
all versions of Python (`py3-none-…`). It is linked against glibc 2.27, like jaxlib.

SLEEF is linked statically, because Windows, ARM and old versions of glibc have no or fewer SIMD functions. The
functions that a program calls are chosen when it is compiled, depending on the instructions of the processor.

Installing from source needs CMake 3.28 and a compiler for C++20, for example GCC 11.

## Tests

* **Comparison with XLA.** `tests/` compares the results of programs with those of XLA. Options of pytest repeat all
  tests under more difficult conditions:

  | Option | Effect |
  |---|---|
  | `--parallelize-all` | Uses threads for the shortest loops |
  | `--divide-all` | Divides functions into the smallest possible parts |
  | `--within while\|map\|vmap\|shard_map` | Executes every program within a loop, a batch or on several devices |
  | `--batch-last` | Changes the layout of every batch |
  | `--random-constants` | Changes the values of constants |

* **Random programs.** `tests/random_programs.py` generates programs whose results have to agree with those of XLA for
  several numbers of threads and options. This has found mistakes that no other test had noticed. The workflow
  `test.yml` tries new programs every night.
* **Uninitialized memory.** On Linux, new memory contains garbage during all tests, so that programs which read what
  they have not written fail.
* **Known gaps** have tests that are expected to fail, or are listed in [compatibility](compatibility.md#known-gaps).
* **Data races.** `--detect-races` records all memory accesses of generated code and reports conflicts between threads.
  The thread pool itself is checked with ThreadSanitizer.
* **JAX's own tests.** `tests/jax_suite` runs the relevant part of JAX's test suite. `suite.toml` lists the files, and
  the tests that are expected to differ, with the reasons.
* **Benchmarks.** `benchmarks/` compares run times, compile times and memory with XLA.

## Where to find what

| Files in `src/jax_llvm/` | Content |
|---|---|
| `plugin`, `interception`, `settings` | Start, replaced functions of JAX, options |
| `constants`, `profiles`, `tune/` | Constants that depend on the computer, files with other values, and the search for them |
| `program`, `shell`, `loader` | Compiled programs: how they are stored, given to XLA and linked |
| `runtime_library`, `native_functions`, `callbacks` | The C++ library and other functions that programs call, including those written in Python |
| `processor`, `element_types` | Properties of the computer, and of numbers |
| `compiler/lowering`, `registry`, `operations/` | Rules for all operations. Not described above: `control_flow`, `data_movement`, `scatter`, `windows`, `random_numbers`, `custom_calls`, `foreign_calls`, `collectives` |
| `compiler/legalization`, `loop_invariants`, `mlir_reader`, `mlir_writer` | Changes of the StableHLO module, and access to it |
| `compiler/analysis`, `shared_results`, `memory_planner`, `tensors`, `transposition` | What is stored, where, and in which order |
| `compiler/garbage_collection` | Pauses Python's search for reference cycles during the compilation |
| `compiler/independent_iterations`, `batched_loops`, `dimensions`, `grouping`, `batch_splitting`, `region_copies`, `batch_layout`, `tiles`, `parallel` | How work is divided |
| `compiler/execution_estimates`, `solver_estimates` | Estimated times |
| `compiler/ir_builder`, `llvm_module`, `math_functions`, `function_splitting`, `machine_code` | From LLVM IR to machine code |
| `compiler/device_programs` | Programs for several devices |
