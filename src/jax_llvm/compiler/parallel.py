"""Distributes loops over the threads of the pool.

A parallel loop is divided into chunks.  The code for a chunk becomes an LLVM
function of its own, which the threads call for one chunk after another.  Values
that it needs from the enclosing function are handed over in a table.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..constants import constant
from ..processor import core_count, memory_size
from .function_splitting import define_in_parts
from .ir_builder import ELEMENTS_FOR_SIMD, FunctionBuilder, Index
from .llvm_module import FunctionBody, FunctionDefinition, Value
from .tensors import MEMORY_TIME_PER_BYTE, SIMPLE_OPERATION_TIME, Tensor, computation_graph

# Multiples of the time until other threads begin to work on a loop, see ``ThreadCosts``
MINIMUM_LOOP_TIME = constant(
    "parallel.minimum_loop_time",
    5.0,
    (0.1, 1000),
    "times thread_start_time that a loop needs, so that threads share it",
)
MINIMUM_CHUNK_TIME = constant(
    "parallel.minimum_chunk_time", 0.7, (0.01, 100), "times thread_start_time that a chunk of a loop needs"
)
LOOP_OVERHEAD = constant(
    "parallel.loop_overhead", 10.0, (0.1, 1000), "times thread_start_time that a loop costs altogether"
)
# Loops whose chunks may take different times can have shorter ones, since these may take much longer than estimated.
UNEVEN_CHUNK_TIME = constant(
    "parallel.uneven_chunk_time", 0.25, (0.01, 1), "of minimum_chunk_time that a chunk of an uneven loop needs"
)
SHARE_OF_SEQUENTIAL_TIME = constant(
    "parallel.share_of_sequential_time", 0.7, (0, 1), "of the time of one thread that several may need for a loop"
)
# Nanoseconds for fetching a number from the cache of another processor core.
EXCHANGE_TIME_PER_ELEMENT = constant(
    "parallel.exchange_time_per_element",
    1.5,
    (0.01, 1000),
    "ns for fetching a number from the cache of another processor core",
)
# More chunks than threads balance the load if some of the threads are slower, or if the chunks take different times.
CHUNKS_PER_THREAD = constant("parallel.chunks_per_thread", 4, (1, 64), "chunks of a loop for each thread")
UNEVEN_CHUNKS_PER_THREAD = constant(
    "parallel.uneven_chunks_per_thread", 16, (1, 256), "the same if the chunks may take different times"
)
# Chunks of contiguous elements consist of full SIMD registers and cache lines.
ELEMENTS_PER_CHUNK_UNIT = constant(
    "parallel.elements_per_chunk_unit", 16, (1, 256), "contiguous elements that belong to the same chunk"
)
CACHE_LINE_BYTES = 64
LONGEST_TIME = 10**9  # nanoseconds; it does not matter for the thread pool if loops take even longer
# Loops run on fewer threads if the temporary arrays of all of them would take up more than this part of the memory.
TEMPORARY_MEMORY_SHARE = constant(
    "parallel.temporary_memory_share",
    0.25,
    (0, 1),
    "of the main memory that the temporary arrays of all threads may use",
    maximum=1,
    also_affects="the memory that programs need",
)
# Reductions to more elements than this are expensive: threads compute as few partial results as possible.
CHEAP_PARTIAL_RESULTS = constant(
    "parallel.cheap_partial_results",
    256,
    (1, 100_000),
    "elements up to which every chunk computes its own partial result",
)
# Address of the state of the current execution, see ``Execution`` in ``runtime/program.h``.  It begins with the
# address of an error or zero, the number of the device and the address of the memory that all devices share.
EXECUTION = Value("ptr", "%execution")


def evaluation_time(tensors: Iterable[Tensor]) -> float:
    """Estimated time in nanoseconds for computing one element of each of the tensors."""
    return sum(tensor.time_per_element for tensor in computation_graph(tensors))


def combination_time(element_count: int, part_count: int) -> float:
    """Estimated time in nanoseconds for initializing and combining partial results."""
    return 2 * element_count * part_count * (SIMPLE_OPERATION_TIME.value + 8 * MEMORY_TIME_PER_BYTE.value)


@dataclass(frozen=True)
class ThreadCosts:
    """What it costs to distribute work among threads, in nanoseconds.

    Computers differ in the time until other threads begin to work on a loop,
    provided that they are active.  Everything else is estimated from it.
    """

    start_time: float
    thread_count: int  # of the whole program

    @property
    def minimum_loop_time(self) -> float:
        """How long a loop has to take, so that it is worthwhile to start other threads."""
        return MINIMUM_LOOP_TIME.value * self.start_time

    @property
    def minimum_chunk_time(self) -> float:
        return MINIMUM_CHUNK_TIME.value * self.start_time

    @property
    def loop_overhead(self) -> float:
        """The whole cost of a parallel loop: threads also wait for each other, and find less in their caches."""
        return LOOP_OVERHEAD.value * self.start_time

    def exchange_time(self, element_count: int) -> float:
        """Time until all members of a team, who may have to wait for the slowest one, have combined their results."""
        return self.start_time + EXCHANGE_TIME_PER_ELEMENT.value * element_count


class UnsafeParallelLoop(Exception):
    """The iterations of a loop cannot be executed at the same time, although this seemed to be possible."""

    def __init__(self, loop):
        super().__init__()
        self.loop = loop


class Division:
    """Divides the index space of a loop nest into chunks of (almost) equal size."""

    def __init__(self, shape: Sequence[int], wanted_chunks: int):
        """Outer dimensions are divided first."""
        chunk_shape = []
        for dimension, size in enumerate(shape):
            chunk_size = -(-size // wanted_chunks)
            if dimension == len(shape) - 1 and chunk_size > ELEMENTS_PER_CHUNK_UNIT.value:
                chunk_size = min(size, -(-chunk_size // ELEMENTS_PER_CHUNK_UNIT.value) * ELEMENTS_PER_CHUNK_UNIT.value)
            chunk_shape.append(chunk_size)
            wanted_chunks = -(-wanted_chunks // -(-size // chunk_size))
        self._set_chunk_shape(shape, chunk_shape)

    @classmethod
    def into_blocks(cls, shape: Sequence[int], chunk_shape: Sequence[int]) -> Division:
        division = cls.__new__(cls)
        division._set_chunk_shape(shape, chunk_shape)
        return division

    def _set_chunk_shape(self, shape: Sequence[int], chunk_shape: Sequence[int]) -> None:
        self.shape = tuple(shape)
        self.chunk_shape = tuple(chunk_shape)
        self.counts = [-(-size // chunk_size) for size, chunk_size in zip(shape, chunk_shape)]

    @property
    def chunk_count(self) -> int:
        return math.prod(self.counts)

    def ranges(self, builder: FunctionBuilder, chunk: Index) -> tuple[list[Index], list[Index]]:
        """First indices and sizes of a chunk."""
        starts: list[Index] = []
        sizes: list[Index] = []
        remaining = builder.index_as_value(chunk)
        for dimension in reversed(range(len(self.shape))):
            size, chunk_size, count = self.shape[dimension], self.chunk_shape[dimension], self.counts[dimension]
            part: Index = 0
            if count > 1:
                is_last = all(other == 1 for other in self.counts[:dimension])
                part = remaining if is_last else builder.binary("urem", remaining, Value("i64", str(count)))
                remaining = remaining if is_last else builder.binary("udiv", remaining, Value("i64", str(count)))
            starts.append(builder.index_multiply(part, chunk_size))
            builder.declare_range(starts[-1], 0, (count - 1) * chunk_size)
            if size % chunk_size == 0:
                sizes.append(chunk_size)
            else:
                sizes.append(builder.index_min(builder.index_subtract(size, starts[-1]), chunk_size))
                builder.declare_range(sizes[-1], 1, chunk_size)
        return starts[::-1], sizes[::-1]


NO_MEMORY = Value("ptr", "null")


class Team:
    """Threads that execute the same code at the same time, each of them for its own part of the data.

    They synchronize and exchange data by means of a small amount of shared
    memory, which is zero at the beginning.
    """

    def __init__(self, member: Index = 0, member_count: int = 1, shared_memory: Value = NO_MEMORY):
        self.member = member
        self.member_count = member_count
        self.devices = list(range(member_count))  # numbers of the devices that the members represent
        self.is_inseparable = False  # whether members may wait for each other, so that none of them can leave early
        self.shared_memory = shared_memory
        self.shared_bytes = 0
        self.offsets: dict = {}  # what the shared memory is used for -> position

    def shared_offset(self, purpose, byte_size: int) -> int:
        """Reserves shared memory; the same purpose always gets the same memory."""
        if purpose not in self.offsets:
            self.offsets[purpose] = self.shared_bytes
            self.shared_bytes += (byte_size + CACHE_LINE_BYTES - 1) // CACHE_LINE_BYTES * CACHE_LINE_BYTES
        return self.offsets[purpose]


class WorkSharing:
    """Generates parallel loops for a program that is being lowered."""

    def __init__(self, lowering, thread_count: int, costs: ThreadCosts):
        self.lowering, self.costs = lowering, costs
        self.thread_count = thread_count  # threads that are available at the current position
        self.team = Team()
        self.device: Index = 0  # number of the device whose work the current code does, see ``jax.shard_map``
        self._region_count = 0
        self._has_callbacks = False  # whether the code of the current chunk calls back into Python
        self.needs_whole_cores = False  # whether it uses all SIMD units and caches of a processor core, like BLAS

    def join_devices(self, device_count: int) -> None:
        """Several devices execute the current function at the same time, which form a team."""
        builder = self.lowering.builder
        self.device, shared_memory = (
            builder.load(type_name, builder.element_pointer(EXECUTION, "i64", position), 8)
            for position, type_name in enumerate(("i64", "ptr"), 1)
        )
        builder.declare_aliases(shared_memory)
        self.team = Team(self.device, device_count, shared_memory)
        self.team.is_inseparable = True

    def chunk_count(self, time: float, reused_bytes: int = 0, is_uneven: bool = False) -> int:
        """Number of chunks for a loop with this estimated duration in nanoseconds; 1 means sequential execution.

        If every chunk works on a part of some data many times, these parts are made small enough for the cache.
        ``is_uneven`` means that the durations of the chunks depend on the data.
        """
        if self.thread_count == 1 or time < self.costs.minimum_loop_time or time == 0:
            return 1
        chunks_per_thread, chunk_time = CHUNKS_PER_THREAD.value, self.costs.minimum_chunk_time
        if is_uneven:  # and may take much longer than estimated
            chunks_per_thread, chunk_time = UNEVEN_CHUNKS_PER_THREAD.value, chunk_time * UNEVEN_CHUNK_TIME.value
        possible_chunks = time // chunk_time if chunk_time else math.inf
        wanted_chunks = max(chunks_per_thread * self.thread_count, reused_bytes // self.lowering.cache_bytes)
        chunk_count = int(max(2, min(possible_chunks, wanted_chunks)))
        if chunk_count > self.thread_count:  # Every thread should get the same number of chunks.
            chunk_count = round(chunk_count / self.thread_count) * self.thread_count
        return chunk_count

    @property
    def team_size(self) -> int:
        """Number of threads that do not have to share a processor core with each other.

        Two threads on the same core slow each other down, and all members of a
        team have to wait for the slowest one.
        """
        return min(self.thread_count, core_count())

    def time_limit(self, other_time: float, share: float | None = None) -> float:
        """How long a parallel loop may take, so that it is worthwhile if ``other_time`` is needed otherwise."""
        share = SHARE_OF_SEQUENTIAL_TIME.value if share is None else share
        return share * other_time - self.costs.minimum_chunk_time if self.costs.start_time else math.inf

    def has_enough_iterations(self, iteration_count: int, time: float) -> bool:
        """Whether a loop can keep the threads busy, so that its iterations need not be divided further."""
        return 2 * iteration_count > min(self.thread_count, self.chunk_count(time))

    def loop_nest(
        self,
        shape: Sequence[int],
        body: Callable[[list], None],
        time_per_iteration: float,
        boundaries: Mapping[int, Sequence[int]] | None = None,
        unroll: bool = True,
    ) -> None:
        """Like the loop nest of the builder, but iterations may be executed at the same time.

        Therefore they must not write to the same memory; temporary variables
        have to be created by ``body``.  Long bodies should not be unrolled.
        """
        self.for_ranges(
            shape,
            lambda starts, sizes: self.lowering.builder.loop_nest(sizes, body, starts, boundaries, unroll),
            time_per_iteration * math.prod(shape),
        )

    def for_ranges(self, shape: Sequence[int], body: Callable[[list, list], None], time: float) -> None:
        """Call ``body(starts, sizes)`` for index ranges that together cover ``shape``."""
        chunk_count = self.chunk_count(time)
        if chunk_count > 1:
            division = Division(shape, chunk_count)
            if division.chunk_count > 1:
                self.for_chunks(
                    division.chunk_count, lambda chunk: body(*division.ranges(self.lowering.builder, chunk)), time
                )
                return
        body([0] * len(shape), list(shape))

    def for_tiles(self, tile_count: int, body: Callable[[Index], None]) -> None:
        """Execute ``body(tile)`` for one tile after the other in the current thread, without the help of others."""
        builder = self.lowering.builder
        enclosing = self.team, self.thread_count, builder.unroll_limit
        # Even in a tile of 8 units, loops over all units remain loops.  With straight-line code, LLVM does not always
        # find out that it can treat several units at once.
        self.team, self.thread_count, builder.unroll_limit = Team(), 1, ELEMENTS_FOR_SIMD.value - 1
        self.lowering.region_depth += 1
        builder.loop(tile_count, body, unroll=False)
        self.lowering.region_depth -= 1
        self.team, self.thread_count, builder.unroll_limit = enclosing

    def for_chunks(
        self,
        chunk_count: int,
        body: Callable[[Index], None],
        time: float,
        exchanges_data: bool = False,
        used_count: Index | None = None,
    ) -> None:
        """Let the threads execute ``body(chunk)`` for all chunks.

        Chunks are distributed in any order, unless their code exchanges data.
        In this case the members of a team execute all of them at the same time.
        The estimated time without other threads determines whether to wake any.
        ``used_count`` is the number of chunks if it is only known at run time.
        """
        lowering, builder = self.lowering, self.lowering.builder
        enclosing = self.team, self.thread_count, self._has_callbacks, self.needs_whole_cores
        if chunk_count == 1:
            self.team = Team()
            body(0)
            self.team = enclosing[0]
            return
        symbol = f"parallel{self._region_count}"
        self._region_count += 1
        chunk = builder.parameter("i64", f"%{symbol}_chunk")
        builder.declare_range(chunk, 0, chunk_count - 1)
        team = self.team = Team(chunk, chunk_count, Value("ptr", f"%{symbol}_shared"))
        builder.declare_aliases(team.shared_memory)
        # For loops within the chunks.  Those of a team should not have to share a processor core with other threads.
        self.thread_count = max(1, (self.team_size if exchanges_data else self.thread_count) // chunk_count)
        self._has_callbacks = self.needs_whole_cores = False
        enclosing_memory = lowering.memory
        with lowering.separate_memory(f"%{symbol}_block") as memory, builder.outlined() as code:
            body(chunk)
        captured = builder.capture(code)
        has_callbacks, needs_whole_cores = self._has_callbacks, self.needs_whole_cores
        self.team, self.thread_count, self._has_callbacks, self.needs_whole_cores = enclosing
        self.needs_whole_cores |= needs_whole_cores

        needs_team = team.shared_bytes > 0
        own_offsets, own_bytes = memory.arena_offsets()
        slot_count = chunk_count
        if not needs_team:
            affordable = TEMPORARY_MEMORY_SHARE.value * memory_size() // max(1, own_bytes)
            useful_threads = self.team_size if needs_whole_cores else self.thread_count
            slot_count = max(1, int(min(chunk_count, useful_threads, affordable)))
        arena = lowering.scratch(team.shared_bytes + slot_count * own_bytes)
        enclosing_memory.resume_reuse()
        if needs_team:
            builder.memory_set(arena.pointer, 0, team.shared_bytes)
        blocks = dict(zip(memory.names, own_offsets))
        captured = [value for value in captured if value.name not in (chunk.name, team.shared_memory.name, *blocks)]
        self._define_chunk_function(symbol, code, captured, blocks, own_bytes, team)

        whole_time = int(min(time, LONGEST_TIME))
        used_count = chunk_count if used_count is None else used_count
        counts = [chunk_count] if needs_team else [used_count, slot_count, whole_time]
        self.call_runtime(
            "jax_llvm_run_team" if needs_team else "jax_llvm_parallel_for",
            [
                Value("ptr", f"@{symbol}"),
                [arena.pointer, *captured],
                *map(builder.index_as_value, counts),
            ],
        )
        arena.unpin()
        if has_callbacks:
            self.leave_after_failure()

    def leave_after_failure(self) -> None:
        """Do not continue if a foreign call has failed, in this thread or in another one."""
        self._has_callbacks = True
        if not self.team.is_inseparable:
            builder = self.lowering.builder
            error = builder.emit("i64", f"load atomic i64, {EXECUTION} monotonic, align 8")
            builder.return_if(builder.icmp("ne", error, 0))

    def _define_chunk_function(
        self, symbol: str, code: FunctionBody, captured: list[Value], blocks: dict[str, int], own_bytes: int, team: Team
    ) -> None:
        """The function that the threads call with a table, whose first entry is the address of the temporaries.

        It loads the captured values and selects the memory of the thread.  The
        code itself is in a second function whose parameters do not overlap,
        which helps LLVM to optimize it.
        """
        chunk, slot, context = team.member, Value("i64", "%slot"), Value("ptr", "%context")
        unpack = FunctionBuilder(self.lowering.module)
        arena = unpack.load("ptr", context, 8)
        parameters, arguments = self.lowering.builder.parameters([chunk]), [chunk]
        if team.shared_bytes:
            parameters.append(str(team.shared_memory))
            arguments.append(arena)
        parameters += self.lowering.builder.parameters(captured)
        for position, value in enumerate(captured, 1):
            arguments.append(unpack.load(value.type, unpack.element_pointer(context, "i64", position), 8))
        own_memory = unpack.index_add(unpack.index_multiply(slot, own_bytes), team.shared_bytes)
        own_arena = unpack.element_pointer(arena, "i8", own_memory)
        for name, offset in blocks.items():
            parameters.append(f"ptr noalias {name}")
            arguments.append(unpack.element_pointer(own_arena, "i8", offset))
        unpack.emit_void(f"call void @{symbol}_kernel({', '.join(map(str, arguments))})")
        unpack.emit_void("ret void")
        define_in_parts(self.lowering.builder, FunctionDefinition(f"{symbol}_kernel", parameters, code))
        unpack.finish(symbol, [f"ptr noalias readonly {context.name}", str(chunk), str(slot)])

    def call_runtime(
        self, function: str, arguments: Iterable[Value | Sequence[Value]], return_type: str = "void"
    ) -> Value:
        """Call a function of the runtime library, which receives several values as the address of a table."""
        builder = self.lowering.builder
        self.lowering.module.import_function(function)
        with builder.indivisible():
            values = [argument if isinstance(argument, Value) else builder.table(argument) for argument in arguments]
            return builder.call(return_type, function, values, "nounwind")
