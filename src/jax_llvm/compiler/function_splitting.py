"""Divides large functions, so that several threads can compile them at the same time.

The code between two positions can become a function of its own if no jump
leads into it or out of it.  Such positions are found as follows.  On the way
from the first to the last line, a jump is *open* between the instruction that
jumps and the label where it leads to, whichever comes first.  If the same
jumps are open at two positions, each jump is either completely between them or
completely outside.  This is the case for all positions of a function outside of
its loops and branches, for all positions in the body of one of its loops, etc.

LLVM should still be able to use SIMD instructions.  Therefore loops that contain
no others are never divided.  Mutable variables, such as the counters of loops,
only fit into registers if no other function knows their addresses.  A part
either contains all uses of a variable or none.  In order to find this out, the
code between the first and the last use is treated like a jump, too.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import accumulate, pairwise

from ..constants import constant
from .ir_builder import ABORT_LABEL, INDIVISIBLE_CODE, SCOPE_DECLARATION, FunctionBuilder
from .llvm_module import FunctionBody, FunctionDefinition, Value, compilation_cost, defined_name, names_in

# Limits for the time that LLVM needs for a part, relative to an average instruction.
LARGEST_PART = constant(
    "function_splitting.largest_part",
    1000,
    (50, 100_000),
    "instructions of the largest part of a divided function",
    also_affects="the compile time",
)
SMALLEST_PART = constant(
    "function_splitting.smallest_part",
    250,
    (1, 100_000),
    "instructions of the smallest part of a divided function",
    also_affects="the compile time",
)
DIVIDED_FUNCTION = constant(
    "function_splitting.divided_function",
    2.0,
    (1, 100),
    "times largest_part that a function needs to be divided",
    also_affects="the compile time",
)
# A part has to execute at least this many instructions, otherwise it would matter that LLVM can only keep small arrays
# in registers within a function.
SMALLEST_WORK = constant(
    "function_splitting.smallest_work",
    100_000,
    (1000, 100_000_000),
    "instructions that a part of a function has to execute",
    also_affects="the compile time",
)

_JUMP_TARGET = re.compile(r"label %([\w.]+)")
_ORIGIN = re.compile(r"%([\w.]+) \]")  # the block where a phi node takes a value from
_ITERATION_COUNT = re.compile(r" = icmp slt i64 %next\d+, (\S+)")  # in the line before the last one of a loop


def define_in_parts(builder: FunctionBuilder, function: FunctionDefinition) -> None:
    """Add a function that this builder has generated to its module, and parts of it if it is large."""
    if function.cost > DIVIDED_FUNCTION.value * LARGEST_PART.value:
        function = _divided(builder, function)
    builder.module.define(function)


# -- positions where functions can be divided ------------------------------------------------


class _Structure:
    """The loops and branches of a function.  A position is between two lines: 0 is before the first line."""

    def __init__(self, builder: FunctionBuilder, lines: Sequence[str], names: Sequence[Sequence[str]]):
        """``names`` lists those in each of the lines."""
        variables = {name: name for name in builder.variables}
        for name, base in builder.base_pointers.items():
            if base.name in variables:
                variables[name] = variables[base.name]
        self._variable_uses = [
            (number, variables[name])
            for number, names_of_line in enumerate(names)
            for name in names_of_line
            if name in variables
        ]
        label_lines = {line[:-1]: number for number, line in enumerate(lines) if line.endswith(":")}
        targets = {
            number: found
            for number, line in enumerate(lines)
            if "label %" in line and (found := [name for name in _JUMP_TARGET.findall(line) if name != ABORT_LABEL])
        }
        ends = _ends_of_jumps(lines, targets, label_lines, self._variable_uses)
        open_jumps: frozenset = frozenset()
        indivisible_depth, block = 0, ""
        self.blocks: list[str] = []  # label of the block that contains a position
        self._open_jumps: list[frozenset] = []
        self._positions: dict[frozenset, list[int]] = defaultdict(list)  # where a part can begin or end
        for position, line in enumerate(lines):
            self.blocks.append(block)
            self._open_jumps.append(open_jumps)
            # Labels and phi nodes have to follow the end of the previous block, alias scopes have to be declared
            # next to their pointers, and LLVM only recognizes loops if it sees how they count.
            must_follow = line.endswith(":") or " = phi " in line or SCOPE_DECLARATION in line
            if not (must_follow or block.startswith("latch") or indivisible_depth):
                self._positions[open_jumps].append(position)
            if line.endswith(":"):
                block = line[:-1]
            indivisible_depth += line.startswith(INDIVISIBLE_CODE[0]) - line.startswith(INDIVISIBLE_CODE[1])
            open_jumps ^= ends[position]
        self._repetitions = _known_repetitions(builder, lines, targets, label_lines)
        # Sums for all lines before a position
        self._costs = [0, *accumulate(map(compilation_cost, lines))]
        self._executed_instructions = [0, *accumulate(self._repetitions)]
        self._loop_counts = [0, *accumulate(line.startswith(("loop", "while")) for line in lines)]
        self._live_values = _count_live_values(lines, names)

    def ranges(self) -> Iterator[tuple[int, int]]:
        """The first and the last positions of parts, in ascending order."""
        return self._divide(self._positions[frozenset()])

    def _cost(self, first: int, last: int) -> int:
        return self._costs[last] - self._costs[first]

    def _is_worthwhile(self, first: int, last: int) -> bool:
        """Whether the code between two positions should become a function if it is not too large."""
        if self._cost(first, last) < max(1, SMALLEST_PART.value):
            return False
        work = (self._executed_instructions[last] - self._executed_instructions[first]) / self._repetitions[first]
        return work >= SMALLEST_WORK.value and not self._shares_variables(first, last)

    def _shares_variables(self, first: int, last: int) -> bool:
        """Whether there are uses of a variable between two positions as well as before and after them."""
        begin, end = (bisect_left(self._variable_uses, (position, "")) for position in (first, last))
        return any(variable in self._open_jumps[first] for _, variable in self._variable_uses[begin:end])

    def _divide(self, positions: Sequence[int]) -> Iterator[tuple[int, int]]:
        """Divide the code between the first and the last one of these positions, at which the same jumps are open."""
        start = positions[0]
        possible_ends: list[int] = []
        for previous, position in pairwise(positions):
            is_large = self._cost(previous, position) > LARGEST_PART.value
            if is_large or self._shares_variables(previous, position):
                yield from self._if_worthwhile(start, previous)
                if is_large:
                    yield from self._divide_loop_or_branch(previous, position)
                start, possible_ends = position, []
                continue
            while self._cost(start, position) > LARGEST_PART.value and self._is_worthwhile(start, previous):
                # Values that are needed later have to be handed over, so there should be only a few.
                candidates = [
                    end
                    for end in possible_ends
                    if self._cost(start, end) >= LARGEST_PART.value / 2 and self._is_worthwhile(start, end)
                ]
                end = min(candidates or [previous], key=lambda end: (self._live_values[end], -end))
                yield start, end
                start, possible_ends = end, [later for later in possible_ends if later > end]
            possible_ends.append(position)
        yield from self._if_worthwhile(start, positions[-1])

    def _if_worthwhile(self, first: int, last: int) -> Iterator[tuple[int, int]]:
        if self._is_worthwhile(first, last):
            yield first, last

    def _divide_loop_or_branch(self, first: int, last: int) -> Iterator[tuple[int, int]]:
        if self._loop_counts[last] - self._loop_counts[first] <= 1:
            yield from self._if_worthwhile(first, last)
            return
        position = first + 1
        while position < last:
            positions = self._positions.get(self._open_jumps[position], [])
            if positions and positions[0] == position:
                yield from self._divide(positions)
                position = positions[-1]
            position += 1


def _ends_of_jumps(
    lines: Sequence[str],
    targets: Mapping[int, Sequence[str]],
    label_lines: Mapping[str, int],
    variable_uses: Sequence[tuple[int, str]],
) -> dict[int, frozenset]:
    """The jumps that begin or end at each line; ``targets`` contains the labels to which lines jump.

    Instructions that return are treated like jumps to nowhere, and variables
    like jumps from their first to their last use.
    """
    ends: dict[int, frozenset] = defaultdict(frozenset)
    last_uses = {variable: number for number, variable in variable_uses}
    for variable, first_use in {variable: number for number, variable in reversed(variable_uses)}.items():
        if first_use != last_uses[variable]:
            ends[first_use] |= {variable}
            ends[last_uses[variable]] |= {variable}
    for number, labels in targets.items():
        for target in labels:
            jump = {(number, target)}
            ends[number] |= jump
            ends[label_lines[target]] |= jump
    for number, line in enumerate(lines):
        if line.startswith("  ret "):
            ends[number] |= {number}
    return ends


def _known_repetitions(
    builder: FunctionBuilder, lines: Sequence[str], targets: Mapping[int, Sequence[str]], label_lines: Mapping[str, int]
) -> list[int]:
    """How often each line is executed when the function is called, as if loops of unknown length had one iteration."""
    repetitions = [1] * len(lines)
    enclosing_loops: list[tuple[int, int]] = []  # first line of a loop, and how often the code around it is executed
    current = 1
    for number in reversed(range(len(lines))):
        first_target = min((label_lines[target] for target in targets.get(number, ())), default=len(lines))
        if first_target <= number:  # the end of a loop
            enclosing_loops.append((first_target, current))
            count = _ITERATION_COUNT.search(lines[number - 1])
            if count:
                limits = builder.range_of(int(count[1]) if count[1].isdigit() else Value("i64", count[1]))
                current *= max(1, limits[1]) if limits else 1
        repetitions[number] = current
        if enclosing_loops and enclosing_loops[-1][0] == number:
            current = enclosing_loops.pop()[1]
    return repetitions


def _count_live_values(lines: Sequence[str], names: Sequence[Sequence[str]]) -> list[int]:
    """For each position, how many values are defined before and used afterwards."""
    definitions: dict[str, int] = {}
    last_uses: dict[str, int] = {}
    for number, line in enumerate(lines):
        for name_in_line in names[number]:
            last_uses[name_in_line] = number
        if name := defined_name(line):
            definitions[name] = number
    changes = [0] * (len(lines) + 2)
    for name, number in definitions.items():
        changes[number + 1] += 1
        changes[last_uses.get(name, number) + 1] -= 1
    return list(accumulate(changes))


# -- parts of a function ---------------------------------------------------------------------


@dataclass
class _Part:
    """Code that becomes a function, which receives values as parameters and returns others."""

    name: str
    body: FunctionBody
    definitions: dict[str, str]  # name -> instruction of the original function
    captured: list[Value]
    may_fail: bool  # whether the enclosing function has to return early as well, according to the first result
    results: list[Value] = field(default_factory=list)
    # Instructions for values that the enclosing function needs, and calculates itself
    recalculated: list[str] = field(default_factory=list)

    def determine_results(self, builder: FunctionBuilder, used: Collection[str]) -> None:
        """Choose what to return, according to the names of all values that are needed afterwards."""
        needed = self.definitions.keys() & used
        for name in reversed(self.definitions):
            if name in needed and name in builder.recalculated:
                self.recalculated.insert(0, self.definitions[name])
                needed.remove(name)
                needed.update(names_in(self.definitions[name])[1:])
        self.results = [builder.value(name) for name in self.definitions if name in needed]

    @cached_property
    def return_type(self) -> str:
        types = ["i1"] * self.may_fail + [value.type for value in self.results]
        return f"{{ {', '.join(types)} }}" if types else "void"

    def define(self, builder: FunctionBuilder) -> None:
        returned = [Value("i1", "false")] * self.may_fail + self.results
        structure = "poison"
        for position, value in enumerate(returned):
            name = "%" + builder.fresh("result")
            self.body.lines.append(f"  {name} = insertvalue {self.return_type} {structure}, {value}, {position}")
            structure = name
        self.body.lines.append(f"  ret {self.return_type} {structure}" if returned else "  ret void")
        if self.may_fail:
            failure = ", ".join(["i1 true", *(f"{value.type} poison" for value in self.results)])
            self.body.lines += [f"{ABORT_LABEL}:", f"  ret {self.return_type} {{ {failure} }}"]
        builder.module.define(
            FunctionDefinition(
                self.name, builder.parameters(self.captured), self.body, "nounwind noinline", self.return_type
            )
        )

    def call(self, builder: FunctionBuilder) -> tuple[list[str], str | None]:
        """Instructions for the enclosing function, and the label of the block where they end if it is a new one."""
        call = f"call {self.return_type} @{self.name}({', '.join(map(str, self.captured))})"
        if self.return_type == "void":
            return [f"  {call}", *self.recalculated], None
        structure, new_block = "%" + builder.fresh("part"), None
        lines = [f"  {structure} = {call}"]
        if self.may_fail:
            failed, new_block = "%" + builder.fresh("failed"), builder.fresh("continue")
            lines.append(f"  {failed} = extractvalue {self.return_type} {structure}, 0")
            lines += [f"  br i1 {failed}, label %{ABORT_LABEL}, label %{new_block}", f"{new_block}:"]
        for position, value in enumerate(self.results, self.may_fail):
            lines.append(f"  {value.name} = extractvalue {self.return_type} {structure}, {position}")
            if value.name in builder.alias_scopes:
                lines.append(builder.alias_scopes[value.name].declaration)
        return lines + self.recalculated, new_block


def _divided(builder: FunctionBuilder, function: FunctionDefinition) -> FunctionDefinition:
    """Define parts of a function, and return what remains of it."""
    lines = function.body.lines
    names = list(map(names_in, lines))
    structure = _Structure(builder, lines, names)
    ranges = list(structure.ranges())
    parts = []
    for number, (first, last) in enumerate(ranges):
        # Its first block is a part of the original one.  Phi nodes refer to this by its label.
        body = FunctionBody([f"{structure.blocks[first]}:", *lines[first:last]])
        instructions = [line for line in lines[first:last] if not line.endswith(":")]
        parts.append(
            _Part(
                name=f"{function.name}_part{number}",
                definitions={value: line for line in instructions if (value := defined_name(line))},
                captured=[value for value in builder.capture(body) if value.name != f"%{ABORT_LABEL}"],
                may_fail=any(f"label %{ABORT_LABEL}" in line for line in lines[first:last]),
                body=body,
            )
        )
    remaining = list(_outside(ranges, len(lines)))
    remaining_names = {
        name for first, last in remaining for names_of_line in names[first:last] for name in names_of_line
    }
    captured_names = {value.name for part in parts for value in part.captured}
    for part in reversed(parts):
        part.determine_results(builder, remaining_names | captured_names)
        remaining_names.update(name for line in part.recalculated for name in names_in(line))
    entry_lines = _distribute_stack_memory(function.body.entry_lines, parts, remaining_names)
    for part in parts:
        part.define(builder)

    new_lines: list[str] = []
    new_blocks: dict[str, str] = {}  # label of an original block -> of the block that contains its end now
    for (first, last), part, limits in zip(remaining, parts, ranges):
        block, block_at_end = (structure.blocks[position] for position in limits)
        call, new_block = part.call(builder)
        new_blocks[block_at_end] = new_block or new_blocks.get(block, block)
        new_lines += [*lines[first:last], *call]
    new_lines += lines[remaining[-1][0] :]
    new_lines = [_with_new_origins(line, new_blocks) if " = phi " in line else line for line in new_lines]
    return replace(function, body=FunctionBody(new_lines, entry_lines))


def _outside(ranges: Sequence[tuple[int, int]], end: int) -> Iterator[tuple[int, int]]:
    """What is before, between and behind some ranges."""
    position = 0
    for first, last in ranges:
        yield position, first
        position = last
    yield position, end


def _with_new_origins(line: str, new_blocks: dict[str, str]) -> str:
    return _ORIGIN.sub(lambda origin: f"%{new_blocks.get(origin[1], origin[1])} ]", line)


def _distribute_stack_memory(
    entry_lines: Sequence[str], parts: Sequence[_Part], remaining_names: Collection[str]
) -> list[str]:
    """Let parts allocate memory that nobody else uses; returns the lines for all other allocations.

    The memory of a part does not exist any more when others use the pointers that it returns.
    """
    remaining = []
    users_of_names: dict[str, list[_Part]] = defaultdict(list)
    for part in parts:
        for value in part.captured:
            users_of_names[value.name].append(part)
    for line in entry_lines:
        name = defined_name(line)
        users = users_of_names.get(name, []) if name else []
        returns_pointers = any(value.type == "ptr" for part in users for value in part.results)
        if len(users) == 1 and name not in remaining_names and not returns_pointers:
            users[0].body.entry_lines.append(line)
            users[0].captured = [value for value in users[0].captured if value.name != name]
        else:
            remaining.append(line)
    return remaining
