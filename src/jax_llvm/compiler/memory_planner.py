"""Compile-time planning of the memory for temporaries."""

from __future__ import annotations

from ..constants import constant
from .ir_builder import Value
from .tensors import BufferTensor, Storage

LARGEST_WASTE = constant(
    "memory_planner.largest_waste",
    2.0,
    (1, 100),
    "times its size that the memory for an array may have",
    minimum=1,
    also_affects="the memory that programs need",
)


class MemoryPlanner:
    """Assigns large temporaries of a function to reusable blocks.

    Every block becomes a separate ``noalias`` parameter, which gives LLVM
    precise aliasing information; the caller backs all of them with one arena.
    """

    def __init__(self, prefix: str = "%block"):
        self.block_sizes: list[int] = []
        self.blocks_in_outputs: dict[int, int] = {}  # block -> number of the output whose memory it uses
        self._prefix = prefix
        self._free_blocks: list[int] = []
        self._is_suspended = False
        self._freed_while_suspended: list[int] = []

    @property
    def names(self) -> list[str]:
        return [f"{self._prefix}{block}" for block in range(len(self.block_sizes))]

    def allocate(self, byte_size: int, is_new: bool = False) -> Storage:
        """``is_new`` requests memory that no other tensor has used before."""
        candidates = [
            block
            for block in self._free_blocks
            if byte_size <= self.block_sizes[block] <= LARGEST_WASTE.value * byte_size
        ]
        candidates = [] if is_new else candidates
        if candidates:
            block = min(candidates, key=self.block_sizes.__getitem__)
            self._free_blocks.remove(block)
        else:
            block = len(self.block_sizes)
            self.block_sizes.append(byte_size)
        return Storage(Value("ptr", f"{self._prefix}{block}"), byte_size, on_free=lambda _: self._free(block))

    def _free(self, block: int) -> None:
        assert block not in self._free_blocks and block not in self._freed_while_suspended
        (self._freed_while_suspended if self._is_suspended else self._free_blocks).append(block)

    def become_output(self, result: BufferTensor, output: Storage, number: int) -> bool:
        """Let the block with a result of the function use the memory of the output, so that no copy is necessary.

        This is only possible if nothing else has been stored in the memory of the output.
        """
        name = result.storage.pointer.name
        block = self.names.index(name) if name in self.names else None
        if (
            block is None
            or block in self.blocks_in_outputs
            or output.was_used
            or not result.covers_storage()
            or self.block_sizes[block] != output.byte_size
        ):
            return False
        self.blocks_in_outputs[block] = number
        return True

    def suspend_reuse(self) -> None:
        """Blocks released from now on stay reserved: other threads may still use them."""
        self._is_suspended = True

    def resume_reuse(self) -> None:
        self._is_suspended = False
        self._free_blocks += self._freed_while_suspended
        self._freed_while_suspended = []

    def arena_offsets(self) -> tuple[list[int], int]:
        """Positions of the blocks in the arena, and its size; those that use the memory of outputs take up no space."""
        offsets, total = [], 0
        for block, size in enumerate(self.block_sizes):
            offsets.append(total)
            if block not in self.blocks_in_outputs:
                total += (size + 63) // 64 * 64
        return offsets, total
