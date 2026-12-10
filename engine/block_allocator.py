"""Physical block allocator for a paged KV cache.

The KV cache is split into fixed-size *blocks* (e.g. 16 token slots each).
A sequence does not own one big contiguous buffer; it owns a *block table*:
a list of physical block ids, in logical order. This removes fragmentation:
a sequence only ever wastes at most (block_size - 1) slots, in its last block.

Reference counts are kept so that blocks can later be shared (prefix caching,
parallel sampling) without changing this API.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List


class OutOfBlocksError(RuntimeError):
    """Raised when an allocation is requested but no free block exists."""


class BlockAllocator:
    """Hands out physical block ids in [0, num_blocks)."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be > 0, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: Deque[int] = deque(range(num_blocks))
        self._ref_counts: List[int] = [0] * num_blocks

    # ------------------------------------------------------------------ queries
    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    def blocks_needed(self, num_tokens: int) -> int:
        """Number of blocks required to hold `num_tokens` KV entries."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
        return -(-num_tokens // self.block_size)  # ceil division

    def can_allocate(self, n: int) -> bool:
        return n <= len(self._free)

    def ref_count(self, block_id: int) -> int:
        self._check_id(block_id)
        return self._ref_counts[block_id]

    # ---------------------------------------------------------------- mutation
    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocksError("no free KV-cache blocks")
        block_id = self._free.popleft()
        self._ref_counts[block_id] = 1
        return block_id

    def fork(self, block_id: int) -> int:
        """Share an allocated block with another owner (ref count + 1)."""
        self._check_id(block_id)
        if self._ref_counts[block_id] == 0:
            raise ValueError(f"cannot fork free block {block_id}")
        self._ref_counts[block_id] += 1
        return block_id

    def free(self, block_id: int) -> None:
        self._check_id(block_id)
        if self._ref_counts[block_id] == 0:
            raise ValueError(f"double free of block {block_id}")
        self._ref_counts[block_id] -= 1
        if self._ref_counts[block_id] == 0:
            self._free.append(block_id)

    def _check_id(self, block_id: int) -> None:
        if not 0 <= block_id < self.num_blocks:
            raise IndexError(f"block id {block_id} out of range [0, {self.num_blocks})")


class BlockTable:
    """Logical -> physical block mapping for one sequence."""

    def __init__(self, allocator: BlockAllocator) -> None:
        self.allocator = allocator
        self.blocks: List[int] = []

    @property
    def capacity(self) -> int:
        """Number of token slots currently reserved."""
        return len(self.blocks) * self.allocator.block_size

    def blocks_to_reach(self, num_tokens: int) -> int:
        """Extra blocks needed so that capacity >= num_tokens."""
        return max(0, self.allocator.blocks_needed(num_tokens) - len(self.blocks))

    def ensure_capacity(self, num_tokens: int) -> None:
        """Grow the table so `num_tokens` fit. All-or-nothing: on failure no block leaks."""
        extra = self.blocks_to_reach(num_tokens)
        if not self.allocator.can_allocate(extra):
            raise OutOfBlocksError(
                f"need {extra} blocks, only {self.allocator.num_free_blocks} free"
            )
        for _ in range(extra):
            self.blocks.append(self.allocator.allocate())

    def slot(self, position: int) -> int:
        """Flat physical slot index for token `position` (used by the attention kernel)."""
        if not 0 <= position < self.capacity:
            raise IndexError(f"position {position} outside capacity {self.capacity}")
        bs = self.allocator.block_size
        return self.blocks[position // bs] * bs + position % bs

    def release(self) -> None:
        for b in self.blocks:
            self.allocator.free(b)
        self.blocks = []
