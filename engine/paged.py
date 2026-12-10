"""Paged KV cache (week 4).

Instead of one [max_len] buffer per sequence, every layer owns ONE big pool of
token slots, cut into fixed-size blocks:

    pool.k[layer] : [num_blocks * block_size, kv_heads, head_dim]

A sequence only owns a BlockTable: the list of block ids it uses, in order.
Token at position p of a sequence lives in flat slot
    table.blocks[p // block_size] * block_size + p % block_size
so a sequence's KV can be scattered anywhere in the pool. Memory is reserved
block by block as the sequence grows, and returned the moment it finishes.

The model runs on a *packed* batch: the new tokens of all sequences are
concatenated into one stream of N tokens (no padding). Each sequence may bring a
whole prompt (prefill) or one token (decode) - both kinds can share one step,
which is what continuous batching needs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from engine.block_allocator import BlockAllocator, BlockTable


class PagedKVPool:
    """K/V storage for all sequences, shared through a BlockAllocator."""

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int,
                 num_blocks: int, block_size: int, dtype: torch.dtype, device) -> None:
        self.allocator = BlockAllocator(num_blocks, block_size)
        self.block_size = block_size
        shape = (num_layers, num_blocks * block_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)

    def new_table(self) -> BlockTable:
        return BlockTable(self.allocator)

    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()

    @staticmethod
    def bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int, dtype: torch.dtype) -> int:
        return 2 * num_layers * num_kv_heads * head_dim * torch.finfo(dtype).bits // 8


@dataclass
class SeqSlice:
    """Where one sequence's tokens sit inside a packed batch."""
    query_start: int            # first row of this sequence in the packed stream
    query_len: int              # new tokens this step (prompt length or 1)
    context_len: int            # cached tokens + new tokens = keys to attend over
    context_slots: torch.Tensor  # [context_len] flat pool slots of positions 0..context_len-1
    attn_mask: Optional[torch.Tensor]  # [query_len, context_len] bool, None when query_len == 1


@dataclass
class PagedBatch:
    input_ids: torch.Tensor     # [N]
    positions: torch.Tensor     # [N]
    slot_mapping: torch.Tensor  # [N] where each new token's K/V is written
    seqs: List[SeqSlice]

    @property
    def last_token_rows(self) -> torch.Tensor:
        """Row of each sequence's last new token (the one whose logits we sample from)."""
        rows = [s.query_start + s.query_len - 1 for s in self.seqs]
        return torch.tensor(rows, dtype=torch.long, device=self.input_ids.device)


def context_slots(table: BlockTable, n: int) -> torch.Tensor:
    """Flat pool slots for positions 0..n-1 of a sequence (CPU tensor)."""
    bs = table.allocator.block_size
    if n > table.capacity:
        raise ValueError(f"context {n} exceeds reserved capacity {table.capacity}")
    blocks = torch.tensor(table.blocks, dtype=torch.long)
    return (blocks[:, None] * bs + torch.arange(bs)[None, :]).reshape(-1)[:n]


def build_batch(items: Sequence[Tuple[List[int], int, BlockTable]], device) -> PagedBatch:
    """Pack one model step.

    items: (new_token_ids, num_cached_tokens, block_table) per sequence. The
    table must already have capacity for num_cached_tokens + len(new_token_ids).
    """
    ids: List[int] = []
    pos: List[int] = []
    slots: List[int] = []
    seqs: List[SeqSlice] = []
    for new_ids, start, table in items:
        if not new_ids:
            raise ValueError("each sequence must bring at least one new token")
        end = start + len(new_ids)
        if table.capacity < end:
            raise ValueError(f"block table holds {table.capacity} slots, need {end}")
        q0 = len(ids)
        ids.extend(new_ids)
        pos.extend(range(start, end))
        slots.extend(table.slot(p) for p in range(start, end))
        mask = None
        if len(new_ids) > 1:  # causal: query at position p sees keys 0..p
            q_pos = torch.arange(start, end).view(-1, 1)
            k_pos = torch.arange(end).view(1, -1)
            mask = (k_pos <= q_pos).to(device)
        seqs.append(SeqSlice(q0, len(new_ids), end, context_slots(table, end).to(device), mask))

    def t(x: List[int]) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.long, device=device)

    return PagedBatch(t(ids), t(pos), t(slots), seqs)
