"""Continuous-batching scheduler (iteration-level scheduling).

Naive HF `generate()` keeps a batch fixed until *every* sequence finishes, so
short requests wait for long ones and freed memory sits idle. Here, the batch
is rebuilt on every model step:

  1. Decode: every RUNNING sequence gets 1 token of work, provided it has a KV
     slot for it. If the cache is full, the most recently admitted sequence is
     *preempted* (blocks freed, sent back to the front of the queue, recomputed
     later). Oldest requests therefore always make progress.
  2. Prefill: WAITING sequences are admitted FCFS while there is KV space,
     room in the batch (max_num_seqs) and token budget (max_num_batched_tokens).

KV-slot convention: a step over a sequence with `num_tokens` tokens writes KV
for positions [0, num_tokens) (prefill) or position num_tokens-1 (decode), so
both need capacity `num_tokens`. After the step, the sampled token is appended.
"""
from __future__ import annotations

import enum
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from engine.block_allocator import BlockAllocator, BlockTable


class SequenceStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"   # hit EOS or max_new_tokens
    ABORTED = "aborted"     # can never fit (too long for cache / token budget)


_seq_counter = itertools.count()


@dataclass
class Sequence:
    prompt_token_ids: List[int]
    max_new_tokens: int
    eos_token_id: Optional[int] = None
    seq_id: int = field(default_factory=lambda: next(_seq_counter))
    output_token_ids: List[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    num_preemptions: int = 0
    block_table: Optional[BlockTable] = None

    def __post_init__(self) -> None:
        if not self.prompt_token_ids:
            raise ValueError("prompt must contain at least one token")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be > 0")

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def all_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids

    @property
    def is_finished(self) -> bool:
        return self.status in (SequenceStatus.FINISHED, SequenceStatus.ABORTED)


@dataclass
class SchedulerOutput:
    prefill_seqs: List[Sequence] = field(default_factory=list)
    decode_seqs: List[Sequence] = field(default_factory=list)
    preempted_seqs: List[Sequence] = field(default_factory=list)
    aborted_seqs: List[Sequence] = field(default_factory=list)

    @property
    def num_batched_tokens(self) -> int:
        return sum(s.num_tokens for s in self.prefill_seqs) + len(self.decode_seqs)

    @property
    def is_empty(self) -> bool:
        return not self.prefill_seqs and not self.decode_seqs


class Scheduler:
    def __init__(
        self,
        allocator: BlockAllocator,
        max_num_seqs: int = 32,
        max_num_batched_tokens: int = 2048,
    ) -> None:
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError("max_num_seqs and max_num_batched_tokens must be > 0")
        self.allocator = allocator
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: Deque[Sequence] = deque()
        self.running: List[Sequence] = []  # ordered by admission time (oldest first)

    # ----------------------------------------------------------------- public
    def add_request(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        budget = self.max_num_batched_tokens

        # 1) Decode for running sequences, oldest first; preempt youngest on OOM.
        i = 0
        while i < len(self.running):
            if budget < 1:
                break  # token budget exhausted; remaining seqs skip this step
            seq = self.running[i]
            if self._try_reserve(seq, seq.num_tokens):
                out.decode_seqs.append(seq)
                budget -= 1
                i += 1
                continue
            # Out of blocks: free the youngest running sequence (may be `seq` itself,
            # in which case i == len(self.running) afterwards and the loop ends).
            # Victims are always at index >= i, so they were never scheduled this step.
            victim = self.running[-1]
            self._preempt(victim)
            out.preempted_seqs.append(victim)

        # 2) Prefill new / preempted sequences. Skip admission if anything was
        #    preempted this step: memory is tight, admitting would thrash.
        if not out.preempted_seqs:
            while self.waiting and len(self.running) < self.max_num_seqs:
                seq = self.waiting[0]
                n = seq.num_tokens
                if (
                    n > self.max_num_batched_tokens
                    or self.allocator.blocks_needed(n) > self.allocator.num_blocks
                ):
                    self.waiting.popleft()
                    seq.status = SequenceStatus.ABORTED
                    out.aborted_seqs.append(seq)
                    continue
                if n > budget:
                    break
                if not self._try_reserve(seq, n):
                    break  # FCFS: do not let a smaller request jump the queue
                self.waiting.popleft()
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)
                out.prefill_seqs.append(seq)
                budget -= n

        return out

    def append_token(self, seq: Sequence, token_id: int) -> None:
        """Record the token sampled for `seq` this step; finish it if done."""
        if seq.status is not SequenceStatus.RUNNING:
            raise ValueError(f"sequence {seq.seq_id} is not running ({seq.status})")
        seq.output_token_ids.append(token_id)
        if (
            (seq.eos_token_id is not None and token_id == seq.eos_token_id)
            or len(seq.output_token_ids) >= seq.max_new_tokens
        ):
            self._finish(seq)

    def abort(self, seq: Sequence) -> None:
        """Cancel a request (e.g. client disconnected from the stream).

        A request that already finished or was already aborted is left as it is:
        a client may disconnect just after its last token arrived.
        """
        if seq.is_finished:
            return
        if seq in self.running:
            self.running.remove(seq)
            self._release(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        seq.status = SequenceStatus.ABORTED

    # ---------------------------------------------------------------- helpers
    def _try_reserve(self, seq: Sequence, num_tokens: int) -> bool:
        if seq.block_table is None:
            seq.block_table = BlockTable(self.allocator)
        extra = seq.block_table.blocks_to_reach(num_tokens)
        if not self.allocator.can_allocate(extra):
            return False
        seq.block_table.ensure_capacity(num_tokens)
        return True

    def _preempt(self, seq: Sequence) -> None:
        """Recompute-style preemption: drop KV, requeue at the front."""
        self.running.remove(seq)
        self._release(seq)
        seq.status = SequenceStatus.WAITING
        seq.num_preemptions += 1
        self.waiting.appendleft(seq)

    def _finish(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self._release(seq)
        seq.status = SequenceStatus.FINISHED

    def _release(self, seq: Sequence) -> None:
        if seq.block_table is not None:
            seq.block_table.release()
            seq.block_table = None
