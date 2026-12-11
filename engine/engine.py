"""The engine loop: scheduler + paged model = continuous batching (week 5).

Every call to step() is ONE forward pass of the model:
  1. the scheduler picks this step's work: a decode token for every running
     sequence, plus new prompts if KV blocks and token budget allow
     (preempting the youngest sequence if the KV pool is full);
  2. that work is packed into one ragged batch, no padding;
  3. the model runs once; each sequence gets its next token (greedy argmax);
  4. finished sequences hand their blocks back immediately, so a waiting
     request can start on the very next step.

Compare HF static batching, where a batch of 8 holds the GPU until its
longest request ends (that was 42% wasted compute in the week-2 baseline).
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence as Seq, Union

import torch

from engine.model import Transformer
from engine.paged import build_batch
from engine.scheduler import Scheduler, Sequence, SequenceStatus


class LLMEngine:
    def __init__(self, model: Transformer, num_blocks: int, block_size: int = 16,
                 max_num_seqs: int = 32, max_num_batched_tokens: int = 2048) -> None:
        self.model = model
        self.pool = model.new_paged_pool(num_blocks, block_size)
        self.scheduler = Scheduler(self.pool.allocator, max_num_seqs, max_num_batched_tokens)
        self.device = model.embed_tokens.weight.device
        # counters for benchmarks
        self.num_steps = 0
        self.num_preemptions = 0
        self.recomputed_tokens = 0   # tokens re-prefilled because of preemption
        self.max_running = 0

    # ------------------------------------------------------------------ requests
    def add_request(self, prompt_ids: List[int], max_new_tokens: int,
                    eos_token_id: Optional[int] = None) -> Sequence:
        seq = Sequence(prompt_token_ids=list(prompt_ids), max_new_tokens=max_new_tokens,
                       eos_token_id=eos_token_id)
        self.scheduler.add_request(seq)
        return seq

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    def abort(self, seq: Sequence) -> None:
        """Cancel a waiting or running request and free its KV blocks at once.

        No effect on a request that has already finished. Used by the server when a
        client disconnects (week 7).
        """
        self.scheduler.abort(seq)

    # ---------------------------------------------------------------------- step
    def step(self) -> List[Sequence]:
        """Run one model step. Returns sequences that finished (or were aborted) in it."""
        out = self.scheduler.schedule()
        self.num_preemptions += len(out.preempted_seqs)
        self.recomputed_tokens += sum(s.num_tokens for s in out.preempted_seqs)
        done: List[Sequence] = list(out.aborted_seqs)
        if out.is_empty:
            return done

        work = out.prefill_seqs + out.decode_seqs
        items = [(s.all_token_ids, 0, s.block_table) for s in out.prefill_seqs]
        items += [([s.all_token_ids[-1]], s.num_tokens - 1, s.block_table) for s in out.decode_seqs]
        batch = build_batch(items, self.device)
        next_tokens = self.model.forward_paged(batch, self.pool, last_only=True).argmax(-1).tolist()

        self.num_steps += 1
        self.max_running = max(self.max_running, len(self.scheduler.running))
        for seq, tok in zip(work, next_tokens):
            self.scheduler.append_token(seq, tok)
            if seq.status is SequenceStatus.FINISHED:
                done.append(seq)
        return done

    def run(self, on_finish: Optional[Callable[[Sequence], None]] = None) -> None:
        while self.has_unfinished():
            for seq in self.step():
                if on_finish is not None:
                    on_finish(seq)

    # ------------------------------------------------------------- convenience
    def generate(self, prompts: Seq[List[int]], max_new_tokens: Union[int, Seq[int]],
                 eos_token_id: Optional[int] = None) -> List[List[int]]:
        """Offline: submit all prompts at once, run to completion, return outputs in order."""
        if isinstance(max_new_tokens, int):
            max_new_tokens = [max_new_tokens] * len(prompts)
        seqs = [self.add_request(p, n, eos_token_id) for p, n in zip(prompts, max_new_tokens)]
        self.run()
        aborted = [s.seq_id for s in seqs if s.status is SequenceStatus.ABORTED]
        if aborted:
            raise RuntimeError(f"{len(aborted)} request(s) could never fit in the KV pool "
                               f"or token budget and were aborted: {aborted}")
        return [s.output_token_ids for s in seqs]
