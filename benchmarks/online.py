"""Requests arriving over time ("online" serving) - the loops and metrics.

The offline benchmarks submit all requests at t = 0. Real servers receive them
one by one, and that is where continuous batching matters most: a new request can
join the running batch on the next step instead of waiting for a batch to end.

This module has no torch / transformers dependency, so its logic is unit-tested
with a fake clock (tests/test_online.py). benchmarks/online_bench.py runs it on
the GPU.

Two serving policies, both with the same maximum concurrency N:
  * engine  - continuous batching: each arrived request is added to the engine and
              admitted on the next step it fits.
  * static  - a naive server around HF generate(): whenever the GPU is free, take up
              to N waiting requests (first come, first served), generate until the
              longest of them is done, and only then return all their results.
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence


# --------------------------------------------------------------------- clock
class RealClock:
    def now(self) -> float:
        return time.perf_counter()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


# ------------------------------------------------------------------ arrivals
def make_arrivals(n: int, rate: float, seed: int) -> List[float]:
    """Arrival times (seconds) of a Poisson process with `rate` requests/second.

    Gaps are exponential with mean 1/rate. The first request arrives at 0 so every
    run starts immediately. Seeded: same (n, rate, seed) -> same arrivals.
    """
    if n <= 0:
        return []
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate}")
    rng = random.Random(seed + 2)  # +2: independent of the prompt / length streams
    times = [0.0]
    for _ in range(n - 1):
        times.append(times[-1] + rng.expovariate(rate))
    return times


# ------------------------------------------------------------------- records
@dataclass
class RequestRecord:
    index: int
    arrival: float               # seconds since run start
    output_tokens: int
    first_token: Optional[float] = None  # when its first output token existed
    finish: Optional[float] = None       # when its full output was available
    output_token_ids: Optional[List[int]] = None  # engine runs only, for correctness checks

    @property
    def ttft(self) -> float:
        return self.first_token - self.arrival

    @property
    def e2e(self) -> float:
        return self.finish - self.arrival

    @property
    def tpot(self) -> Optional[float]:
        """Mean time per output token after the first (None for 1-token outputs)."""
        if self.output_tokens < 2:
            return None
        return (self.finish - self.first_token) / (self.output_tokens - 1)


# --------------------------------------------------------- engine (continuous)
def run_engine_online(engine, prompts: Sequence[List[int]], out_lens: Sequence[int],
                      arrivals: Sequence[float], clock=None) -> List[RequestRecord]:
    """Feed requests to an LLMEngine as they arrive; step it until all are done."""
    clock = clock or RealClock()
    n = len(prompts)
    records = [RequestRecord(i, arrivals[i], out_lens[i]) for i in range(n)]
    index_of: Dict[int, int] = {}           # seq_id -> request index
    awaiting_first: Dict[int, object] = {}  # seq_id -> Sequence, until its first token
    nxt = 0
    t0 = clock.now()
    while nxt < n or engine.has_unfinished():
        t = clock.now() - t0
        while nxt < n and arrivals[nxt] <= t:
            seq = engine.add_request(prompts[nxt], out_lens[nxt])
            index_of[seq.seq_id] = nxt
            awaiting_first[seq.seq_id] = seq
            nxt += 1
        if not engine.has_unfinished():
            clock.sleep(arrivals[nxt] - t)   # idle until the next arrival
            continue
        done = engine.step()
        t = clock.now() - t0
        for sid, seq in list(awaiting_first.items()):
            if seq.output_token_ids:
                records[index_of[sid]].first_token = t
                del awaiting_first[sid]
        for seq in done:
            if len(seq.output_token_ids) != seq.max_new_tokens:
                raise RuntimeError(f"request {index_of[seq.seq_id]} ended early "
                                   f"({seq.status.value}); no result recorded")
            rec = records[index_of[seq.seq_id]]
            rec.finish = t
            rec.output_token_ids = list(seq.output_token_ids)
    return records


# ------------------------------------------------------------ static (naive HF)
def run_static_online(run_batch: Callable[[List[int]], float], arrivals: Sequence[float],
                      out_lens: Sequence[int], batch_size: int, clock=None) -> List[RequestRecord]:
    """Naive server: when idle, take up to `batch_size` waiting requests and run them to completion.

    run_batch(indices) must run generation for those requests (to the longest one's
    length) and return the clock time at which the batch's FIRST token existed.
    All requests in a batch get their results when the whole batch returns.
    """
    clock = clock or RealClock()
    n = len(arrivals)
    records = [RequestRecord(i, arrivals[i], out_lens[i]) for i in range(n)]
    queue: deque = deque()
    nxt = 0
    t0 = clock.now()
    while nxt < n or queue:
        t = clock.now() - t0
        while nxt < n and arrivals[nxt] <= t:
            queue.append(nxt)
            nxt += 1
        if not queue:
            clock.sleep(arrivals[nxt] - t)
            continue
        batch = [queue.popleft() for _ in range(min(batch_size, len(queue)))]
        first_abs = run_batch(batch)
        t_end = clock.now() - t0
        for i in batch:
            records[i].first_token = first_abs - t0
            records[i].finish = t_end
    return records


# ------------------------------------------------------------------- metrics
def _pct(xs: List[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q / 100
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def summarize(records: Sequence[RequestRecord]) -> Dict[str, float]:
    missing = [r.index for r in records if r.first_token is None or r.finish is None]
    if missing:
        raise ValueError(f"requests without timings: {missing[:10]}")
    ttft = [r.ttft for r in records]
    e2e = [r.e2e for r in records]
    tpot = [r.tpot for r in records if r.tpot is not None]
    span = max(r.finish for r in records) - min(r.arrival for r in records)
    tokens = sum(r.output_tokens for r in records)
    last_arrival = max(r.arrival for r in records)
    return {
        "requests": len(records),
        "useful_output_tokens": tokens,
        "makespan_s": round(span, 3),
        "output_throughput_tok_s": round(tokens / span, 2) if span > 0 else math.nan,
        "offered_rate_req_s": round((len(records) - 1) / last_arrival, 3) if last_arrival > 0 else math.nan,
        "ttft_p50_s": round(_pct(ttft, 50), 3),
        "ttft_p95_s": round(_pct(ttft, 95), 3),
        "ttft_max_s": round(max(ttft), 3),
        "tpot_p50_ms": round(_pct(tpot, 50) * 1000, 2),
        "tpot_p95_ms": round(_pct(tpot, 95) * 1000, 2),
        "e2e_p50_s": round(_pct(e2e, 50), 3),
        "e2e_p95_s": round(_pct(e2e, 95), 3),
    }
