"""Load-test the HTTP server: requests arrive over time and stream their tokens.

Start the server first, in another terminal:
    python -m server --dtype float32
Then:
    python -m benchmarks.server_load --rates 1,2,3,4
    python -m benchmarks.server_load --rates 2 --cancel-fraction 0.25   # some clients hang up early

Same seeded prompts, output lengths and arrival times as benchmarks/online_bench.py,
so the difference between the two results is the cost of the HTTP/streaming layer.
Prompts are sent as token ids with ignore_eos, so every request produces exactly its
chosen number of tokens. Times are measured by this client, from each request's
scheduled arrival:
  TTFT        until the first streamed token arrives
  TPOT        (finish - first token) / (tokens - 1)
  end-to-end  until the final "done" event
Cancelled requests (if any) are excluded from these metrics. After each rate the
client waits for the server to go idle and checks that every KV block was returned.
Writes results/server_load_r<rate>_<timestamp>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from typing import Dict, List, Optional

import httpx

from benchmarks.online import RequestRecord, make_arrivals, summarize


async def wait_until(target: float, sleep=asyncio.sleep) -> None:
    """Sleep until time.perf_counter() >= target.

    asyncio's timer follows the event loop's clock, which on Windows ticks only
    every ~15 ms, so one asyncio.sleep() can wake a few ms EARLY by perf_counter.
    A request sent early would make its measured latency look better than it is,
    so keep sleeping the remainder until the precise clock really reaches target.
    """
    while (remaining := target - time.perf_counter()) > 0:
        await sleep(remaining)


async def one_request(client: httpx.AsyncClient, url: str, prompt: List[int], max_tokens: int,
                      rec: RequestRecord, t0: float, cancel_after: Optional[int]) -> str:
    """Send one streaming request at its arrival time; fill in rec. Returns its outcome."""
    await wait_until(t0 + rec.arrival)
    tokens = 0
    payload = {"prompt_token_ids": prompt, "max_tokens": max_tokens, "stream": True, "ignore_eos": True}
    async with client.stream("POST", f"{url}/generate", json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            now = time.perf_counter() - t0
            if "token_id" in event:
                tokens += 1
                if rec.first_token is None:
                    rec.first_token = now
                if cancel_after is not None and tokens >= cancel_after:
                    return "cancelled"            # leaving the block closes the connection
            elif event.get("done"):
                if tokens != max_tokens:
                    raise RuntimeError(f"request {rec.index}: got {tokens} tokens, expected {max_tokens}")
                rec.finish = now
                return "completed"
            else:
                raise RuntimeError(f"request {rec.index}: server error {event.get('error')!r}")
    raise RuntimeError(f"request {rec.index}: stream ended without a done event")


async def run_rate(url: str, prompts, out_lens, rate: float, seed: int,
                   cancel_fraction: float, cancel_after: int, transport=None) -> dict:
    """transport: optional httpx transport (tests pass httpx.ASGITransport(app))."""
    arrivals = make_arrivals(len(prompts), rate, seed)
    rng = random.Random(seed + 3)
    cancel = [rng.random() < cancel_fraction for _ in prompts]
    records = [RequestRecord(i, arrivals[i], out_lens[i]) for i in range(len(prompts))]
    limits = httpx.Limits(max_connections=len(prompts) + 4, max_keepalive_connections=len(prompts) + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(None), limits=limits, transport=transport) as client:
        t0 = time.perf_counter() + 0.5            # small lead so the first request is not late
        outcomes = await asyncio.gather(*(
            one_request(client, url, prompts[i], out_lens[i], records[i], t0,
                        min(cancel_after, out_lens[i] - 1) if cancel[i] and out_lens[i] > 1 else None)
            for i in range(len(prompts))))
        stats = None
        for _ in range(200):                      # wait for cancelled requests to be cleaned up
            stats = (await client.get(f"{url}/stats")).json()
            if stats["active_requests"] == 0 and stats["running"] == 0 and stats["waiting"] == 0:
                break
            await asyncio.sleep(0.05)
    done = [r for r, o in zip(records, outcomes) if o == "completed"]
    return {
        "metrics": summarize(done),
        "completed": len(done),
        "cancelled": outcomes.count("cancelled"),
        "memory_returned": stats["free_blocks"] == stats["total_blocks"],
        "server_stats_after": stats,
        "requests": [{"arrival": round(r.arrival, 4), "first_token": None if r.first_token is None else round(r.first_token, 4),
                      "finish": None if r.finish is None else round(r.finish, 4), "output_tokens": r.output_tokens,
                      "outcome": o} for r, o in zip(records, outcomes)],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--rates", default="1,2,3,4")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--min-new", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cancel-fraction", type=float, default=0.0, help="share of clients that hang up early")
    ap.add_argument("--cancel-after-tokens", type=int, default=5)
    args = ap.parse_args()
    # imported here (they need torch) so the module itself stays importable without it
    from benchmarks.common import git_commit, make_output_lens, make_prompts, write_result

    server = httpx.get(f"{args.url}/stats", timeout=10).json()
    prompts = make_prompts(server["vocab_size"], args.num_requests, args.prompt_len, args.seed)
    out_lens = make_output_lens(args.num_requests, args.min_new, args.max_new, args.seed)
    device = server.get("env", {}).get("device", "unknown")
    print(f"server: {server.get('model')} dtype={server.get('dtype')} device={device} "
          f"max_num_seqs={server.get('max_num_seqs')}")
    for rate in [float(r) for r in args.rates.split(",")]:
        res = asyncio.run(run_rate(args.url, prompts, out_lens, rate, args.seed,
                                   args.cancel_fraction, args.cancel_after_tokens))
        payload = {
            "benchmark": "server_load",
            "dev_only": device != "cuda",
            "git_commit": git_commit(),
            "env": server.get("env", {}),
            "config": {**vars(args), "rate": rate, "dtype": server.get("dtype"), "model": server.get("model"),
                       "quant": server.get("quant", "none"),
                       "max_concurrency": server.get("max_num_seqs"), "server_git_commit": server.get("git_commit")},
            **res,
        }
        path = write_result(f"server_load_r{rate:g}", payload, dev_only=payload["dev_only"])
        print(f"rate={rate:g}/s completed={res['completed']} cancelled={res['cancelled']} "
              f"memory_returned={res['memory_returned']}\n  {res['metrics']}\n  wrote {path}")
        if not res["memory_returned"]:
            print("  WARNING: KV blocks were not all returned after the run - investigate before trusting results")


if __name__ == "__main__":
    main()
