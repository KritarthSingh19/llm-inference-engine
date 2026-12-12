"""Our engine (paged KV + continuous batching) on the SAME workload as baseline_hf.py.

Same prompts, same per-request output lengths (seeded), same metrics, same
JSON layout, so results/engine_*.json compares directly with
results/baseline_hf_*.json. All requests arrive at t=0 (offline throughput),
EOS ignored, plain greedy.

    python -m benchmarks.engine_bench                         # defaults: 64 req, max 32 running
    python -m benchmarks.engine_bench --max-num-seqs 64
    python -m benchmarks.engine_bench --kv-gib 0.5 --block-size 16
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, List

import torch
from transformers import AutoConfig

from benchmarks.gpu_monitor import GpuMonitor
from benchmarks.common import (environment, git_commit, make_output_lens, make_prompts,
                               percentile, pick_device, pick_dtype, sync, write_result)
from engine.engine import LLMEngine
from engine.model import load_pretrained
from engine.paged import PagedKVPool
from engine.quant import weight_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--min-new", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-gib", type=float, default=0.5, help="size of the paged KV pool")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"])
    ap.add_argument("--quant", default="none", choices=["none", "int8"],
                    help="int8: int8 weights, compute in --dtype (engine/quant.py)")
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    cfg = AutoConfig.from_pretrained(args.model)
    model = load_pretrained(args.model, dtype, device, quant=None if args.quant == "none" else args.quant)
    c = model.cfg
    per_token = PagedKVPool.bytes_per_token(c.num_layers, c.num_kv_heads, c.head_dim, dtype)
    num_blocks = int(args.kv_gib * 2**30) // (per_token * args.block_size)
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if num_blocks * args.block_size * per_token > 0.8 * free:
            raise SystemExit(f"--kv-gib {args.kv_gib} does not fit: only {free / 2**30:.2f} GiB free "
                             f"after loading weights. Lower --kv-gib.")
    print(f"device={device} dtype={dtype} kv_pool={num_blocks} blocks x {args.block_size} "
          f"= {num_blocks * args.block_size} tokens ({args.kv_gib} GiB), max_num_seqs={args.max_num_seqs}")

    prompts = make_prompts(cfg.vocab_size, args.num_requests, args.prompt_len, args.seed)
    out_lens = make_output_lens(args.num_requests, args.min_new, args.max_new, args.seed)

    monitor = GpuMonitor().__enter__()   # started before the warm-up: its start-up is not timed
    # Warm-up on a throwaway engine (CUDA context, kernels) - not timed.
    LLMEngine(model, num_blocks=64, block_size=args.block_size).generate(prompts[:4], 8)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    engine = LLMEngine(model, num_blocks=num_blocks, block_size=args.block_size,
                       max_num_seqs=args.max_num_seqs,
                       max_num_batched_tokens=args.max_num_batched_tokens)
    seqs = [engine.add_request(p, n) for p, n in zip(prompts, out_lens)]
    finish: Dict[int, float] = {}
    win_start = monitor.now()
    t_start = time.perf_counter()
    while engine.has_unfinished():
        for s in engine.step():
            finish[s.seq_id] = time.perf_counter() - t_start
    sync(device)
    wall = time.perf_counter() - t_start
    win_end = monitor.now()
    monitor.__exit__(None, None, None)

    aborted = [s.seq_id for s in seqs if len(s.output_token_ids) != s.max_new_tokens]
    if aborted:
        raise SystemExit(f"{len(aborted)} requests did not complete (pool too small?) - no result written")
    latencies: List[float] = [finish[s.seq_id] for s in seqs]
    useful = sum(len(s.output_token_ids) for s in seqs)
    assert useful == sum(out_lens)

    result = {
        "benchmark": "engine",
        "dev_only": device.type != "cuda",
        "git_commit": git_commit(),
        "env": environment(device),
        "config": {**vars(args), "dtype": str(dtype), "num_blocks": num_blocks,
                   "generation": {"do_sample": False, "repetition_penalty": 1.0, "eos": "ignored"}},
        "memory": {
            "weights_gib": round(weight_bytes(model)["total"] / 2**30, 3),
            "kv_pool_gib": round(engine.pool.nbytes() / 2**30, 3),
            **({"peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3)}
               if device.type == "cuda" else {}),
        },
        "engine_stats": {
            "steps": engine.num_steps,
            "max_running": engine.max_running,
            "preemptions": engine.num_preemptions,
            "recomputed_tokens": engine.recomputed_tokens,
        },
        "gpu_monitor": monitor.summary(window=(win_start, win_end)),
        "metrics": {
            "wall_time_s": round(wall, 3),
            "useful_output_tokens": useful,
            # no padding: every output token computed is one a request asked for
            "computed_output_tokens": useful,
            "wasted_fraction": 0.0,
            "output_throughput_tok_s": round(useful / wall, 2),
            "request_throughput_req_s": round(args.num_requests / wall, 3),
            "latency_p50_s": round(percentile(latencies, 50), 3),
            "latency_p95_s": round(percentile(latencies, 95), 3),
        },
    }
    path = write_result("engine", result, dev_only=result["dev_only"])
    print(f"{result['metrics']}\n{result['engine_stats']}\nwrote {path}")
    if result["dev_only"]:
        print("NOTE: not a CUDA run -> dev_only=true, do not report these numbers.")


if __name__ == "__main__":
    main()
