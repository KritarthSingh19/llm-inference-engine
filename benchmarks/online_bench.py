"""Online benchmark: requests arrive over time (Poisson), engine vs naive HF server.

Same 64 prompts and output lengths as the offline benchmarks; only *when* each
request arrives changes. For each arrival rate, records time-to-first-token (TTFT),
time per output token (TPOT), end-to-end latency and throughput.

    python -m benchmarks.online_bench --system engine --rates 1,2,3,4
    python -m benchmarks.online_bench --system hf     --rates 1,2,3,4

Both systems run at most --max-concurrency requests at once (default 32).
HF policy: when the GPU is free, take up to N waiting requests, run generate() to the
longest one's length, and return all their results together (HF's generate() cannot
stream a batch). Its TTFT is taken when the batch's first token exists on the GPU,
which is generous to HF: a real client would only see results when the batch ends.
Writes results/online_<system>_r<rate>_<timestamp>.json per rate.
"""
from __future__ import annotations

import argparse
import time
from typing import List

import torch
from transformers import AutoConfig, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList

from benchmarks.baseline_hf import generate_batch
from benchmarks.gpu_monitor import GpuMonitor
from benchmarks.common import (environment, force_plain_greedy, git_commit, make_output_lens,
                               make_prompts, pick_device, pick_dtype, sync, write_result)
from benchmarks.online import make_arrivals, run_engine_online, run_static_online, summarize


class FirstTokenTimer(StoppingCriteria):
    """Records when generate() has produced its first token; never stops generation."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.first = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.first is None:
            sync(self.device)
            self.first = time.perf_counter()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["engine", "hf"])
    ap.add_argument("--rates", default="1,2,3,4", help="comma-separated arrival rates, requests/second")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--min-new", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-concurrency", type=int, default=32,
                    help="engine: max running requests; hf: batch size")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-gib", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"])
    ap.add_argument("--quant", default="none", choices=["none", "int8"],
                    help="int8: int8 weights, compute in --dtype (engine/quant.py)")
    args = ap.parse_args()

    if args.system == "hf" and args.quant != "none":
        raise SystemExit("--quant applies to this engine only; the HF baseline always runs unquantized")
    rates = [float(r) for r in args.rates.split(",")]
    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    cfg = AutoConfig.from_pretrained(args.model)
    prompts = make_prompts(cfg.vocab_size, args.num_requests, args.prompt_len, args.seed)
    out_lens = make_output_lens(args.num_requests, args.min_new, args.max_new, args.seed)
    extra = {}

    if args.system == "engine":
        from engine.engine import LLMEngine
        from engine.model import load_pretrained
        from engine.paged import PagedKVPool

        model = load_pretrained(args.model, dtype, device, quant=None if args.quant == "none" else args.quant)
        c = model.cfg
        per_token = PagedKVPool.bytes_per_token(c.num_layers, c.num_kv_heads, c.head_dim, dtype)
        num_blocks = int(args.kv_gib * 2**30) // (per_token * args.block_size)
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            if num_blocks * args.block_size * per_token > 0.8 * free:
                raise SystemExit(f"--kv-gib {args.kv_gib} does not fit: only {free / 2**30:.2f} GiB free.")
        LLMEngine(model, num_blocks=64, block_size=args.block_size).generate(prompts[:4], 8)  # warm-up
        sync(device)
        extra["num_blocks"] = num_blocks
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
        extra["generation"] = force_plain_greedy(model)
        pad_id = cfg.pad_token_id if cfg.pad_token_id is not None else (cfg.eos_token_id or 0)
        if isinstance(pad_id, list):
            pad_id = pad_id[0]
        generate_batch(model, prompts[:args.max_concurrency], 8, pad_id, device)  # warm-up
        sync(device)

    print(f"system={args.system} device={device} dtype={dtype} max_concurrency={args.max_concurrency}")
    monitor = GpuMonitor().__enter__()
    for rate in rates:
        arrivals = make_arrivals(args.num_requests, rate, args.seed)
        win_start = monitor.now()
        if args.system == "engine":
            engine = LLMEngine(model, num_blocks=num_blocks, block_size=args.block_size,
                               max_num_seqs=args.max_concurrency)
            records = run_engine_online(engine, prompts, out_lens, arrivals)
            stats = {"steps": engine.num_steps, "max_running": engine.max_running,
                     "preemptions": engine.num_preemptions, "recomputed_tokens": engine.recomputed_tokens}
        else:
            batches: List[int] = []

            def run_batch(idx: List[int]) -> float:
                timer = FirstTokenTimer(device)
                with torch.inference_mode():
                    generate_batch(model, [prompts[i] for i in idx], max(out_lens[i] for i in idx),
                                   pad_id, device, stopping_criteria=StoppingCriteriaList([timer]))
                sync(device)
                batches.append(len(idx))
                return timer.first

            records = run_static_online(run_batch, arrivals, out_lens, args.max_concurrency)
            stats = {"batches": len(batches), "mean_batch_size": round(sum(batches) / len(batches), 2)}

        win_end = monitor.now()
        metrics = summarize(records)
        result = {
            "benchmark": f"online_{args.system}",
            "dev_only": device.type != "cuda",
            "git_commit": git_commit(),
            "env": environment(device),
            "config": {**vars(args), "rate": rate, "dtype": str(dtype), **extra},
            "system_stats": stats,
            "gpu_monitor": monitor.summary(window=(win_start, win_end)),
            "metrics": metrics,
            "requests": [{"arrival": round(r.arrival, 4), "first_token": round(r.first_token, 4),
                          "finish": round(r.finish, 4), "output_tokens": r.output_tokens} for r in records],
        }
        path = write_result(f"online_{args.system}_r{rate:g}", result, dev_only=result["dev_only"])
        print(f"rate={rate:g}/s  {metrics}\n  {stats}\n  wrote {path}")
    monitor.__exit__(None, None, None)


if __name__ == "__main__":
    main()
