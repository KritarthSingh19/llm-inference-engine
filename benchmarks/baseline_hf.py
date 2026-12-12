"""Baseline: naive HuggingFace generate(). This is the number we must beat.

Two modes:
  sequential : one request at a time (batch 1).
  static     : fixed batches of --batch-size, left-padded. Each batch runs until
               its LONGEST request is done, so short requests waste compute.
               Only each request's own tokens count as useful output.

Workload: --num-requests random-token prompts of --prompt-len tokens; each request
wants an output length drawn from [--min-new, --max-new] (seeded). EOS is ignored
so the token count is exact and reproducible.

Example (on the GTX 1650 laptop):
    python -m benchmarks.baseline_hf --model Qwen/Qwen2.5-0.5B-Instruct --mode static --batch-size 8

Writes results/baseline_hf_<mode>_<timestamp>.json. Runs on MPS/CPU are tagged
"dev_only": true and go to results/dev/ (git-ignored); they must never be quoted.
"""
from __future__ import annotations

import argparse
import time
from typing import List

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from benchmarks.gpu_monitor import GpuMonitor
from benchmarks.common import (environment, force_plain_greedy, git_commit, make_output_lens, make_prompts,
                               percentile, pick_device, pick_dtype, sync, write_result)


def kv_bytes_per_token(cfg, dtype: torch.dtype) -> int:
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    elem = torch.finfo(dtype).bits // 8
    return 2 * cfg.num_hidden_layers * n_kv * head_dim * elem  # K and V


def memory_check(model, cfg, dtype, device, batch: int, max_tokens: int) -> dict:
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    kv = kv_bytes_per_token(cfg, dtype) * batch * max_tokens
    info = {"weights_gib": round(weights / 2**30, 3), "kv_estimate_gib": round(kv / 2**30, 3)}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        info["vram_free_after_load_gib"] = round(free / 2**30, 3)
        if kv > 0.8 * free:
            print(f"WARNING: KV estimate {kv / 2**30:.2f} GiB is close to free VRAM "
                  f"{free / 2**30:.2f} GiB - expect OOM. Lower --batch-size or lengths.")
    return info


@torch.inference_mode()
def generate_batch(model, prompts: List[List[int]], new_tokens: int, pad_id: int, device,
                   stopping_criteria=None) -> None:
    """Left-pad `prompts` and greedy-generate exactly `new_tokens` tokens for all of them.

    stopping_criteria (optional) is passed to generate(); online_bench.py uses it only
    to timestamp the first generated token - it never stops generation.
    """
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):  # left padding: generation continues from the right edge
        ids[i, width - len(p):] = torch.tensor(p)
        mask[i, width - len(p):] = 1
    model.generate(
        input_ids=ids.to(device), attention_mask=mask.to(device),
        max_new_tokens=new_tokens, min_new_tokens=new_tokens,
        do_sample=False, pad_token_id=pad_id, use_cache=True,
        stopping_criteria=stopping_criteria,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--mode", choices=["sequential", "static"], default="static")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--min-new", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    batch = 1 if args.mode == "sequential" else args.batch_size
    print(f"device={device} dtype={dtype} mode={args.mode} batch={batch}")

    cfg = AutoConfig.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    gen_cfg = force_plain_greedy(model)
    # SDPA is the fastest attention HF offers on Turing (no FlashAttention-2 on sm_75).
    print(f"attn_implementation={getattr(model.config, '_attn_implementation', 'unknown')}")
    pad_id = cfg.pad_token_id if cfg.pad_token_id is not None else (cfg.eos_token_id or 0)
    if isinstance(pad_id, list):
        pad_id = pad_id[0]

    prompts = make_prompts(cfg.vocab_size, args.num_requests, args.prompt_len, args.seed)
    out_lens = make_output_lens(args.num_requests, args.min_new, args.max_new, args.seed)
    mem = memory_check(model, cfg, dtype, device, batch, args.prompt_len + args.max_new)

    monitor = GpuMonitor().__enter__()   # started before the warm-up: its start-up is not timed
    # Warm-up (CUDA context, kernels, allocator) - not timed.
    generate_batch(model, prompts[:batch], 8, pad_id, device)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    latencies: List[float] = []
    generated_total = 0  # tokens actually computed, incl. waste
    win_start = monitor.now()
    t_start = time.perf_counter()
    for i in range(0, args.num_requests, batch):
        chunk = prompts[i:i + batch]
        lens = out_lens[i:i + batch]
        generate_batch(model, chunk, max(lens), pad_id, device)
        sync(device)
        # Every request in a static batch returns only when the whole batch does.
        latencies += [time.perf_counter() - t_start] * len(chunk)
        generated_total += max(lens) * len(chunk)
    wall = time.perf_counter() - t_start
    win_end = monitor.now()
    monitor.__exit__(None, None, None)

    useful = sum(out_lens)
    result = {
        "benchmark": "baseline_hf",
        "dev_only": device.type != "cuda",
        "git_commit": git_commit(),
        "env": environment(device),
        "config": {**vars(args), "dtype": str(dtype), "effective_batch": batch,
                   "generation": gen_cfg},
        "memory": {**mem, **({"peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3)}
                              if device.type == "cuda" else {})},
        "gpu_monitor": monitor.summary(window=(win_start, win_end)),
        "metrics": {
            "wall_time_s": round(wall, 3),
            "useful_output_tokens": useful,
            "computed_output_tokens": generated_total,
            "wasted_fraction": round(1 - useful / generated_total, 4),
            "output_throughput_tok_s": round(useful / wall, 2),
            "request_throughput_req_s": round(args.num_requests / wall, 3),
            # latency = time from benchmark start until the request's result is available
            "latency_p50_s": round(percentile(latencies, 50), 3),
            "latency_p95_s": round(percentile(latencies, 95), 3),
        },
    }
    path = write_result(f"baseline_hf_{args.mode}", result, dev_only=result["dev_only"])
    print(f"{result['metrics']}\nwrote {path}")
    if result["dev_only"]:
        print("NOTE: not a CUDA run -> dev_only=true, do not report these numbers.")


if __name__ == "__main__":
    main()
