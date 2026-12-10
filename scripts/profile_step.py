"""Where does one decode step's time go? (week 5b diagnosis)

Fills the engine with --batch running sequences, then times steady-state
decode steps piece by piece:
  schedule  - scheduler bookkeeping (CPU)
  build     - packing the batch + host->device copies
  forward   - model.forward_paged, wall clock (CPU issuing kernels + waiting)
  gpu       - the same forward measured with CUDA events (GPU busy time)
  sample    - argmax + .tolist() + scheduler.append_token
If gpu << forward, the step is limited by CPU-side kernel launching, not the GPU.
Also runs torch.profiler for a few steps and reports kernel launches per step.

    python scripts/profile_step.py --batch 8
    python scripts/profile_step.py --batch 32
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from transformers import AutoConfig  # noqa: E402

from benchmarks.common import environment, git_commit, make_prompts, pick_device, pick_dtype, write_result  # noqa: E402
from engine.engine import LLMEngine  # noqa: E402
from engine.model import load_pretrained  # noqa: E402
from engine.paged import build_batch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--profile-steps", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float32", choices=["float16", "float32"],
                    help="float32 is ~4x faster than float16 for matmuls on the GTX 1650")
    args = ap.parse_args()

    device = pick_device(args.device)
    if device.type != "cuda":
        raise SystemExit("profile_step.py measures CUDA timings; run it on the GTX 1650 machine.")
    dtype = pick_dtype(args.dtype, device)
    cfg = AutoConfig.from_pretrained(args.model)
    model = load_pretrained(args.model, dtype, device)
    engine = LLMEngine(model, num_blocks=2048, block_size=16, max_num_seqs=args.batch)
    sched, pool = engine.scheduler, engine.pool

    total = args.steps + args.profile_steps + 20
    for p in make_prompts(cfg.vocab_size, args.batch, args.prompt_len, seed=0):
        engine.add_request(p, max_new_tokens=total + 50)
    while sched.waiting:                     # prefill everyone
        engine.step()
    for _ in range(10):                      # warm up the decode path
        engine.step()
    torch.cuda.synchronize()

    def timed_step():
        t0 = time.perf_counter()
        out = sched.schedule()
        t1 = time.perf_counter()
        items = [([s.all_token_ids[-1]], s.num_tokens - 1, s.block_table) for s in out.decode_seqs]
        assert not out.prefill_seqs and len(items) == args.batch
        batch = build_batch(items, device)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        logits = model.forward_paged(batch, pool, last_only=True)
        ev1.record()
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        toks = logits.argmax(-1).tolist()
        for s, tok in zip(out.decode_seqs, toks):
            sched.append_token(s, tok)
        t4 = time.perf_counter()
        return {"schedule": t1 - t0, "build": t2 - t1, "forward": t3 - t2,
                "gpu": ev0.elapsed_time(ev1) / 1000, "sample": t4 - t3, "total": t4 - t0}

    rows = [timed_step() for _ in range(args.steps)]
    med = {k: statistics.median(r[k] for r in rows) * 1000 for k in rows[0]}

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(args.profile_steps):
            timed_step()
    ka = prof.key_averages()

    def gpu_us(e) -> float:  # attribute was renamed cuda -> device in recent torch
        v = getattr(e, "self_device_time_total", None)
        return v if v is not None else e.self_cuda_time_total

    launches = sum(e.count for e in ka if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"))
    top = sorted(ka, key=lambda e: e.self_cpu_time_total, reverse=True)[:12]

    print(f"\nbatch={args.batch}  median over {args.steps} decode steps (ms):")
    for k in ("schedule", "build", "forward", "gpu", "sample", "total"):
        print(f"  {k:9s} {med[k]:8.2f}")
    print(f"  GPU busy during forward: {100 * med['gpu'] / med['forward']:.0f}%")
    print(f"  kernel launches per step: {launches / args.profile_steps:.0f}")
    print("\nTop ops by GPU self time (profiled steps) - where the GPU actually spends the step:")
    print(ka.table(sort_by="self_cuda_time_total", row_limit=15))
    print("\nTop ops by CPU self time (profiled steps) - matters once the GPU stops being the bottleneck:")
    print(ka.table(sort_by="self_cpu_time_total", row_limit=8))

    payload = {
        "benchmark": "profile_step", "dev_only": False, "git_commit": git_commit(),
        "env": environment(device), "config": vars(args),
        "median_ms": {k: round(v, 3) for k, v in med.items()},
        "gpu_busy_fraction": round(med["gpu"] / med["forward"], 3),
        "kernel_launches_per_step": round(launches / args.profile_steps),
        "top_cpu_ops": [{"op": e.key, "count": e.count, "self_cpu_ms": round(e.self_cpu_time_total / 1000, 3)}
                        for e in top],
        "top_gpu_ops": [{"op": e.key, "count": e.count,
                         "self_cuda_ms_per_step": round(gpu_us(e) / 1000 / args.profile_steps, 3)}
                        for e in sorted(ka, key=gpu_us, reverse=True)[:15]],
    }
    print(f"wrote {write_result(f'profile_step_b{args.batch}', payload)}")


if __name__ == "__main__":
    main()
