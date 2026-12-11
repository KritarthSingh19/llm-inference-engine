# Roadmap

**Last updated:** 2026-12-11 · **Code at:** commit `88b3f22` · **Status:** weeks 1–5 complete, plus profiling-driven optimisation.

This file answers three questions: *what is the plan, where are we, and what comes next.*
Results live in [BENCHMARKING.md](BENCHMARKING.md); the reasoning behind changes lives in
[DECISIONS.md](DECISIONS.md).

## 1. Ground rules

1. **Evidence.** A number may be quoted only if it comes from a JSON file in `results/` produced on the
   benchmark machine (Ryzen 5 5600H + GTX 1650 4 GB). Mac runs are development checks only.
2. **Exactness first.** No speed result counts until `scripts/verify_against_hf.py` passes at the same commit.
3. **Fair comparisons.** Same workload, same dtype, same maximum concurrency.

## 2. Hardware facts that shape the plan

| Fact | Consequence |
|---|---|
| GTX 1650: Turing (sm_75), no tensor cores, no BF16, no FlashAttention-2 | Plain PyTorch kernels only; Triton is optional (no official Windows wheels) and needs a PyTorch fallback |
| **fp16 matmul ~4× slower than fp32** on this GPU (`results/gpu_microbench_20261211-031553.json`) | **fp32 is the working dtype** for every benchmark |
| ~3.2 GiB VRAM free in practice (3.22 / 4.00 GiB from `check_env.py`) | Qwen2.5-0.5B in fp32 (weights 1.84 GiB) fits with a 0.5 GiB KV pool |
| Qwen2.5-1.5B: ~6 GB in fp32, ~3 GB in fp16 | Does not fit in fp32; in fp16 it barely fits but fp16 is slow here → INT8 is needed to run it well |

## 3. Plan and status

| Week | Goal | Done when | Status |
|---|---|---|---|
| 1 | Scaffold, environment check, block allocator, continuous-batching scheduler | Unit tests pass; GPU environment checked | ✅ Done |
| 2 | Baseline: HF `generate()` sequential and static batching | Baseline JSONs for Qwen2.5-0.5B | ✅ Done (TinyLlama baseline optional, not done) |
| 3 | Own Qwen2/Llama forward pass with a contiguous KV cache | Logits match HF; greedy outputs identical | ✅ Done — fp32 logits exactly equal |
| 4 | Paged KV cache and paged attention | Paged == contiguous | ✅ Done |
| 5 | Engine loop: scheduler + paged model = continuous batching | Engine JSONs vs baseline on the same workload | ✅ Done — 1.56× / 1.76× vs HF (fp32) |
| 5b–5c | Profile-driven optimisation (not in the original plan) | Each change exact and measured | ✅ Done — 100.9 → 420.4 tok/s at 32 concurrent |
| 6 | INT8 weight-only quantization | Qwen2.5-1.5B runs on the GPU; memory, speed and quality delta reported | ⬜ Planned — **revised goal**, see §5 |
| 7 | Streaming FastAPI server (SSE), cancel on disconnect, load-test client | TTFT and inter-token latency under load in `results/server_*.json` | ⬜ Planned |
| 8 | Ablations (block size, concurrency, INT8 on/off), plots from JSON, final README | Every README number traceable to a results file | ⬜ Planned |

## 4. Next steps, in order

1. **Close loose ends (small).**
   - Run `pytest -q` on Windows at the latest commit (the last full Windows run predates the decode-attention rewrite).
   - `git_commit()`: ignore untracked files (`git status --porcelain --untracked-files=no`) so `-dirty` means changed code.
   - Make `--dtype auto` choose fp32 on GPUs without tensor cores.
2. **Strengthen the evidence.**
   - Repeat the four headline runs at least 3 times and report the spread.
   - Add an **arrival-rate benchmark** (requests arriving over time, Poisson) measuring time-to-first-token
     and latency under load — the setting where continuous batching matters most.
3. **Speed (optional).** CUDA graphs for decode steps: CPU work per step is now about equal to GPU time.
   Smaller win: store K/V in the layout decode attention needs, removing ~2.7 ms/step of copies.
4. **Week 6 → 7 → 8** as planned.

## 5. Revised week 6 goal

The original plan expected INT8 to make decoding faster. On this GPU the evidence says otherwise:
fp32 matmuls are the fast path, so converting INT8 weights back to fp32 on every step adds work.
**New goal:** use INT8 to *fit* Qwen2.5-1.5B on the 4 GB card, and report memory, speed and output
quality honestly — including if it is slower than fp32 Qwen2.5-0.5B.

## 6. History

| Date | Milestone | Evidence |
|---|---|---|
| 2026-12-10 | Repo created; allocator + scheduler with unit tests | `tests/test_block_allocator.py`, `tests/test_scheduler.py` |
| 2026-12-10 | HF baseline on the GTX 1650 (fp16): sequential 21.5 tok/s; static b8 54.3 tok/s with 42.2% wasted compute | `results/baseline_hf_*_20261210-*.json` |
| 2026-12-10 | Own model matches HF; found the hidden `repetition_penalty = 1.1` in Qwen's generation config | `results/correctness_vs_hf_20261210-153116.json` |
| 2026-12-10 | Paged KV cache, paged == contiguous on the real model | `tests/test_paged_attention.py` |
| 2026-12-11 | Engine beats HF at equal concurrency (fp16): 1.34× at 8, 1.39× at 32 | `results/engine_20261211-0257*.json`, `0259*.json` |
| 2026-12-11 | Batched decode attention: only +1% / +9% → started profiling instead of guessing | `results/engine_20261211-025746.json`, `025920.json` |
| 2026-12-11 | Profiler + microbenchmark: fp16 matmul ~4× slower than fp32 → switched to fp32 | `results/profile_step_b32_20261211-030721.json`, `gpu_microbench_20261211-031553.json` |
| 2026-12-11 | Decode attention as GQA-grouped matmuls: step 57.5 → 40.5 ms; 420.4 tok/s at 32 | `results/profile_step_b32_20261211-034343.json`, `engine_20261211-034600.json` |
| 2026-12-11 | Project documents written | `docs/` |
