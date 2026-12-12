# Roadmap

**Last updated:** 2026-12-12 · **Status:** all 8 planned weeks complete — engine, benchmarks, profiling-driven optimisation, streaming server, INT8, one-setting-at-a-time comparisons, charts and final README. Open items are in §4.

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
| 5 | Engine loop: scheduler + paged model = continuous batching | Engine JSONs vs baseline on the same workload | ✅ Done — 1.53× / 1.76× vs HF (fp32, clean re-run, 4–10 runs each) |
| 5b–5c | Profile-driven optimisation (not in the original plan) | Each change exact and measured | ✅ Done — 100.9 → 420.4 tok/s at 32 concurrent |
| 6 | INT8 weight-only quantization | Qwen2.5-1.5B runs on the GPU; memory, speed and quality delta reported | ✅ Done — 1.5B: half the memory of fp16, 3.2× the throughput, +0.5% perplexity (BENCHMARKING §13) |
| 7 | Streaming FastAPI server (SSE), cancel on disconnect, load-test client | TTFT and inter-token latency under load in `results/server_*.json` | ✅ Done — median TTFT 0.140–0.142 s over HTTP; cancelled clients free their memory |
| 8 | Ablations (block size, concurrency, INT8 on/off), plots from JSON, final README | Every README number traceable to a results file | ✅ Done — ablations (BENCHMARKING §14), five charts from `results/` with a source list (`plots/SOURCES.md`), final README |

## 4. Next steps, in order

1. **Loose ends — done 2026-12-11.**
   - ✅ `git_commit()` ignores untracked files, so `-dirty` means changed code (ADR-014).
   - ✅ `--dtype auto` measures fp16 vs fp32 on the GPU and uses the faster (ADR-012).
   - ✅ `LLMEngine.abort()` to cancel a request; aborting a finished request no longer marks it aborted.
   - ✅ `pytest -q`: 73 pass on the Mac and on Windows at commit `49d64b6`.
2. **Strengthen the evidence — done 2026-12-11.**
   - ✅ `scripts/summarize_results.py`: groups repeated runs by configuration and commit, shows mean and range.
   - ✅ Four fp32 headline runs repeated 3 times at one commit: 1.54× at 8, 1.66× at 32 (BENCHMARKING §6.1).
   - ✅ Online benchmark run at 4 rates: engine median time-to-first-token 0.109–0.125 s vs 4.971–12.285 s (§10.1).
   - ✅ Engine run-to-run variation answered 2026-12-12 (BENCHMARKING §14.4): on a quiet machine the 0.5B varies 0.4%
     over 6 runs; earlier swings came from other programs running. Clean re-run of the 0.5B comparisons done the same
     evening (41 runs, every configuration within 1%).
   - (superseded) Engine run-to-run variation: measured again in the week-8 sweep (BENCHMARKING §14.4) — large for 0.5B
     (314–417 tok/s for one configuration), under 1% for 1.5B. Cause still unmeasured; next step is to record GPU
     clocks and temperature with each run — recorder added 2026-12-12 (`benchmarks/gpu_monitor.py`); next, run
     `run_sweep.py --plan repeat` (BENCHMARKING §14.4).
   - ⬜ Repeat the online runs (currently one per rate).
3. **Week 7 — server built 2026-12-11.** `python -m server`; 20 tests (DESIGN §11, ADR-015).
   - ✅ `pytest -q`: 94 pass on the Mac and on Windows.
   - ✅ Load test at rates 1–4 and with 25% of clients cancelling (BENCHMARKING §12.1).
   - ✅ HTTP overhead answered 2026-12-12 (BENCHMARKING §12.2): measured in one session it is −5 to +16 ms to the
     median time to first token with no measurable throughput cost; the earlier +15–33 ms / 6–13% compared different
     sessions. The detokenizer's O(n²) re-decode was replaced, but it cost at most 0.075 ms per token.
4. **Speed (optional).** CUDA graphs for decode steps: CPU work per step is now about equal to GPU time.
   Smaller win: store K/V in the layout decode attention needs, removing ~2.7 ms/step of copies.
5. ✅ **Week 6 (INT8) and week 8 (comparisons, charts, final README)** — done 2026-12-12 (BENCHMARKING §13–14).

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
| 2026-12-11 | Online benchmark, results summariser, measured `--dtype auto`, engine cancel, `-dirty` fix | `benchmarks/online*.py`, `scripts/summarize_results.py`, ADR-012 to ADR-014 |
| 2026-12-11 | Repeated headline runs (3×): 1.54× / 1.66× vs HF; online: median TTFT 0.109–0.125 s vs 4.971–12.285 s | `results/*_20261211-14*.json` |
| 2026-12-11 | Streaming HTTP server with cancel on disconnect, and a load-test client | `server/`, `benchmarks/server_load.py`, ADR-015 |
| 2026-12-11 | Server load test: median TTFT 0.140–0.142 s over HTTP (+15–33 ms vs in-process); cancelled clients free all memory | `results/server_load_*.json` |
| 2026-12-11 | INT8 weight-only quantization: Qwen2.5-1.5B weights 2.875 → 1.441 GiB, perplexity 15.61 → 15.70 | `results/quant_eval_*.json`, ADR-016 |
| 2026-12-12 | Charts drawn from `results/` with a value-by-value source list | `scripts/make_plots.py`, `plots/SOURCES.md` |
| 2026-12-12 | Same-session server vs in-process: HTTP adds −5 to +16 ms to median TTFT, no measurable throughput cost; windowed detokenizer 4.6× less decode work | `results/*_20261212-17*.json`, BENCHMARKING §12.2 |
| 2026-12-12 | Variation answered (quiet machine: under 1%), then a clean re-run of every 0.5B comparison (41 runs): headline 1.53× / 1.76×; block size within 0.2%; 0.5B int8 −31%; engine ÷ HF 0.89× at 1 → 2.08× at 64 | `results/*_20261212-2*.json`, BENCHMARKING §6.1, §14 |
| 2026-12-12 | One-setting-at-a-time sweep (32 runs; its 0.5B results superseded by the clean re-run): block size no measurable effect; engine 0.94× HF at 1 request → 2.08× at 64; 1.5B int8 3.22× fp16 over 3 runs | `results/*_20261212-1*.json`, BENCHMARKING §14 |
