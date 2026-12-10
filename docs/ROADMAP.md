# Roadmap (8 weeks)

Rule: every performance claim comes from a JSON file in `results/` produced on the
benchmark machine (Ryzen 5 5600H + GTX 1650 4 GB, Turing sm_75). MPS/CPU runs are dev-only.

Hardware constraints to remember:
- FP16 only (no BF16), no FlashAttention-2 (needs sm_80+). Use PyTorch SDPA or own kernels.
- ~3.5 GiB usable VRAM under Windows. Qwen2.5-1.5B FP16 weights alone are ~2.9 GiB -> only
  a small KV pool fits; it is the stress test, and INT8 (week 6) is what makes it comfortable.
- Triton has no official Windows wheels; any Triton kernel is optional (community `triton-windows`)
  and must have a pure-PyTorch fallback.

| Week | Goal | Done when |
|---|---|---|
| 1 | Scaffold, env check, block allocator, continuous-batching scheduler | `pytest` green; `check_env.py` output saved from the 1650 |
| 2 | **Baseline**: HF `generate()` sequential + static batching on the 1650 | `results/baseline_hf_*.json` for 0.5B (and TinyLlama) at batch 1/4/8 |
| 3 | Own model runner for Qwen2/Llama (load HF weights, RoPE, GQA, RMSNorm) with a contiguous KV cache | logits match HF within FP16 tolerance; greedy outputs identical |
| 4 | Paged KV cache: physical block pool tensor + paged attention (PyTorch gather reference; optional Triton) | paged == contiguous outputs; unit tests on slot mapping |
| 5 | Engine loop: scheduler + paged runner = continuous batching; same workload as week 2 | `results/engine_*.json`; throughput and p95 latency compared to baseline |
| 6 | INT8 weight-only quantization (per-channel, own dequant matmul) | memory + throughput JSON; perplexity/accuracy delta reported honestly |
| 7 | Streaming FastAPI server (SSE), async engine loop, cancel on disconnect, load-test client | TTFT / inter-token latency under concurrency in `results/server_*.json` |
| 8 | Ablations (block size, max batch, INT8 on/off), plots from JSON, README, resume bullets | every number in README traceable to a results file |

## Status
- [x] Week 1: allocator + scheduler, tests passing on Mac and Windows. GTX 1650 env: torch 2.14.1+cu126, sm_75, 3.22/4.00 GiB VRAM free.
- [x] Week 2: HF generate() baseline, Qwen2.5-0.5B-Instruct fp16, plain greedy, 64 requests, prompt 128 tokens, output 16-256 (seed 0), 8,698 useful tokens (2026-12-10):

| Mode | Wall (s) | Output tok/s | p50 / p95 latency (s) | Wasted compute |
|---|---|---|---|---|
| sequential (b1) | 404.5 | 21.5 | 219.5 / 382.7 | 0% |
| static b4 | 240.1 | 36.2 | 132.4 / 237.9 | 36.8% |
| static b8 | 160.1 | 54.3 | 88.3 / 160.1 | 42.2% |

  Files: results/baseline_hf_sequential_20261210-154348.json, results/baseline_hf_static_20261210-154831.json (b4), results/baseline_hf_static_20261210-153604.json (b8). results/baseline_hf_sequential_20261210-153308.json is a 16-request run and is not comparable.
- [x] Week 3: own Qwen2/Llama forward. Mac fp32: logits identical to HF (max diff 0). GTX 1650 fp16: greedy identical on 3 prompts, max |dlogit| <= 0.047 (results/correctness_vs_hf_20261210-153116.json).
  Lesson: Qwen2.5-Instruct's generation_config has repetition_penalty=1.1, which HF generate() applies even with do_sample=False; all HF calls force plain greedy.
- [x] Week 4 (Mac, fp32): paged KV pool + packed ragged batches (`engine/paged.py`, `Transformer.forward_paged`). 41 tests pass; real Qwen2.5-0.5B, 3 prompts of different lengths decoded together through the paged cache = identical to contiguous (2026-12-10).
- [x] Week 4 on GTX 1650: fp16 paged batched == contiguous on 3 prompts (results/correctness_vs_hf_20261211-023332.json)
- [x] Week 5 first result, same 64-request workload (8,698 useful tokens), GTX 1650 fp16, 2026-12-11:

| System | Max concurrent | Wall (s) | Output tok/s | p50 / p95 latency (s) | Wasted compute | Steps |
|---|---|---|---|---|---|---|
| HF static | 8 | 160.1 | 54.3 | 88.3 / 160.1 | 42.2% | - |
| **Engine** (paged + continuous) | 8 | 121.0 | 71.9 | 63.2 / 111.3 | 0% | 1,221 |
| HF static | 32 | 110.6 | 78.7 | 82.3 / 110.6 | 45.6% | - |
| **Engine** (paged + continuous) | 32 | 86.2 | 100.9 | 63.8 / 82.4 | 0% | 411 |

  Files: results/engine_20261211-023548.json (8), results/engine_20261211-023729.json (32), results/baseline_hf_static_20261211-024244.json (HF b32).
  Same concurrency: at 8, 1.32x throughput and p95 -30% vs HF static; at 32, 1.28x throughput and p95 -25%. Engine wastes 0% vs HF's 42-46%.
  Bottleneck: ~99 ms/step at 8 seqs, ~210 ms/step at 32 seqs -> per-sequence Python attention loop + per-step CPU batch building dominate, not the GPU.
- [x] Week 5b: batched decode attention (one padded SDPA per layer for all decode seqs, enable_gqa, fewer H2D copies). Outputs still exact (fp16 GPU verify OK). GTX 1650, same workload:
  8 concurrent: 72.8 tok/s, 119.5 s, p50/p95 61.7/109.7 s (results/engine_20261211-025746.json), was 71.9.
  32 concurrent: 109.7 tok/s, 79.3 s, p50/p95 57.4/75.6 s (results/engine_20261211-025920.json), was 100.9.
  Only +1% / +9%: the per-sequence attention loop was NOT the main cost. ~98 ms/step at 8 seqs vs a ~8-10 ms memory-bandwidth floor.
- [x] Week 5c: profiled a decode step (results/profile_step_b32_20261211-030721.json): GPU busy 100% of forward, CPU overhead ~1.4 ms/step, matmuls 56% of GPU time at ~1 ms each.
  Microbench (results/gpu_microbench_20261211-031553.json): GPU runs at full clocks (P0, 1785/6000 MHz, copy 173 GB/s), but **fp16 matmul is ~4x slower than fp32 on the GTX 1650** (no tensor cores; e.g. 4096^3: 0.34 vs 1.62 TFLOP/s). The "FP16 yes" assumption was right for support, wrong for speed.
- [x] **FP32 is the default dtype for this GPU from now on.** Qwen2.5-0.5B fp32 = ~2.0 GB weights, fits with a 0.5 GiB KV pool. Qwen2.5-1.5B fp32 (~6 GB) does not fit -> needs INT8 (week 6).
  Correctness fp32 on GPU: logits identical to HF (max diff 0), paged batched == contiguous (results/correctness_vs_hf_20261211-031807.json).

**Headline results: GTX 1650, fp32, Qwen2.5-0.5B-Instruct, same 64-request workload (8,698 useful tokens), 2026-12-11**

| System | Concurrent | Wall (s) | Output tok/s | p50 / p95 latency (s) | Wasted compute |
|---|---|---|---|---|---|
| HF static | 8 | 79.5 | 109.4 | 43.9 / 79.5 | 42.2% |
| **Engine** | 8 | 54.2 | 160.6 | 27.1 / 48.5 | 0% |
| HF static | 32 | 36.4 | 239.2 | 27.0 / 36.4 | 45.6% |
| **Engine** | 32 | 27.1 | 320.7 | 16.8 / 25.1 | 0% |

  Like-for-like: at 8 concurrent 1.47x throughput, p95 -39%; at 32 concurrent 1.34x throughput, p95 -31%.
  Files: HF b8 results/baseline_hf_static_20261211-031937.json, HF b32 results/baseline_hf_static_20261211-032025.json, engine 8 results/engine_20261211-032132.json, engine 32 results/engine_20261211-032213.json.
  Step time: ~44 ms at 8 seqs, ~66 ms at 32 seqs (was ~98 / ~193 ms in fp16).
- [x] fp32 profile at 32 seqs (results/profile_step_b32_20261211-033552.json): 57.5 ms/step = matmuls ~28 ms + **decode attention ~21 ms** (fused SDPA `fmha_cutlassF` 0.89 ms/layer for 1 query token; it tiles queries by 64).
- [x] Decode attention rewritten as GQA-grouped batched matmuls (the 7 query heads sharing a KV head become 7 rows). Exact: fp32 GPU logits = HF, paged = contiguous (results/correctness_vs_hf_20261211-034325.json).
  Step 57.5 -> 40.5 ms (results/profile_step_b32_20261211-034343.json). Engine 32 concurrent: **420.4 tok/s**, 20.7 s, p50/p95 12.0/18.5 s (results/engine_20261211-034600.json), was 320.7.
  vs HF static b32 fp32 (239.2 tok/s, p95 36.4 s): **1.76x throughput, p95 -49%**.
  Now: matmuls 74% of GPU time (~27 ms); K/V permute->contiguous copies ~2.7 ms; CPU work per step (~45 ms incl. ~16 ms kernel launching) is about equal to GPU time -> CPU is the next bottleneck (CUDA graphs).
- [ ] Rerun engine at 8 concurrent in fp32 with the new attention
- [ ] Optional: TinyLlama-1.1B baseline (download on Windows, not Mac - see scripts/fix_hf_cache_links.py)
