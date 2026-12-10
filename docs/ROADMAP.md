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
- [x] Week 1 code: allocator + scheduler + 20 unit tests passing (2026-12-10, Linux, Python 3.10)
- [ ] Week 1: `check_env.py` run on the GTX 1650
- [ ] Week 2: baseline JSONs
- [x] Week 3 correctness (Mac, dev): own Qwen2/Llama forward matches HF — fp32 max|dlogit| = 0, greedy identical on 3 prompts; fp16 greedy identical (2026-12-10). Lesson: HF generate() applied the checkpoint's repetition_penalty=1.1 even with do_sample=False; all HF calls now force plain greedy.
- [ ] Week 3: rerun `scripts/verify_against_hf.py` on the GTX 1650 (reportable JSON)
