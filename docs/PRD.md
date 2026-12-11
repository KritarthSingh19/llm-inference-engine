# Product Requirements — llm-inference-engine

| | |
|---|---|
| **Owner** | Kritarth Singh |
| **Status** | Weeks 1–5 complete (2026-12-11) · see [ROADMAP.md](ROADMAP.md) |
| **Related** | [DESIGN.md](DESIGN.md) · [BENCHMARKING.md](BENCHMARKING.md) · [TESTING.md](TESTING.md) · [DECISIONS.md](DECISIONS.md) |

## 1. Problem

To answer many users at once, an LLM server runs many requests through one GPU together.
The simplest way — Hugging Face `generate()` on a fixed batch — has two costs:

1. **Wasted compute.** A fixed batch keeps running until its *longest* request finishes.
   Requests that are already done keep being computed as padding. On this project's workload
   that waste is 42.2% of the output tokens the GPU computes at batch size 8, and 45.6% at 32.
2. **Waiting in line.** A new request cannot start until the whole current batch ends, so
   short requests wait for long ones.

Production servers such as vLLM avoid both with two techniques: a **paged KV cache**
(memory handed out in small blocks, like pages in an operating system) and **continuous
batching** (the batch is rebuilt at every step). This project rebuilds both from scratch,
small enough to understand line by line, and measures what they actually buy on a laptop GPU.

## 2. Goal

Build an inference engine that **produces exactly the same output as Hugging Face `generate()`
and is faster on the same workload, hardware and settings**, and prove it with reproducible,
traceable benchmarks.

The bar was set before any results: *beat naive HF at equal concurrency, with identical outputs.*
No numeric speed-up target was fixed in advance.

## 3. Audience

- **Primary — the author:** to learn how LLM serving works at the level of KV memory, scheduling and GPU kernels.
- **Secondary — reviewers** (recruiters, interviewers): they need evidence they can check, not claims.

## 4. Scope

### In scope

| Area | What | Status |
|---|---|---|
| Model | Own forward pass for Qwen2 / Llama checkpoints (RMSNorm, RoPE, grouped-query attention, SwiGLU), loading HF weights | Done |
| Memory | Paged KV cache: fixed-size blocks, per-request block tables, block allocator | Done |
| Scheduling | Continuous batching: first-come-first-served admission, token budget, preemption by recompute | Done |
| Engine | One model pass per step; prompts and single decode tokens mixed in one packed batch | Done |
| Evidence | HF baseline, engine benchmark, real-model correctness check, step profiler, GPU microbenchmark, results summariser | Done |
| Evidence | Benchmark with requests arriving over time, measuring time-to-first-token | Built; GPU runs pending |
| Quantization | INT8 weight-only, to fit Qwen2.5-1.5B on the 4 GB GPU | Week 6 |
| Serving | Streaming HTTP API (FastAPI, server-sent events), cancel on disconnect, load test | Week 7 |
| Reporting | Ablations, plots generated from JSON, final README | Week 8 |

### Out of scope

- Sampling (temperature, top-k, top-p). Benchmarks use greedy decoding so outputs can be compared exactly.
- Multiple GPUs; tensor or pipeline parallelism.
- Competing with vLLM, TensorRT-LLM or similar. The claim is "faster than naive HF", nothing more.
- Architectures other than Qwen2 / Llama; rope scaling; sliding-window attention.
  Unsupported configurations raise an error instead of running incorrectly.

## 5. Requirements

### 5.1 Functional

| ID | Requirement |
|---|---|
| F1 | Load a Hugging Face Qwen2 or Llama checkpoint into the engine's own model. |
| F2 | Generate greedy tokens for many requests with different prompt and output lengths at the same time. |
| F3 | Accept new requests while others are running; free a request's memory the moment it finishes. |
| F4 | When KV memory runs out, pause the newest request and recompute it later; never lose generated tokens. |
| F5 | Reject a request that can never fit (longer than the memory pool or the per-step token budget) with an error. |
| F6 | Cancel a running or waiting request on demand and free its memory (needed for client disconnects in week 7). Done: `LLMEngine.abort()`; cancelling an already-finished request changes nothing. |

### 5.2 Correctness — hard requirements

| ID | Requirement | Verified by |
|---|---|---|
| C1 | The own model's logits match HF within floating-point tolerance for the dtype. | `test_model_equivalence.py`; `verify_against_hf.py` |
| C2 | Greedy output tokens are identical to HF `generate()` run with plain greedy decoding. | same |
| C3 | Results do not depend on how requests are batched: paged cache = contiguous cache; a request batched with others = the same request alone; a preempted and recomputed request = one never preempted. | `test_paged_attention.py`; `test_engine.py` |
| C4 | No memory leaks: every KV block returns to the pool. | asserted at the end of the paged and engine tests |

### 5.3 Evidence — hard requirements

| ID | Requirement |
|---|---|
| E1 | Every reported number comes from a JSON file in `results/` produced on the benchmark machine. |
| E2 | Comparisons are like-for-like: same workload, same dtype, same maximum number of concurrent requests. |
| E3 | Each result records hardware, software versions, configuration, decoding settings and git commit. |
| E4 | Development-machine runs are labelled `dev_only` and kept out of `results/`. |

### 5.4 Non-functional

| ID | Requirement |
|---|---|
| N1 | Runs within the GTX 1650's ~3.2 GiB of free VRAM. The engine benchmark refuses a KV pool larger than 80% of the memory left after loading weights; the HF baseline prints a warning when its KV estimate approaches that limit. |
| N2 | Reproducible: workloads are generated from fixed seeds; the same command gives the same requests. |
| N3 | Runs on Windows (benchmarks) and macOS (development) from one codebase. |
| N4 | Unit tests need no GPU and no model download, and finish in seconds. |

## 6. Success criteria and current state

| Criterion | Bar | Current (GTX 1650, fp32) | Evidence |
|---|---|---|---|
| Throughput vs HF static, equal concurrency | > 1× | **1.56× at 8 · 1.76× at 32** | [BENCHMARKING.md §6.1](BENCHMARKING.md#61-headline--fp32-the-right-dtype-for-this-gpu-see-7) |
| p95 latency vs HF static, equal concurrency | lower | **−43% at 8 · −49% at 32** | same |
| Wasted compute | 0% | **0%** (HF: 42–46%) | same |
| Logits vs HF (fp32, real model) | within tolerance | **identical** (max difference 0) | `results/correctness_vs_hf_20261211-034325.json` |
| Greedy tokens vs HF | identical | **identical** on all check prompts | same |
| Unit tests | all pass | **59 pass** — Mac at the latest code; Windows last ran the full suite before the decode-attention rewrite | [TESTING.md](TESTING.md) |

### Acceptance criteria for the remaining milestones

| Milestone | Accepted when |
|---|---|
| Week 6 — INT8 | Qwen2.5-1.5B loads and generates on the GTX 1650; memory, throughput and a quality measure (e.g. perplexity on real text) are reported against the unquantized model, including if it is slower. |
| Week 7 — server | A streaming HTTP endpoint serves concurrent clients; cancelling a request frees its memory; time-to-first-token and inter-token latency under load are recorded in `results/server_*.json`. |
| Week 8 — report | Every number in the README links to a results file; plots are generated from the JSONs by a script. |

## 7. Constraints

| Constraint | Detail |
|---|---|
| Benchmark machine | Windows 11 laptop, Ryzen 5 5600H, NVIDIA GTX 1650 4 GB (Turing, compute capability 7.5). No tensor cores, no BF16, no FlashAttention-2. About 3.2 GiB VRAM free. |
| Development machine | MacBook Air (Apple Silicon). Used for correctness checks only, never for performance numbers. |
| Models | Qwen2.5-0.5B-Instruct (main). Qwen2.5-1.5B is ~6 GB in fp32 and does not fit; in fp16 it barely fits but fp16 is slow on this GPU. |
| Budget | Zero: local hardware and open models. |

## 8. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| The headline benchmark is offline: all 64 requests arrive at once | Under-states continuous batching, which helps most when requests arrive over time; says nothing about interactive latency | Online benchmark built (`benchmarks/online_bench.py`); run it on the GPU before making serving-latency claims |
| Prompts are random tokens | Speed results are valid; output quality is not measured | Add a quality check on real text before INT8 claims |
| One run per configuration | No measure of run-to-run variation | `scripts/summarize_results.py` reports runs, mean and range per configuration; repeat the headline runs at least 3 times |
| INT8 may be slower on this GPU | fp32 matmul is the fast path; converting INT8 weights adds work | Frame week 6 as "fit a bigger model" and report speed honestly |
| CPU work now about equals GPU time per step | Further GPU-side gains are capped | CUDA graphs for decode steps |
