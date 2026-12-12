# llm-inference-engine

An LLM inference engine built from scratch — **paged KV cache** and **continuous batching**, the core ideas
behind servers like vLLM — that runs on a 4 GB laptop GPU and produces **exactly the same output as Hugging Face**.

- **1.53× and 1.76× the throughput** of Hugging Face `generate()` with 8 and 32 requests at once, rising to
  2.08× at 64; 11% slower (0.89×) when there is only one request and nothing to batch.
- **~0.1 s median time to first token** when requests arrive over time, against 5–12 s for a naive Hugging Face server.
- **INT8 weights** fit Qwen2.5-1.5B in 1.44 GiB on the same card, at **3.23× the throughput of fp16** for +0.5%
  perplexity.

![Offline throughput, engine vs naive HF](plots/engine_vs_hf.png)

## Results

NVIDIA GTX 1650 (4 GB) · fp32 · Qwen2.5-0.5B-Instruct · the same 64 requests for every system
(128-token prompts, 16–256 output tokens each, 8,698 output tokens in total, greedy decoding).

**All requests at once (offline)** — mean of 4 runs (engine at 32: 10), range in brackets, on a quiet machine:

| Requests at once | System | Output tokens/s | p95 completion time | Wasted compute |
|---|---|---|---|---|
| 8 | HF `generate()`, static batches | 109.9 (109.6–110.2) | 79.2 s | 42.2% |
| 8 | **This engine** | **168.6** (166.4–169.6) — **1.53×** | **45.7 s** (−42%) | **0%** |
| 32 | HF `generate()`, static batches | 238.8 (238.4–239.4) | 36.4 s | 45.6% |
| 32 | **This engine** | **419.4** (418.3–420.7) — **1.76×** | **18.6 s** (−49%) | **0%** |

**Requests arriving over time (online)** — at most 32 at once, one run per rate:

| Arrival rate | System | Median time to first token | p95 time to first token | p95 end-to-end |
|---|---|---|---|---|
| 0.8 req/s | naive HF server | 4.971 s | 12.688 s | 26.2 s |
| 0.8 req/s | **This engine** | **0.109 s** | **0.178 s** | **10.6 s** |
| 3.1 req/s | naive HF server | 7.589 s | 16.738 s | 33.6 s |
| 3.1 req/s | **This engine** | **0.125 s** | **0.235 s** | **12.0 s** |

![Median time to first token vs request rate](plots/ttft_vs_rate.png)

**INT8 weights** — speed from repeated runs at one commit (`66e5344`); memory and perplexity from one deterministic
run each ([BENCHMARKING §13](docs/BENCHMARKING.md#13-int8-weights--memory-quality-and-speed-week-6),
[§14](docs/BENCHMARKING.md#14-one-setting-at-a-time-week-8)):

| Model | Weights | Weight memory | WikiText-2 perplexity | Output tokens/s, 32 at once: mean (min–max, runs) |
|---|---|---|---|---|
| Qwen2.5-0.5B | fp32 | 1.84 GiB | 23.27 | 419.4 (418.3–420.7, 10) |
| Qwen2.5-0.5B | int8 | **0.46 GiB** | 23.16 | 289.0 (288.8–289.1, 3) — 31% slower: dequantizing costs time when the model already fits |
| Qwen2.5-1.5B | fp16 | 2.88 GiB | 15.61 | 30.1 (30.1–30.2, 3) — only a 0.1 GiB KV pool fits; 50 preemptions per run |
| Qwen2.5-1.5B | int8 | **1.44 GiB** | 15.70 | **97.4** (97.1–97.8, 6) — **3.23×** |

![INT8: memory, perplexity and throughput](plots/int8.png)

**One setting at a time** ([BENCHMARKING §14](docs/BENCHMARKING.md#14-one-setting-at-a-time-week-8)): the engine's
lead over naive HF grows with load — 0.89× with one request at a time (nothing to batch, so the scheduler is pure
overhead), 1.53× at 8, **2.08× at 64** — and the KV block size (8 / 16 / 32) makes no difference (within 0.2%).

![Throughput vs requests at once](plots/concurrency.png)

- **Exact.** fp32 logits are identical to Hugging Face (maximum difference 0) and greedy outputs match
  token for token. Tests check this chain from the model up to the full engine.
- **Traceable.** Every number comes from a JSON file in [`results/`](results/).
  [docs/BENCHMARKING.md](docs/BENCHMARKING.md) names each file, defines each metric and shows how to reproduce them.
  The charts are drawn from those files by `scripts/make_plots.py`, which lists every plotted value and its source
  file in [`plots/SOURCES.md`](plots/SOURCES.md).

### Limitations

- Few runs: offline comparisons are means of 3–10 runs; online numbers and most concurrency-sweep points are single runs.
- Results are sensitive to other programs: on a quiet machine every configuration varies by under 1%, but other
  programs on the laptop — even an idle server process — slowed the 0.5B engine by 5–25%. All 0.5B offline results
  above are from a clean re-run with no other Python process running
  ([BENCHMARKING §14.4](docs/BENCHMARKING.md#144-run-to-run-variation-05b)); the online results are from earlier sessions.
- With one request at a time the engine is 11% slower than HF: batching is where its advantage comes from.
- Prompts are random tokens: valid for speed, silent on answer quality.
- One GPU; the main comparisons use one model (Qwen2.5-0.5B), with Qwen2.5-1.5B only in the INT8 runs.
- The baseline is naive Hugging Face `generate()`, not an optimised server such as vLLM.

## How it works

```
requests → scheduler → pack the step → own Qwen2/Llama model over a paged KV pool → next token → repeat
```

- **Paged KV cache.** Each request's attention memory lives in 16-token blocks from one shared pool.
  A request gets blocks as it grows and returns them the moment it finishes.
- **Continuous batching.** The batch is rebuilt at every step: finished requests leave, waiting ones
  join immediately. Prompts and single decode tokens share one batch, with no padding.
- **Preemption.** If memory runs out, the newest request is paused, then recomputed later without
  losing any tokens.
- **Decode attention as batched matrix multiplies.** Query heads that share a key/value head are
  processed together as rows. Replacing the fused attention kernel this way cut a 32-request decode
  step from 57.5 ms to 40.5 ms.

Full design: [docs/DESIGN.md](docs/DESIGN.md).

## What the measurements showed

- **On a GTX 1650, fp16 matrix multiplication is about 4× slower than fp32**, even with the GPU at full
  clocks — it has no tensor cores. Switching to fp32 raised HF's throughput 2.0× (batch 8) and 3.0×
  (batch 32), and this engine's 2.9× (32 requests).
- **Qwen2.5-Instruct ships `repetition_penalty = 1.1`, and HF `generate()` applies it even with sampling
  off.** All comparisons force plain greedy decoding, otherwise the baseline would be doing different work.
- **Profile, don't guess.** The first optimisation, based on a guess, gained only 1–9%. Profiling then
  found the two changes that took the engine from 109.7 to 420.4 tokens/s.
- **Not every knob matters.** KV block size 8, 16 and 32 gave 419.9 / 419.4 / 419.2 tok/s — within 0.2% — so the
  default stays 16.
- **Measure on a quiet machine.** An idle server in another window cost the 0.5B engine 5%, and unrecorded background
  work up to 25%; the GPU's own clocks and temperature (now recorded with every run) explained almost none of it.
- **INT8 is for fitting, not for speed.** It made the 0.5B model 31% slower (each step converts the weights back to
  fp32) and the 1.5B model 3.23× faster than fp16 — because fp16 is slow on this GPU and left too little memory for
  the KV cache.

Each decision and its evidence: [docs/DECISIONS.md](docs/DECISIONS.md).

## Running it

**Development** (Mac or any machine; no GPU needed for the tests):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch && pip install -r requirements.txt
pytest -q
python scripts/verify_against_hf.py --dtype float32
```

**Benchmarks** (Windows with an NVIDIA GPU, PowerShell):
```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/check_env.py
python scripts/verify_against_hf.py --dtype float32
python -m benchmarks.baseline_hf --mode static --batch-size 32 --dtype float32
python -m benchmarks.engine_bench --max-num-seqs 32 --dtype float32
```
`--dtype auto` times a matrix multiply in fp16 and fp32 on your GPU and uses the faster one
(fp32 on a GTX 1650). The published results were run with `--dtype float32`.

**Streaming server** (after installing as above):
```bash
python -m server --dtype float32                       # serves on http://127.0.0.1:8000
curl -N http://127.0.0.1:8000/generate -H "Content-Type: application/json" \
     -d '{"prompt": "Explain paged attention in one sentence.", "chat": true, "max_tokens": 60}'
```
Tokens arrive as server-sent events; closing the connection cancels the request and frees its memory.
`GET /stats` shows running requests and free KV blocks. Under load on the GTX 1650 the server's median time to
first token is 0.130–0.143 s — between 5 ms less and 16 ms more than the engine in-process in the same session, with no
measurable throughput cost ([BENCHMARKING §12.2](docs/BENCHMARKING.md#122-same-session-comparison--the-overhead-is-small)).

## Repository layout

```
engine/        block_allocator.py · scheduler.py · paged.py · model.py · engine.py · quant.py (INT8)
server/        async_engine.py (engine thread) · app.py (FastAPI) · __main__.py (python -m server)
benchmarks/    baseline_hf.py · engine_bench.py · gpu_monitor.py (clocks, temperature during runs) · online_bench.py (requests over time) · server_load.py (HTTP load test) · common.py
scripts/       verify_against_hf.py · quant_eval.py · profile_step.py · gpu_microbench.py · summarize_results.py · make_plots.py · run_sweep.py · detok_bench.py · check_env.py · fix_hf_cache_links.py
tests/         145 tests, no GPU or download needed
results/       benchmark JSON files — the only source of reported numbers
plots/         charts drawn from results/ (make_plots.py) and SOURCES.md, the value-by-value source list
docs/          the documents below
```

## Documents

| Document | Contents |
|---|---|
| [PRD](docs/PRD.md) | The problem, goals, scope, requirements and success criteria |
| [Design](docs/DESIGN.md) | Architecture, one step in detail, memory budget, where the time goes |
| [Benchmarking](docs/BENCHMARKING.md) | Workload, metrics, every result with its file, reproduction steps, limitations |
| [Testing](docs/TESTING.md) | The chain of exactness checks and what each test proves |
| [Decisions](docs/DECISIONS.md) | Each design decision with its evidence |
| [Roadmap](docs/ROADMAP.md) | Plan, status and next steps |

## Status

Done (all 8 roadmap weeks): own model, paged KV cache, continuous-batching engine, benchmarks offline and with
requests arriving over time, profiling-driven optimisation, streaming HTTP server with a GPU load test, INT8
weight-only quantization with a perplexity check, one-setting-at-a-time comparisons, and charts drawn from the
result files.

Possible next steps: CUDA graphs for the small-batch decode step; a fused
int8 matmul kernel so INT8 stops costing speed; record GPU clocks and temperature with each run to explain the
0.5B variation.
