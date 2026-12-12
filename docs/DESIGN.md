# Design — llm-inference-engine

How the engine works, as of 2026-12-12 (code at `97bb351`: engine, HTTP server and INT8 weights).
*Why* each choice was made, with evidence, is in [DECISIONS.md](DECISIONS.md).

## 0. Terms used in this document

| Term | Meaning |
|---|---|
| **Prefill** | Running a request's whole prompt through the model once, to produce its first output token. |
| **Decode** | Producing one more token for a request that is already running. Most steps are decode steps. |
| **KV cache** | For every token already processed, each layer keeps its attention *keys* and *values* so they are not recomputed. Decoding reads it; it grows by one token per step. |
| **Block** | A fixed-size chunk of KV cache holding 16 tokens (`block_size`). |
| **Block table** | The ordered list of block ids belonging to one request. |
| **Continuous batching** | Rebuilding the batch at every step: finished requests leave, waiting ones join. |
| **Preemption** | Taking a running request's memory back when the pool is full; here it is later *recomputed*. |
| **GQA** | Grouped-query attention: several query heads share one key/value head (Qwen2.5-0.5B: 14 query heads, 2 KV heads, so 7 share each). |
| **Step** | One call to `LLMEngine.step()`: one scheduling decision and one model forward pass. |
| **Concurrency** | The maximum number of requests running at the same time (`max_num_seqs`; for HF static, the batch size). |

## 1. Overview

```
  add_request ─►  waiting queue
                       │
          ┌────────────▼─────────────┐   reserves / frees blocks   ┌────────────────┐
  step ─► │ Scheduler.schedule()     │◄───────────────────────────►│ BlockAllocator │
          │ who decodes, who prefills│                             └────────────────┘
          └────────────┬─────────────┘                                     │ block ids
                       ▼                                                   ▼
          ┌──────────────────────────┐   reads / writes K,V   ┌───────────────────────┐
          │ build_batch()            │ ─────────────────────► │ PagedKVPool           │
          │ pack all new tokens,     │                        │ one K and V tensor    │
          │ no padding               │                        │ per layer             │
          └────────────┬─────────────┘                        └───────────▲───────────┘
                       ▼                                                  │
          ┌──────────────────────────┐                                    │
          │ Transformer.forward_paged├────────────────────────────────────┘
          └────────────┬─────────────┘
                       ▼
               argmax (greedy) ──► Scheduler.append_token ──► finished requests free their blocks
```

Each step does exactly **one** forward pass, for every scheduled request together, and gives
each of them **one** new token.

## 2. Code map

| File | Contents |
|---|---|
| `engine/block_allocator.py` | `BlockAllocator` hands out block ids `0 … num_blocks−1` from a free list and keeps a reference count per block. `BlockTable` is one request's list of blocks and maps a token position to a slot. |
| `engine/scheduler.py` | `Sequence` (one request: prompt, outputs, status, block table) and `Scheduler` (the batching policy). Plain Python, no PyTorch. |
| `engine/paged.py` | `PagedKVPool` (the K/V tensors), `build_batch` (packs one step), `PagedBatch` and `SeqSlice` (what each step needs to know). |
| `engine/model.py` | The model: Qwen2/Llama layers, a contiguous-cache path used as reference, the paged path used by the engine, and HF weight loading. |
| `engine/engine.py` | `LLMEngine`: the loop joining scheduler, pool and model. |
| `engine/quant.py` | INT8 weight-only quantization: `Int8Linear`, `Int8Embedding`, `Int8LMHead`, `quantize_model`, `weight_bytes`. |
| `server/` | `async_engine.py` (one background thread owns the engine), `app.py` (FastAPI: `/generate`, `/health`, `/stats`), `__main__.py` (`python -m server`). |
| `benchmarks/` | `baseline_hf.py` (HF `generate()`), `engine_bench.py` (this engine), `common.py` (shared workload, metrics, JSON output), `online.py` + `online_bench.py` (requests arriving over time), `server_load.py` (load test over HTTP), `gpu_monitor.py` (GPU clocks, temperature and throttling during a run). |
| `scripts/` | `verify_against_hf.py` (real-model correctness), `quant_eval.py` (memory and perplexity), `profile_step.py`, `gpu_microbench.py`, `summarize_results.py`, `make_plots.py` (charts from `results/`), `run_sweep.py` (week-8 comparison runs), `detok_bench.py` (streaming-decode cost), `check_env.py`, `fix_hf_cache_links.py`. |

## 3. Using the engine

```python
import torch
from engine.model import load_pretrained
from engine.engine import LLMEngine

model = load_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch.float32, "cuda")
engine = LLMEngine(model, num_blocks=1365, block_size=16,
                   max_num_seqs=32, max_num_batched_tokens=2048)

# Offline: submit everything, run to completion, get token ids back in order.
outputs = engine.generate([prompt_ids_a, prompt_ids_b], max_new_tokens=[64, 128])

# Step by step (what the benchmarks and the server do):
seq = engine.add_request(prompt_ids_c, max_new_tokens=32)
while engine.has_unfinished():
    for finished in engine.step():
        print(finished.seq_id, finished.output_token_ids)

engine.abort(seq)   # cancel: frees its blocks at once; no effect if it already finished
```

Prompts are lists of token ids; tokenizing is the caller's job.

## 4. Lifecycle of a request

```
            admitted (prefill)              EOS or max_new_tokens reached
  WAITING ───────────────────► RUNNING ─────────────────────────────────► FINISHED
     ▲                           │  │
     └──── preempted ────────────┘  └─── abort() ──► ABORTED   (abort() on a finished request: no change)
           (blocks freed,
            back to the FRONT of the queue)

  WAITING ── can never fit (longer than the pool or the token budget) ──► ABORTED
```

A preempted request keeps every token it has generated. When it is admitted again, its prompt
**and** those tokens are prefilled together, which rebuilds its KV cache exactly.

## 5. Paged KV cache

**Storage.** Each layer has one pool of token slots, for keys and for values:

```
pool.k[layer] : [num_blocks × block_size, num_kv_heads, head_dim]        (pool.v identical)
```

**Addressing.** Token position `p` of a request lives in slot

```
slot(p) = blocks[p // block_size] × block_size + p % block_size
```

*Example:* with `block_size = 16` and block table `[7, 2]`, position 3 is slot 7×16 + 3 = 115 and
position 20 is slot 2×16 + 4 = 36. A request's tokens can sit anywhere in the pool, in any order.

**Growth and release.** A request gets a new block only when its last one is full
(`BlockTable.ensure_capacity`, which either reserves every block it needs or none). All its blocks
return to the pool the moment it finishes, is preempted or is aborted. At most `block_size − 1`
slots per request are unused.

**Block size.** 16 tokens by default. The week-8 comparison of 8, 16 and 32 found no difference measurable above
run-to-run noise (BENCHMARKING §14.1), so the default stays.

**Reference counts.** The allocator counts owners per block so that blocks could later be shared
between requests with a common prompt prefix. Nothing shares blocks today.

**Sizing for Qwen2.5-0.5B.** 24 layers × 2 KV heads × 64 values per head × 2 (keys and values)
= 12,288 bytes per token in fp16, 24,576 in fp32. The benchmark's default 0.5 GiB pool with
16-token blocks holds 1,365 blocks (21,840 tokens) in fp32. The heaviest benchmark run needs at
most 32 requests × 384 tokens = 12,288 tokens at once, so it never preempts.

## 6. Scheduling policy (`Scheduler.schedule`)

Each step starts with a token budget of `max_num_batched_tokens` (default 2048). A decode costs
1 token; a prefill costs the request's full length.

1. **Decode first, oldest request first.** Each running request gets a decode token if a KV slot
   can be reserved for it. If the pool is full, the **newest** running request is preempted —
   possibly the one being considered — and the scheduler tries again. Older requests therefore
   always make progress.
2. **Then admit waiting requests in arrival order,** while there is room in the batch
   (`max_num_seqs`, default 32 in the benchmark), token budget and KV space. If the request at the
   front does not fit, admission stops: a smaller request behind it may not overtake it.
3. **No admission in a step that preempted.** Memory is tight; admitting would just cause more preemption.
4. **Abort** a waiting request that could never fit — longer than the token budget or than the whole pool.

**Which KV slots a step writes.** A request with `num_tokens` tokens writes positions
`0 … num_tokens−1` on prefill, or only position `num_tokens−1` on decode. Either way it needs
capacity for `num_tokens` tokens. The token produced by the step is appended afterwards.

## 7. One engine step (`LLMEngine.step`)

1. `schedule()` returns this step's prefill list, decode list, and any preempted or aborted requests.
2. Each scheduled request contributes its new tokens: the whole sequence for a prefill
   (`all_token_ids`, starting at position 0), or just its last token for a decode
   (starting at position `num_tokens − 1`).
3. `build_batch` concatenates them into **one stream of N tokens with no padding** and prepares
   everything attention needs (§8). It builds this on the CPU and copies it to the GPU in a few transfers.
4. `forward_paged(..., last_only=True)` computes vocabulary logits only for each request's last new
   token. The vocabulary has 151,936 entries, so skipping the other positions saves a lot of memory
   on long prompts.
5. `argmax` picks one token per request; `append_token` records it. Requests that produced EOS or
   reached `max_new_tokens` finish and free their blocks immediately, so a waiting request can start
   in the very next step.

## 8. The model (`engine/model.py`)

```
token ids → embedding → [ RMSNorm → attention (RoPE, GQA) → + residual
                          → RMSNorm → SwiGLU MLP → + residual ] × 24 layers → RMSNorm → lm_head → logits
```

- **RMSNorm** computes its variance in fp32, because squaring fp16 activations can overflow.
- **Qwen2 vs Llama.** Qwen2 has biases on the q/k/v projections and shares the embedding matrix with
  `lm_head`; Llama has neither. `ModelConfig.from_hf` reads this from the checkpoint's config.
- **Weight loading** maps HF parameter names one to one and stops on any missing, unexpected or
  mis-shaped tensor. The model's structure is built on PyTorch's `meta` device (no memory) and then
  *adopts* the checkpoint's tensors (`load_state_dict(assign=True)`) instead of copying them, so loading
  never holds two full copies of the weights. `load_pretrained` prepares everything on the CPU, so the
  GPU only ever receives the final weights — already quantized when `quant="int8"` (§12).

### Paged attention (`Attention.forward_paged`)

For each layer:

1. Project the packed tokens to queries, keys and values, and apply RoPE using each token's own position.
2. **Write** every new token's key and value into its slot in the pool.
3. **Decode requests — all at once.** `build_batch` provides a matrix of slots padded to the longest
   context in the step (`decode_slots`, shape `[B, max_ctx]`) and a mask that hides the padding
   (`decode_mask`). Padding points at block 0 and is never attended to. The 7 query heads that share a
   KV head are treated as 7 rows, so attention becomes two batched matrix multiplies:
   ```
   q : [B, 2, 7, 64]    K : [B, 2, 64, ctx]    V : [B, 2, ctx, 64]       (Qwen2.5-0.5B shapes)
   scores = (q @ K) / √64  →  masked  →  softmax in fp32  →  @ V  →  [B, 2, 7, 64]
   ```
4. **Prefill requests — one at a time** (usually only a few per step). Gather the request's keys and
   values through its block table and call PyTorch's `scaled_dot_product_attention` with a causal mask.

The **contiguous path** (`Attention.forward` with `ContiguousKVCache`) keeps one rectangular buffer per
batch. The engine never uses it; it is the simple reference the tests compare the paged path against.

## 9. Memory on the GTX 1650 (fp32, Qwen2.5-0.5B, 32 concurrent)

| Item | Size | Source |
|---|---|---|
| Free VRAM before loading | 3.22 of 4.00 GiB | `scripts/check_env.py` console output (not saved as a file) |
| Model weights | 1.84 GiB | `results/baseline_hf_static_20261211-032025.json` → `memory.weights_gib` |
| Engine KV pool | 0.50 GiB | `results/engine_20261211-034600.json` → `memory.kv_pool_gib` |
| Engine peak allocated | 2.48 GiB | same file → `memory.peak_allocated_gib` |

Qwen2.5-1.5B needs about 6 GB of weights in fp32 and does not fit. In fp16 (2.875 GiB) it fits only with a
0.1 GiB KV pool (peak 3.11 GiB, `results/engine_20261212-155508.json`); with INT8 weights (§12) it takes 1.441 GiB
and runs with the full 0.5 GiB pool (peak 2.25 GiB, `results/engine_20261211-221424.json`).

## 10. Where the time goes

Measured with `scripts/profile_step.py`: 32 requests running, fp32, decode-only steps after warm-up,
median of 40 steps; GPU kernel times per step from the PyTorch profiler.

| | Before the attention rewrite | After |
|---|---|---|
| Step time | 57.5 ms | **40.5 ms** |
| Weight matmuls without bias — o_proj, MLP, `lm_head` (`aten::mm`) | 27.1 ms | 27.1 ms |
| Weight matmuls with bias — q/k/v projections (`aten::addmm`) | 1.5 ms | 1.5 ms |
| Decode attention kernels | 21.3 ms (fused attention kernel) | 1.4 ms (batched matmuls) |
| K/V gather from the pool | 1.8 ms | 1.8 ms |
| K/V layout copies for the matmuls | – | 2.7 ms |
| Scheduling + batch building + sampling (CPU) | 1.0 ms | 0.9 ms |
| File | `profile_step_b32_20261211-033552.json` | `profile_step_b32_20261211-034343.json` |

In both, the GPU is busy for practically the whole forward pass. After the rewrite, weight matmuls are
74% of GPU time. On the CPU side, PyTorch issues about 1,191 GPU kernels per step; under the profiler
that costs ~16 ms of CPU time per step just to launch them and ~45 ms of CPU time per step in total,
which is now about as long as the GPU's own work. That is why CUDA graphs (launching a whole recorded
step at once) are the next speed lever.

## 11. HTTP server (`server/`)

```
 HTTP clients ──► FastAPI handlers (asyncio event loop)
                     │  submit / abort                ▲  ("token", id) … ("done", reason)
                     ▼                                │  per-request asyncio.Queue
               thread-safe command queue              │  via loop.call_soon_threadsafe
                     │                                │
                     ▼                                │
               engine thread:  drain commands → LLMEngine.step() → publish new tokens
```

- **One thread owns the engine.** `LLMEngine` is not thread-safe and `step()` blocks while the GPU works,
  so `AsyncEngine` runs it in a single background thread. HTTP handlers never touch it directly: they send
  "add" and "abort" commands through a thread-safe queue, and after every step the thread hands each request
  its new tokens through that request's own `asyncio.Queue`. When nothing is running, the thread waits on the
  command queue instead of spinning.
- **`POST /generate`** takes a text `prompt` (optionally wrapped in the model's chat template with `chat: true`)
  or `prompt_token_ids`, plus `max_tokens`, `stream` and `ignore_eos`. With `stream: true` (the default) the
  response is server-sent events: one `{"token_id", "text"}` event per token, then
  `{"done": true, "finish_reason", "output_tokens", "text"}`, or `{"error"}` if the request failed.
  With `stream: false` it returns one JSON object with the text, token ids, finish reason and token counts.
- **Finish reasons:** `stop` (end-of-sequence token), `length` (`max_tokens` reached), `cancelled`.
- **Cancel on disconnect.** If a streaming client disconnects, its response generator is closed; its
  `finally` block sends an abort, and the engine frees the request's KV blocks at the next command drain.
- **Streaming text.** `IncrementalDetokenizer` decodes only a short window of recent tokens per call and emits the
  difference (the TGI/vLLM scheme: one token of already-emitted context, so tokenizers that treat a sequence's first
  token specially decode it as in a full decode). Until 2026-12-12 it re-decoded the whole output for every token —
  O(n²) work per request on the event loop, though at most 0.075 ms per token at these output lengths
  (BENCHMARKING §12.2). A piece ending in an incomplete character (U+FFFD) is held back until
  the next token completes it, so the streamed pieces always join up to the final text.
- **Failures are not hidden.** If the engine thread raises, every waiting request gets an `error` event,
  `/health` returns 503 and new submissions are refused; the exception is re-raised in the thread.
- **`GET /stats`** reports running and waiting requests, free and total KV blocks, steps, preemptions, and the
  model, dtype, vocabulary size, environment and git commit.

Start it with `python -m server --dtype float32` (binds to 127.0.0.1:8000 by default).

## 12. INT8 weights (`engine/quant.py`)

**Why.** Qwen2.5-1.5B has 1.54 billion parameters: about 6.2 GB in fp32 and 3.1 GB in fp16, against about
3.2 GiB of free VRAM — and fp16 is the slow path on this GPU (§10, ADR-009). With int8 weights the whole model
is about 1.5 GB. The aim is to *fit* the bigger model; speed is measured, not assumed.

**Scheme — symmetric, one scale per output row.**
```
scale[j] = max_i |W[j, i]| / 127        q[j, i] = round(W[j, i] / scale[j])  in [-127, 127]
W[j, i] ≈ q[j, i] × scale[j]            error per weight ≤ scale[j] / 2
```
Because each scale belongs to one output row, it can be applied after the matrix multiply:
`y[j] = scale[j] × (x · q[j, :])`. `Int8Linear` therefore converts its int8 weights to the compute dtype,
multiplies, and scales the (small) output — the weights are never scaled element by element.

| Part | How it is stored and used |
|---|---|
| q, k, v, o projections; MLP gate, up, down | `Int8Linear`: int8 weight, fp32 scale per output row; biases stay in the compute dtype |
| Embedding table | `Int8Embedding`: int8 rows, one scale per token; a lookup converts only the rows used |
| Output projection (`lm_head`) | `Int8LMHead`: reads the same int8 table when embeddings are tied (Qwen2.5), converting 16,384 vocabulary rows at a time — the full 151,936 × 1,536 table at once would need ~0.93 GB of temporary fp32 memory |
| RMSNorm weights | unchanged, in the compute dtype |
| Activations, KV cache, arithmetic | the compute dtype (fp32 on the GTX 1650) |

**Loading** (`load_pretrained(..., quant="int8")`): the checkpoint is read on the CPU in bfloat16 — Qwen2.5's own
storage format, so nothing is rounded, at half the memory of fp32 — then quantized layer by layer, in chunks of
8,192 rows, releasing each float layer as it is replaced. Only the int8 model is copied to the GPU.

**Cost.** Each step converts every int8 weight to fp32 before multiplying, so it moves more memory than fp32
weights would (one byte read and four written per weight for the conversion, then four read by the matmul).
Measured (BENCHMARKING §13–14, three or more runs each on a quiet machine): Qwen2.5-0.5B with int8 weights is 31%
slower than fp32 (289.0 vs 419.4 tok/s), while Qwen2.5-1.5B with int8 weights is 3.23× faster than fp16 (97.4 vs
30.1 tok/s) with half the weight memory and +0.5% perplexity. INT8 here is for fitting the bigger model, not for speeding up the small one.

**Not exact by design.** Unlike every other part of the engine, a quantized model's logits differ from the
original. Quality is measured as perplexity on WikiText-2. What stays exact is batching: the engine with an int8
model gives the same tokens as that int8 model decoding each request alone (tests).

## 13. Known limitations

- Greedy decoding only (also in the server).
- INT8 is weight-only and converts weights to fp32 every step; there is no fused int8 kernel.
- The server serves one model on one GPU, with no authentication or rate limiting: keep it on 127.0.0.1.
- A non-streaming request whose client disconnects still runs to completion.
- Measured in one session, the HTTP layer adds −5 to +16 ms to the median time to first token and no measurable
  throughput cost (BENCHMARKING §12.2).
- Prefill attention loops over prefill requests in Python.
- Decode keys and values are gathered into a padded tensor in every layer and then copied into
  matmul layout (~2.7 ms per step at 32 requests).
- No CUDA graphs: ~1,191 kernel launches per decode step.
- Qwen2 and Llama only; no rope scaling, no sliding-window attention.
