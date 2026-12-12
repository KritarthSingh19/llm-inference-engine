# Decision log

Each entry records one design decision: the situation, what was decided, the evidence, and what
follows from it. Files named in *Evidence* are in `results/` unless another folder is given.
Entries are never deleted; a decision that is replaced is marked *Superseded*.

## Index

| ID | Decision | Date | Status |
|---|---|---|---|
| [001](#adr-001--write-our-own-model-instead-of-using-hfs) | Write our own model instead of using HF's | 2026-12-10 | Accepted |
| [002](#adr-002--paged-kv-cache-with-16-token-blocks) | Paged KV cache with 16-token blocks | 2026-12-10 | Accepted |
| [003](#adr-003--scheduler-first-come-first-served-decode-first-preempt-the-newest-by-recompute) | Scheduler: first come first served, decode first, preempt the newest by recompute | 2026-12-10 | Accepted |
| [004](#adr-004--pack-each-step-into-one-batch-with-no-padding) | Pack each step into one batch with no padding | 2026-12-10 | Accepted |
| [005](#adr-005--force-plain-greedy-decoding-in-every-hf-call) | Force plain greedy decoding in every HF call | 2026-12-10 | Accepted |
| [006](#adr-006--benchmark-rules) | Benchmark rules | 2026-12-10 | Accepted |
| [007](#adr-007--attention-for-all-decode-requests-in-one-call-per-layer) | Attention for all decode requests in one call per layer | 2026-12-11 | Accepted (small gain) |
| [008](#adr-008--measure-before-optimising) | Measure before optimising | 2026-12-11 | Accepted |
| [009](#adr-009--use-fp32-not-fp16-on-the-gtx-1650) | Use fp32, not fp16, on the GTX 1650 | 2026-12-11 | Accepted — supersedes the original fp16 assumption |
| [010](#adr-010--decode-attention-as-grouped-batched-matmuls) | Decode attention as grouped batched matmuls | 2026-12-11 | Accepted |
| [011](#adr-011--two-machines-synced-through-github-models-on-a-shared-ssd) | Two machines synced through GitHub; models on a shared SSD | 2026-12-10 | Accepted |
| [012](#adr-012----dtype-auto-measures-the-gpu-instead-of-assuming) | `--dtype auto` measures the GPU instead of assuming | 2026-12-11 | Accepted |
| [013](#adr-013--online-benchmark-naive-hf-server-as-the-baseline-generous-ttft-for-hf) | Online benchmark: naive HF server as the baseline, generous TTFT for HF | 2026-12-11 | Accepted |
| [014](#adr-014--tie-every-result-to-the-exact-code-that-produced-it) | Tie every result to the exact code that produced it | 2026-12-11 | Accepted |
| [015](#adr-015--server-one-thread-owns-the-engine-requests-talk-to-it-through-queues) | Server: one thread owns the engine; requests talk to it through queues | 2026-12-11 | Accepted |
| [016](#adr-016--int8-weight-only-one-scale-per-output-row-compute-in-fp32) | INT8: weight-only, one scale per output row, compute in fp32 | 2026-12-11 | Accepted |

---

## ADR-001 — Write our own model instead of using HF's
**Context.** A paged KV cache and continuous batching need full control over where keys and values are
stored and which tokens attend to which. The Hugging Face model manages its cache internally.

**Decision.** Re-implement the Qwen2/Llama decoder (RMSNorm, rotary position embeddings, grouped-query
attention, SwiGLU MLP) in `engine/model.py` and load HF weights through a strict name-and-shape mapping.
Keep a simple contiguous-cache version as the reference to test against.

**Evidence.** On the real checkpoint in fp32, logits are identical to HF
(`correctness_vs_hf_20261211-034325.json`); `tests/test_model_equivalence.py`.

**Consequences.** Only Qwen2 and Llama are supported. Unsupported configurations raise an error instead
of producing wrong output.

## ADR-002 — Paged KV cache with 16-token blocks
**Context.** Reserving one buffer per request, sized for the longest possible answer, wastes memory
and leaves it fragmented.

**Decision.** Each layer gets one pool of slots, cut into 16-token blocks. Each request holds a list of
its blocks, gets a new one only when the last is full, and returns them all when it ends.

**Evidence.** `tests/test_paged_attention.py` — scattered blocks, identical results, no leaks;
paged = contiguous on the real model.

**Consequences.** Attention must collect keys and values through each request's block list.
Block sizes 8, 16 and 32 were compared in week 8: no difference measurable above run-to-run noise
(clean re-run: 419.9 / 419.4 / 419.2 tok/s, within 0.2%; BENCHMARKING §14.1), so 16 stays.

## ADR-003 — Scheduler: first come first served, decode first, preempt the newest by recompute
**Context.** When the KV pool fills up, some request has to give its memory back. Two options: copy its
keys and values to CPU memory and bring them back later, or drop them and recompute them.

**Decision.** Recompute. Free the newest running request's blocks, put it at the front of the queue, and
when it is readmitted, prefill its prompt together with the tokens it already generated. Also: running
requests decode before new ones are admitted; admission is strictly first come first served; nothing is
admitted in a step that preempted; requests that can never fit are aborted.

**Evidence.** `tests/test_scheduler.py`; `tests/test_engine.py::test_tiny_pool_preempts_and_stays_exact`.

**Consequences.** Simple and exact, but recomputing costs prefill time. The only benchmark runs that preempted are
Qwen2.5-1.5B in fp16, where just a 0.1 GiB pool fits: 50 preemptions and 7,457 recomputed tokens per run, every run
still finishing all 8,698 output tokens (`engine_20261212-155508.json` and its two repeats). How much of that
configuration's slowness is recomputation, rather than slow fp16 arithmetic, has not been separated.

## ADR-004 — Pack each step into one batch with no padding
**Context.** Continuous batching mixes prompts (many tokens each) and decodes (one token each) in the same step.

**Decision.** Concatenate the new tokens of all requests into a single sequence, with a small table saying
where each request's tokens are. Compute vocabulary logits only for each request's last token.

**Evidence.** `test_prefill_and_decode_share_one_step` and `test_last_only_matches_full_logits`;
`wasted_fraction = 0` in every engine result.

**Consequences.** No compute is spent on padding. Prompt attention is still computed one request at a time.

## ADR-005 — Force plain greedy decoding in every HF call
**Context.** The first real-model check showed different generated text from HF even though the logits
matched exactly. The cause: Qwen2.5-Instruct's `generation_config.json` sets `repetition_penalty = 1.1`,
and HF `generate()` applies it even when sampling is off.

**Decision.** `force_plain_greedy()` replaces the checkpoint's generation settings with library defaults
and raises an error if any penalty or sampling remains. Every HF result records the value it replaced.

**Evidence.** Every `baseline_hf_*.json` records `replaced_checkpoint_repetition_penalty: 1.1` and
`repetition_penalty: 1.0`. After the fix, greedy outputs matched HF.

**Consequences.** HF and the engine now do exactly the same work. Without this the comparison would have been unfair.

## ADR-006 — Benchmark rules
**Decision.**
- Numbers come only from the GTX 1650 laptop; Mac runs are labelled `dev_only` and kept out of git.
- All systems run the same seeded workload; end-of-sequence tokens are ignored so token counts are exact.
- Comparisons use the same dtype and the same maximum number of concurrent requests.
- Every result records environment, configuration, decoding settings and git commit.

**Evidence.** `useful_output_tokens = 8698` in every comparable run.

**Consequences.** Every claim can be traced to a file. The workload's limits (offline only, one run each,
random prompts) are listed in [BENCHMARKING.md §9](BENCHMARKING.md#9-limitations).

## ADR-007 — Attention for all decode requests in one call per layer
**Context.** Engine steps took about 99 ms with 8 requests and 210 ms with 32. The guess was that the
Python loop calling attention once per request per layer was the main cost.

**Decision.** Compute attention for all decode requests in one padded call per layer, and build the step's
metadata on the CPU so it reaches the GPU in a few copies.

**Evidence.** fp16, 32 requests: 100.93 → 109.67 tok/s (`engine_20261211-023729.json` →
`engine_20261211-025920.json`); 8 requests: 71.87 → 72.77 tok/s. Outputs stayed exact.

**Consequences.** Only +1% and +9%. **The guess was mostly wrong**, which led directly to ADR-008.
The change was kept because it is exact and it made ADR-010 easy.

## ADR-008 — Measure before optimising
**Context.** ADR-007's small gain showed that guessing where the time went was not working.

**Decision.** Add `scripts/profile_step.py` (time per phase of a step, GPU time from CUDA events, kernel
counts, operations ranked by GPU time) and `scripts/gpu_microbench.py` (bare matrix multiplies and memory
bandwidth). Change only what the measurements point at.

**Evidence.** In fp16 with 32 requests, the GPU was busy for practically the whole step, CPU bookkeeping took
about 1.4 ms, and each matrix multiply took around 1 ms (`profile_step_b32_20261211-030721.json`).

**Consequences.** Led to ADR-009 and ADR-010, which together raised throughput from 109.67 to 420.39 tok/s.

## ADR-009 — Use fp32, not fp16, on the GTX 1650
**Context.** The project brief assumed fp16 ("fp16 yes, bf16 no" for Turing). The profile showed matrix
multiplies running far below what the GPU should manage.

**Decision.** Run every GTX 1650 benchmark in fp32, and re-run the HF baseline in fp32 so comparisons stay fair.

**Evidence.** `gpu_microbench_20261211-031553.json`: the GPU ran at full clocks (P0, 1785 MHz core,
6000 MHz memory) and copied memory at 173 GB/s, yet fp16 matrix multiplies were about 4× slower than fp32
in every shape (4096³: 0.34 vs 1.62 TFLOP/s). The engine at 32 requests went from 109.67 to 320.66 tok/s;
HF static at batch 32 from 78.66 to 239.23 tok/s.

**Consequences.** Weights double to about 2 GB. Qwen2.5-1.5B (~6 GB in fp32) no longer fits, so INT8 becomes
a way to *fit* a bigger model rather than a speed-up. `--dtype auto` picked fp16 at the time; fixed in ADR-012.

**Supersedes** the fp16 assumption in the original brief — right about what the GPU supports, wrong about what is fast.

## ADR-010 — Decode attention as grouped batched matmuls
**Context.** In fp32 with 32 requests a step took 57.5 ms, of which the fused attention kernel
(`fmha_cutlassF_f32_aligned_64x64`) took 21.3 ms — 0.89 ms per layer for a single query token per head.
Reading that layer's keys and values should take about 0.1 ms (an estimate from the bytes involved).
The kernel processes queries in tiles of 64, so with one query token it does almost all of its work for nothing.

**Decision.** For decode, treat the query heads that share a KV head (7 for Qwen2.5-0.5B) as 7 rows and compute
attention with two batched matrix multiplies, with the softmax in fp32. Prompts keep using the fused kernel,
which suits long inputs.

**Evidence.** Decode attention kernels: 21.3 → 1.4 ms per step; whole step 57.5 → 40.5 ms
(`profile_step_b32_20261211-033552.json` → `profile_step_b32_20261211-034343.json`). Engine at 32 requests:
320.66 → 420.39 tok/s (`engine_20261211-034600.json`). Still exact (`correctness_vs_hf_20261211-034325.json`).

**Consequences.** Weight matrix multiplies are now 74% of GPU time; copying keys and values into matmul layout
costs about 2.7 ms per step; CPU work per step now roughly equals GPU time, so the next limit is the CPU
(CUDA graphs).

## ADR-011 — Two machines synced through GitHub; models on a shared SSD
**Context.** Code is written on the Mac; numbers must come from the Windows laptop.

**Decision.** A public GitHub repository is the single source. The laptop commits `results/`; the Mac commits
code and documents; whichever pushes second runs `git pull --rebase` first. The Hugging Face model cache lives
on the external SSD's exFAT volume `SHARED`, selected with the `HF_HOME` environment variable on both machines.

**Evidence and lesson.** On exFAT, macOS stores links as small "XSym" text files, which Windows reads as plain
text — transformers then failed with "config.json is not a valid JSON file". `scripts/fix_hf_cache_links.py`
converts them into real files; new models are downloaded on Windows. Always eject the SSD before unplugging it.

**Consequences.** Every result names the commit it was produced from, and both machines run the same code.

## ADR-012 — `--dtype auto` measures the GPU instead of assuming
**Context.** `--dtype auto` chose fp16 on any CUDA GPU. On the GTX 1650 that is the slow choice
(ADR-009), so forgetting `--dtype float32` silently produced a ~3× slower run. Whether fp16 is faster
depends on the GPU (tensor cores), not only on whether fp16 is supported, so a rule based on compute
capability would be another guess.

**Decision.** On CUDA, `auto` times a 2048 × 2048 matrix multiply in fp16 and fp32 (after warm-up, with
CUDA events), uses the faster dtype and prints both times. CPU stays fp32; Apple MPS stays fp16 (development only).

**Evidence.** The same measurement as `gpu_microbench_20261211-031553.json`, in miniature; it adds well
under a second to start-up.

**Consequences.** `auto` picks fp32 on the GTX 1650 and fp16 on GPUs where fp16 is faster. The published
results were run with an explicit `--dtype float32` and are unaffected.

## ADR-013 — Online benchmark: naive HF server as the baseline, generous TTFT for HF
**Context.** The headline benchmark is offline. Claims about serving latency need requests arriving over
time, and a fair definition of what the HF side does with them.

**Decision.** Arrivals follow a seeded Poisson process over the same 64 requests. The HF side is a naive
server: when the GPU is free, take up to N waiting requests in arrival order and run `generate()` until
the longest is done — `generate()` cannot stream a batch, so this is what a simple server built on it does.
HF's time-to-first-token is taken when the batch's first token is computed on the GPU, not when results
are returned. The serving loops live in `benchmarks/online.py`, free of PyTorch, and take a clock object
so they can be tested with a fake clock.

**Evidence.** `tests/test_online.py` (5 tests).

**Consequences.** The TTFT comparison favours HF, so any engine advantage is conservative. First results
(one run per rate): engine median TTFT 0.109–0.125 s vs 4.971–12.285 s for the naive HF server
(`online_*_20261211-145*.json`; BENCHMARKING §10.1).

## ADR-014 — Tie every result to the exact code that produced it
**Context.** Two problems surfaced while building the results summariser. `git_commit()` counted untracked
files, so `-dirty` appeared on results produced from committed code. And a first version of the summariser
grouped engine runs from before and after the attention rewrite as "repeats", turning a code improvement
into fake run-to-run spread (320.7–420.4 tok/s).

**Decision.** `git_commit()` ignores untracked files (`--untracked-files=no`), so `-dirty` now means the
tracked code had uncommitted changes. It also catches only the errors git can raise (git missing,
timeout) instead of every exception. `scripts/summarize_results.py` groups runs only when configuration **and** commit match
(a `-dirty` suffix is treated as the same commit).

**Evidence.** `tests/test_summarize_results.py`; on the existing results the summariser shows engine runs
at commits `b1d6984` (320.7 tok/s) and `1421b23` (420.4 tok/s) as separate rows.

**Consequences.** Repeated runs must be made at one commit to be grouped. Results produced before this change
may carry a misleading `-dirty`; this is noted in [BENCHMARKING.md §9](BENCHMARKING.md#9-limitations).

## ADR-015 — Server: one thread owns the engine; requests talk to it through queues
**Context.** The HTTP server must serve many clients at once with the engine's continuous batching. But
`LLMEngine` is not thread-safe, and each `step()` blocks while the GPU works — calling it from async request
handlers would either corrupt its state or block every other request.

**Decision.** `AsyncEngine` gives the engine to one background thread, the only code that touches it. Request
handlers send "add" and "abort" commands through a thread-safe queue; after every step the thread passes each
request its new tokens through that request's own `asyncio.Queue` (`loop.call_soon_threadsafe`). Streaming uses
server-sent events. A streaming response's generator cancels its request in a `finally` block, so a client that
disconnects frees its KV blocks straight away. If the engine thread fails, waiting clients receive an error,
`/health` returns 503 and the exception is re-raised rather than hidden.

**Evidence.** `tests/test_server.py` (18 runs, including a client disconnecting mid-stream and a simulated engine
failure) and `tests/test_server_model.py` (exact outputs over HTTP with the real engine).

**Consequences.** All batching decisions stay in the engine, so the server inherits continuous batching and
preemption unchanged. While writing it, two problems were caught: cancelling an already-finished request used to
mark it aborted (fixed in the scheduler), and `/health` briefly reported "ok" after an engine failure because the
error reached clients before the thread had exited (now it also checks for a recorded failure). A non-streaming
request whose client disconnects still runs to completion.

**Measured cost.** A first comparison against in-process runs from an earlier session suggested +15–33 ms to the
median time to first token and 6.4–13.0% lower throughput (BENCHMARKING §12.1). Re-measured in one session
(§12.2): **−5 to +16 ms** to the median time to first token and **no measurable throughput cost** (within 0.6% at
rates 2–4). Most of the first figure was session-to-session variation. The suspected cause — the detokenizer
re-decoding the whole output per token — cost at most 0.075 ms per token and was replaced by a windowed decode.

## ADR-016 — INT8: weight-only, one scale per output row, compute in fp32
**Context.** Qwen2.5-1.5B does not fit in fp32 on the 4 GB GPU and only barely in fp16, which is the slow path on
Turing (ADR-009). There is no int8 matmul kernel to use from plain PyTorch on this GPU without custom code.

**Decision.** Store the seven projections per layer, the embedding table and `lm_head` as int8 with one fp32
scale per output row (symmetric, `max|row| / 127`). Each forward converts the int8 weights to the compute dtype
(fp32), multiplies, and applies the scale to the output. Activations and the KV cache stay in the compute dtype.
When embeddings are tied, the embedding and `lm_head` share one int8 table, and `lm_head` converts it 16,384 rows
at a time. Loading reads the checkpoint in bfloat16 on the CPU, quantizes layer by layer, and copies only the int8
model to the GPU.

**Alternatives.** Per-tensor scales (simpler, but one large weight wastes the range of a whole matrix); int8
activations too (needs calibration and int8 kernels); bitsandbytes `Linear8bitLt` (an outside library whose
mixed-precision path is slow on small batches and would hide the method this project is meant to show); fp16
compute (slower on this GPU).

**Evidence.** `tests/test_quant.py`: per-weight error within half a step; logits within cosine 0.99 of fp32 on
tiny models; batching still exact with an int8 model. On the GTX 1650 (BENCHMARKING §13): Qwen2.5-1.5B weights
2.875 → 1.441 GiB, perplexity 15.61 → 15.70, throughput 30.1 → 97.4 tok/s against fp16 (3.23×); Qwen2.5-0.5B weights
1.840 → 0.462 GiB, perplexity 23.27 → 23.16, throughput 419.4 → 289.0 tok/s against fp32 (clean re-run at commit
`0da824e`, 10 and 3 runs, BENCHMARKING §14.3).

**Consequences.** It makes Qwen2.5-0.5B 31% *slower* than fp32, as expected, because each step reads the int8 weights and
writes and reads an fp32 copy; the point is fitting the 1.5B model. A fused int8 kernel would remove that cost and
is out of scope. Quality is reported as perplexity, not assumed.
