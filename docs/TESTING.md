# Testing

A faster engine is worthless if it changes the answers. The tests prove the engine produces
**exactly** what Hugging Face produces, through a chain of equalities:

```
  HF model  ══  own model,        ══  own model,      ══  engine
                contiguous cache       paged cache          (continuous batching)
     [1]                [2]                 [3]                  [4]
```

Each link is tested separately, so a failure points to one component.

## 1. Running the tests

```bash
pytest -q          # inside the project's virtual environment
```

There are **148 test runs**. All 120 pass on the Mac at `1741458` (about 4 seconds); the last run on the Windows
laptop was the 108 of week 6, all passing at `3bc7b05` (about 9.5 seconds). Week 8 added 12 tests (result
grouping, charts, sweep runner) that need no GPU, and the windowed detokenizer added 16 in `test_detokenizer.py`,
of which one is skipped by design (the split-character test does not apply to the SentencePiece-style tokenizer,
which never splits a character). At `45234f0`: 135 passed, 1 skipped on the Mac and on Windows. One more chart test was added after, and 8 GPU-monitor tests (`test_gpu_monitor.py`).

History: 94 at `1303c65` on both machines (that commit fixed the one Windows-only failure: the load client could
send a request a few milliseconds early because asyncio's timer on Windows ticks only every ~15 ms — `wait_until`
in `benchmarks/server_load.py`); week 6 added 14 (13 in `test_quant.py`, 1 in `test_summarize_results.py`).

Tests that need PyTorch use `pytest.importorskip`, so a machine without it skips them instead of failing.

**Tiny models.** The model tests build small randomly initialised Qwen2 and Llama models
(vocabulary 97, hidden size 64, 2 layers, 4 query heads, 2 KV heads) in fp32 on the CPU, so they need
no download and no GPU. Their biases and normalisation weights are nudged away from the default
values, so those parts of the code are genuinely exercised rather than multiplied by 1 or added as 0.

| File | Test functions | Test runs | Needs PyTorch |
|---|---|---|---|
| `test_block_allocator.py` | 6 (one runs 5 cases) | 10 | no |
| `test_scheduler.py` | 12 | 12 | no |
| `test_model_equivalence.py` | 5 (4 run on both Qwen2 and Llama) | 9 | yes |
| `test_paged_attention.py` | 8 (all on both models) | 16 | yes |
| `test_engine.py` | 8 (all on both models) | 16 | yes |
| `test_online.py` | 5 | 5 | 1 of them |
| `test_summarize_results.py` | 7 | 7 | no |
| `test_server.py` | 14 (one runs 6 cases) | 19 | no |
| `test_server_model.py` | 2 | 2 | yes |
| `test_quant.py` | 9 (4 run on both models) | 13 | yes |
| `test_make_plots.py` | 9 | 9 | no (1 needs matplotlib) |
| `test_run_sweep.py` | 6 | 6 | no |
| `test_detokenizer.py` | 5 (all on two tokenizer types; one runs 4 texts) | 16 | no (needs `tokenizers`) |
| `test_gpu_monitor.py` | 8 | 8 | no |
| **Total** | **104** | **148** | |

## 2. What each file proves

### Building blocks — no PyTorch needed

**`test_block_allocator.py`**
- Blocks can be allocated until none are left, then all freed again.
- Freeing a block twice, or freeing an invalid id, is rejected.
- Reference counts: a shared block is only returned once every owner has freed it.
- `blocks_needed` rounds up correctly (0, 1, 16, 17 and 33 tokens).
- A block table maps token positions to the right slots.
- `ensure_capacity` reserves all the blocks it needs or none — a failed request leaks nothing.

**`test_scheduler.py`**
- A request goes prefill → decode → finished, and its blocks are freed.
- An end-of-sequence token stops a request early.
- A request arriving later joins a batch that is already running (continuous batching).
- The batch-size limit and the per-step token budget are respected.
- First come, first served: a small request cannot overtake a large one waiting in front of it.
- When memory runs out, the **newest** running request is preempted, and everything still finishes.
- A request that can never fit is aborted; aborting a running request frees its blocks; aborting a
  waiting request removes it from the queue; aborting an already-finished request leaves it finished.
- 50 requests of mixed sizes run to completion with no leaked blocks.
- Invalid requests (empty prompt, zero output length) are rejected.

### Link [1] — own model equals HF — `test_model_equivalence.py`
- The configuration is read correctly (heads, KV heads, head size, biases, shared embeddings).
- Prompt logits match HF (tolerance 1e-4).
- Feeding tokens one by one gives the same logits as the whole sequence at once (tolerance 1e-5).
- **Greedy output tokens are identical to `hf.generate()`.**
- Writing past the end of the cache raises an error.

### Links [2]–[3] — paged cache equals contiguous cache — `test_paged_attention.py`
The block allocator's free list is deliberately shuffled first, so requests get scattered,
out-of-order blocks — the hard case for paging.
- Slots follow the block table and really are non-contiguous.
- A batch of prompts with different lengths (1, 5 and 9 tokens) gives each request the same logits
  as running it alone with the contiguous cache (tolerance 1e-5).
- **A prompt and a decode in the same step** are both computed correctly.
- Greedy generation through the paged cache matches the contiguous cache token for token across many
  block boundaries, and every block is returned afterwards.
- Logits computed only for the last token match the corresponding rows of the full logits.
- A batch without enough reserved memory is rejected.
- **Three decodes with very different context lengths in one step,** where the padding points at a block
  holding another request's real keys and values — the mask must hide it completely.
- A one-token prompt is handled correctly by the decode path.

### Link [4] — engine equals running each request alone — `test_engine.py`
Five requests with different prompt and output lengths. Each request's output must equal greedy decoding
of that prompt **on its own**, in all of these situations:
- plenty of memory (everything batched together, no preemption);
- **so little memory that requests are preempted and recomputed** (the test checks that preemption really happened);
- at most 2 requests running at once;
- a small token budget that spreads prompts over several steps;
- a request arriving while another is already running.

Also: an end-of-sequence token stops a request; a request too long for the pool raises an error; and
**cancelling a running request** (`LLMEngine.abort`) frees its blocks at once while the other requests'
outputs stay exact. Every test checks that all blocks are free at the end.

### Benchmark tooling
**`test_online.py`** — runs the online benchmark's loops with a fake clock, so no GPU and no real waiting:
arrival times are seeded, sorted, start at 0 and have the right average rate; the naive HF server serves
requests first come first served in batches of at most N, idles until the next arrival, and gives every
request of a batch its result together; the metric definitions (TTFT, time per output token, makespan)
compute the expected values; and the engine loop, with a gap between arrivals, keeps every output exact
and times each request from its own arrival.

**`test_summarize_results.py`** — repeated runs at one commit are grouped with their mean and range
(a `-dirty` suffix counts as the same code); runs at different commits are never merged; development runs
and non-benchmark files are ignored; the date and dtype filters work; offline and online results get the
right grouping keys; results for different models or weight formats (fp32 vs int8) are never merged, nor are
engine runs with a different block size, KV pool size or per-step token budget.

**`test_make_plots.py`** — the charts take exactly the runs the rules say: for each bar the group with the most
runs wins over a newer single run, and only runs of the same configuration and commit are averaged; a concurrency
is drawn only when both systems were measured; online series leave out development runs, other models and the
cancellation load test, and use the newest rerun of each rate; the INT8 chart pairs each model's quality and speed
results and leaves out a model with any piece missing rather than drawing it half-empty; and the script writes the
charts and the source list, skipping (and saying so) any chart with no data. A newer 3-run block-size comparison
never replaces the default-configuration bar, and the two bars of a headline pair always come from one commit, as do the in-process engine and naive-HF lines of the time-to-first-token chart. A curve (block size, concurrency) takes every point from one
commit, ignores runs with a non-default block size or pool, and leaves out any line with fewer than 3 points.

**`test_run_sweep.py`** — the sweep runs exactly one changed setting per run, interleaves repeats in rounds, does
nothing on `--dry-run`, refuses to start when tracked files are modified or the GPU is already in use, and keeps
going after a failed run while reporting it and exiting with an error code. It also refuses to start while another
Python process is running and stops before the next run if one appears; the process list is parsed correctly from
Windows `tasklist` and from `ps`.

### INT8 weights
**`test_quant.py`** — quantization is lossy, so these tests check bounds rather than equality, except where
exactness must still hold:
- every quantized weight is within half a quantization step of the original, each row uses the full int8 range,
  an all-zero row stays zero, and quantizing in chunks gives bit-identical results to doing it at once;
- `Int8Linear`, the int8 embedding lookup and the chunked output projection (97 rows in uneven chunks of 7) equal
  the same operations on the dequantized weights;
- `quantize_model` replaces all seven projections per layer, the embedding and `lm_head`; on Qwen2 the embedding
  and `lm_head` share one int8 table; total weight memory falls below 35% of fp32; quantizing twice is refused;
- the quantized model's logits stay close to fp32 (cosine similarity > 0.99 per position, relative error < 5%);
- **the engine with an int8 model gives exactly the tokens that int8 model gives decoding each request alone**,
  with a pool small enough to force preemption, and every block is returned;
- the low-memory loader adopts the checkpoint's tensors instead of copying them, keeps the embedding tie (Qwen2)
  or keeps them separate (Llama), and builds a real rotary-frequency buffer; an unknown `quant` value is refused.

### The HTTP server
**`test_server.py`** — uses a fake engine (the real scheduler and block allocator, with a simple arithmetic rule
instead of a model, so every output is known) and FastAPI's test client:
- non-streaming and streaming requests return exactly the expected tokens; streamed text pieces join up to the
  final text; text prompts and the chat template are tokenized as expected;
- an end-of-sequence token ends a request with `stop`, and `ignore_eos` makes it run to `max_tokens`;
- six kinds of bad request are rejected (no prompt, both prompts, `max_tokens` < 1, a token id outside the
  vocabulary, an empty prompt, `chat` with token ids);
- a prompt that can never fit returns an error, and frees nothing it should not;
- ten concurrent requests through the background engine thread all get exact outputs;
- cancelling a request mid-generation frees its blocks while another request finishes correctly;
- **a streaming client that disconnects after one token has its request cancelled** and all blocks returned;
- `/health` and `/stats` report correctly, and a failure inside the engine thread reaches waiting clients as an
  error event and turns `/health` to 503;
- the detokenizer holds back a partial character until it is complete;
- the load-test client measures every request and confirms memory was returned;
- the load-test client never sends a request early, even when the timer wakes 20 ms too soon (as asyncio's
  timer can on Windows).

**`test_detokenizer.py`** — the server's streaming detokenizer on two real tokenizer types trained inside the test
(byte-level BPE as in Qwen2, and SentencePiece-style as in Llama, which drops a sequence's first leading space), with a
small vocabulary so emoji and CJK characters split across tokens: streamed pieces join to exactly the full decode for
plain, Unicode and whitespace-heavy text and for 200 random token sequences; no piece ever contains half a character;
a split character (an emoji absent from the training text, so never a single token) is held back until complete; special tokens add no text; and no call decodes more than 12 tokens,
however long the output (the old version decoded the whole output every time).

**`test_gpu_monitor.py`** — the GPU recorder against a fake `nvidia-smi`: lines with numbers, `[N/A]`, the performance
state and the hexadecimal clock-reason mask parse correctly; reason bits decode to names; summaries give min/median/max,
leave out fields that were never available instead of reporting 0, and give each reason's share of samples; only
samples inside the timed window count; the monitor starts one looping `nvidia-smi` process and stops it exactly once;
it falls back to the older driver's field name; and without `nvidia-smi` it records why.

**`test_server_model.py`** — the real engine (tiny model) behind the server: outputs over HTTP, streamed and not,
are identical to greedy decoding, and six concurrent requests with more requests than batch slots all stay exact.

## 3. Checking the real model — `scripts/verify_against_hf.py`

The unit tests use tiny random models. This script checks the real Qwen2.5-0.5B on three prompts:
1. largest difference between our logits and HF's;
2. whether greedy output tokens match HF `generate()` (with plain greedy forced);
3. whether all three prompts decoded **together** through the paged cache match each decoded alone
   through the contiguous cache.

| Machine | dtype | Largest logit difference | Greedy = HF | Paged batch = contiguous | File in `results/` |
|---|---|---|---|---|---|
| GTX 1650 | fp32 | 0, 0, 0 | yes | yes | `correctness_vs_hf_20261211-034325.json` |
| GTX 1650 | fp16 | 0.039, 0.037, 0.047 | yes | yes | `correctness_vs_hf_20261211-025531.json` |

**Acceptance rule.** In fp32 the logits must match. In fp16 small logit differences are rounding, and
the rule is identical greedy tokens; a difference late in a long fp16 answer would be acceptable rounding,
but one in the first few tokens is a bug.

## 4. When to run what

| After changing… | Run |
|---|---|
| Anything | `pytest -q` on the Mac |
| The model, attention, KV cache or engine | also `python scripts/verify_against_hf.py --dtype float32` on the Mac |
| Before trusting any benchmark number | also `verify_against_hf.py --dtype float32` on the GTX 1650, **at the same commit** |

## 5. Adding a test

- Put it in the file for the component it checks.
- Compare against the simpler reference (HF, the contiguous cache, or the request run alone),
  not against hard-coded numbers.
- For anything involving memory, end by asserting that all blocks are free.
- Use the tiny-model helpers so the test needs no download and runs in seconds.

## 6. Gaps

- Output **quality** on real text is checked only by `scripts/quant_eval.py` (WikiText-2 perplexity and greedy
  agreement, BENCHMARKING §13.1), run by hand on the GPU — not by the unit tests.
- No continuous integration: tests are run by hand on both machines; the 120 have not yet been run on Windows.
