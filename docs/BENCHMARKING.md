# Benchmarking — methodology and results

**Rule:** a number may appear in the README, a talk or a resume only if it comes from a JSON file in
`results/` produced on the benchmark machine. Every number below names its file. Ratios and
percentages were computed from those files.

## 1. Machine

| | |
|---|---|
| Hardware | Windows 11 laptop · AMD Ryzen 5 5600H · NVIDIA GeForce GTX 1650, 4 GB (Turing, compute capability 7.5) |
| Software | Python 3.12.10 · torch 2.14.1+cu126 · transformers 5.27.0 — recorded in every JSON under `env` |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |

The Mac (Apple Silicon) is used only to check that code runs and is correct. Its runs are marked
`"dev_only": true` and saved to `results/dev/`, which git ignores.

## 2. Workload

Both benchmark scripts build the same workload from `benchmarks/common.py`:

| Parameter | Value |
|---|---|
| Requests | 64, all submitted at the start (an *offline* throughput test) |
| Prompts | 128 random token ids each, from a fixed seed (`make_prompts`, seed 0). Ids start at 100 to avoid special tokens |
| Output length | Chosen per request between 16 and 256, from a fixed seed (`make_output_lens`) |
| Total useful output | **8,698 tokens** in every comparable run — a built-in check that the workloads really match |
| Decoding | Plain greedy. End-of-sequence tokens are ignored so every request produces exactly its chosen length |

**Hidden repetition penalty.** Qwen2.5-Instruct ships a generation config with
`repetition_penalty = 1.1`, and HF `generate()` applies it even when sampling is off. The baseline
script resets it (`force_plain_greedy`) so both systems decode identically. Every HF result records
this: `"repetition_penalty": 1.0` and `"replaced_checkpoint_repetition_penalty": 1.1`.

## 3. Systems compared

| System | How it runs | Command |
|---|---|---|
| **HF sequential** | `generate()` on one request at a time | `python -m benchmarks.baseline_hf --mode sequential` |
| **HF static** | Requests split into consecutive batches of N, left-padded to the same prompt width. Each batch calls `generate()` once and produces as many tokens as its *longest* request needs; shorter requests are computed but their extra tokens are thrown away. HF uses PyTorch's SDPA attention. | `python -m benchmarks.baseline_hf --mode static --batch-size N` |
| **Engine** | This project: paged KV cache and continuous batching with at most N requests running at once | `python -m benchmarks.engine_bench --max-num-seqs N` |

Engine settings in every run: 16-token blocks, 0.5 GiB KV pool, token budget 2048 per step.
No run below ran out of KV memory (`preemptions = 0` in every engine JSON).

**Fair comparison:** HF static with batch size N is compared with the engine at `--max-num-seqs N`,
in the same dtype.

## 4. How a run is measured

1. Load the model (not timed).
2. **Warm-up** (not timed): HF generates 8 tokens on the first batch; the engine runs 4 prompts × 8 tokens
   on a throw-away engine. This takes CUDA start-up costs out of the measurement.
3. Start the clock, run all 64 requests to completion, synchronise the GPU, stop the clock.
4. Write a JSON with environment, configuration, memory, metrics and git commit.

## 5. Metrics

| Metric | Definition (as computed in the code) |
|---|---|
| `wall_time_s` | Time from the start of the timed run until the last request is complete |
| `output_throughput_tok_s` | `useful_output_tokens / wall_time_s` |
| `useful_output_tokens` | Total output tokens the requests asked for |
| `computed_output_tokens` | Output positions actually computed. HF static: for each batch, longest request × batch size. Engine: equal to useful — it never pads |
| `wasted_fraction` | `1 − useful / computed` |
| `latency_p50_s`, `latency_p95_s` | Median and 95th percentile, over all requests, of the time from the start until the request's output is complete. In HF static mode a request is complete only when its whole batch is |
| `engine_stats` | Engine only: number of steps, most requests running at once, preemptions, tokens recomputed after preemption |

**Reading latency correctly.** Because all requests arrive at time zero, latency here includes time
spent waiting in the queue — so in a 20-second run the median request finishes after roughly half of it.
These are *offline completion times*, not the response times a live user would see.
Time-to-first-token is not measured yet.

## 6. Results

### 6.1 Headline — fp32 (the right dtype for this GPU; see §7)

| System | Concurrency | Wall time (s) | Output tok/s | p50 / p95 latency (s) | Wasted | File in `results/` |
|---|---|---|---|---|---|---|
| HF static | 8 | 79.485 | 109.43 | 43.927 / 79.485 | 42.2% | `baseline_hf_static_20261211-031937.json` |
| **Engine** | 8 | 51.077 | **170.29** | 25.451 / 45.227 | 0% | `engine_20261211-035331.json` |
| HF static | 32 | 36.359 | 239.23 | 27.023 / 36.359 | 45.6% | `baseline_hf_static_20261211-032025.json` |
| **Engine** | 32 | 20.690 | **420.39** | 11.967 / 18.501 | 0% | `engine_20261211-034600.json` |

Engine compared with HF static at the same concurrency:

| Concurrency | Throughput | Wall time | p50 latency | p95 latency |
|---|---|---|---|---|
| 8 | **1.56×** | −35.7% | −42.1% | **−43.1%** |
| 32 | **1.76×** | −43.1% | −55.7% | **−49.1%** |

The engine code behind these numbers was checked on the same GPU: fp32 logits identical to HF
(maximum difference 0) and the paged batch identical to the contiguous reference
(`correctness_vs_hf_20261211-034325.json`, commit `1421b23`).

### 6.2 fp16 runs (before the dtype finding)

These remain valid like-for-like comparisons, just in a slower dtype for this GPU.

| System | Concurrency | Output tok/s | p95 latency (s) | Wasted | File in `results/` |
|---|---|---|---|---|---|
| HF sequential | 1 | 21.50 | 382.706 | 0% | `baseline_hf_sequential_20261210-154348.json` |
| HF static | 4 | 36.22 | 237.943 | 36.8% | `baseline_hf_static_20261210-154831.json` |
| HF static | 8 | 54.33 | 160.106 | 42.2% | `baseline_hf_static_20261210-153604.json` |
| Engine | 8 | 72.77 | 109.733 | 0% | `engine_20261211-025746.json` |
| HF static | 32 | 78.66 | 110.571 | 45.6% | `baseline_hf_static_20261211-024244.json` |
| Engine | 32 | 109.67 | 75.578 | 0% | `engine_20261211-025920.json` |

Engine vs HF static in fp16: 1.34× throughput at 8 (p95 −31.5%) and 1.39× at 32 (p95 −31.6%).
`baseline_hf_sequential_20261210-153308.json` used only 16 requests and must not be compared with the others.

### 6.3 How the engine got faster

Same workload, 32 requests at once:

| Change | Output tok/s | File in `results/` |
|---|---|---|
| First working engine (fp16) | 100.93 | `engine_20261211-023729.json` |
| All decode requests' attention in one call per layer (fp16) | 109.67 | `engine_20261211-025920.json` |
| Same code in fp32 | 320.66 | `engine_20261211-032213.json` |
| Decode attention as grouped batched matmuls (fp32) | **420.39** | `engine_20261211-034600.json` |

The reasoning behind each step is in [DECISIONS.md](DECISIONS.md) (ADR-007 to ADR-010).

## 7. Why fp32: GPU microbenchmark

`scripts/gpu_microbench.py` times plain `torch.nn.functional.linear` calls in the model's own shapes
(`results/gpu_microbench_20261211-031553.json`). While it ran, `nvidia-smi` showed the GPU in its
full-performance state (P0) at 1785 MHz core and 6000 MHz memory, and a 256 MiB copy on the GPU
reached 173.1 GB/s — so the card was running at full speed.

| Shape (tokens × in × out) | fp16 (ms) | fp32 (ms) |
|---|---|---|
| 32 × 896 × 4864 (MLP gate/up) | 1.090 | 0.294 |
| 32 × 4864 × 896 (MLP down) | 1.046 | 0.313 |
| 32 × 896 × 151936 (`lm_head`) | 25.303 | 5.882 |
| 4096 × 4096 × 4096 | 399.9 (0.34 TFLOP/s) | 84.8 (1.62 TFLOP/s) |

On this GPU, fp16 matrix multiplication is about 4× slower than fp32. Switching to fp32 raised HF's own
throughput 2.0× at batch 8 and 3.0× at batch 32, so both systems are compared in fp32.

## 8. Reproducing the results

On the benchmark laptop, in PowerShell, inside the project's virtual environment:

```powershell
$env:HF_HOME = "E:\hf-cache"            # model cache on the external SSD (adjust the drive letter)
python scripts/check_env.py              # expect: GTX 1650, sm_75, CUDA build present
python scripts/verify_against_hf.py --dtype float32
python -m benchmarks.baseline_hf --mode static --batch-size 8  --dtype float32
python -m benchmarks.baseline_hf --mode static --batch-size 32 --dtype float32
python -m benchmarks.engine_bench --max-num-seqs 8  --dtype float32
python -m benchmarks.engine_bench --max-num-seqs 32 --dtype float32
```

`--dtype auto` now times a 2048³ matrix multiply in fp16 and fp32 on the GPU and uses the faster one,
printing both times. The published results were run with an explicit `--dtype float32`.

### Checklist before a run

- [ ] Charger connected.
- [ ] No video, browser or other program using the NVIDIA GPU (`nvidia-smi` → no processes listed).
- [ ] `git pull` done, and `git status` clean apart from earlier results.
- [ ] `verify_against_hf.py --dtype float32` passes at this commit.
- [ ] Results committed from the laptop afterwards: `git add results`, commit, push.

## 9. Limitations

State these wherever the results are shown:

1. **Offline workload for the headline numbers.** All requests arrive at once. The online benchmark (§10)
   measures time-to-first-token with requests arriving over time, but has not been run on the GPU yet,
   so there is no claim about interactive latency.
2. **Random-token prompts.** Fine for measuring speed; says nothing about the quality of the answers.
3. **One run per configuration so far.** Run-to-run variation has not been measured; §11 describes how to.
4. **One GPU, one model size:** a GTX 1650 and Qwen2.5-0.5B.
5. **The baseline is naive HF `generate()`**, not vLLM or another optimised server.
6. **`-dirty` in the recorded git commit of the existing results.** Until 2026-12-11 the check also counted
   untracked files — including earlier result JSONs not yet committed — so `-dirty` in those files does not
   by itself mean the code differed from the commit. Fixed: new results ignore untracked files, so `-dirty`
   now means the tracked code had uncommitted changes.

## 10. Online benchmark — requests arriving over time

The headline benchmark submits all 64 requests at once. A real server receives them one by one; that is
where continuous batching should matter most, because a new request can join the running batch on the
next step instead of waiting for a whole batch to finish. `benchmarks/online_bench.py` measures this.

**Status: built and unit-tested; not yet run on the GPU. No numbers yet.**

| | |
|---|---|
| Requests | The same 64 prompts and output lengths as §2 |
| Arrivals | A Poisson process: random gaps with mean `1 / rate`, seeded (`make_arrivals`); the first request arrives at 0 |
| Rates | Several runs, e.g. 1, 2, 3 and 4 requests per second (`--rates`) |
| Concurrency | At most 32 requests at once for both systems (`--max-concurrency`) |

**The two servers.**
- **Engine:** each request is handed to the engine when it arrives and admitted on the next step it fits.
- **HF static (a naive server):** whenever the GPU is free, take up to 32 waiting requests in arrival order,
  run `generate()` until the longest of them is done, and return all their results together.
  `generate()` cannot stream a batch, so this is what a simple server built on it does.

**Metrics** (per request, then median and 95th percentile):

| Metric | Definition |
|---|---|
| TTFT | Time from a request's arrival until its first output token exists. For HF this is when the batch's first token is computed — generous to HF, since a real client would only see results when the whole batch ends |
| TPOT | Time per output token after the first: `(finish − first token) / (tokens − 1)` |
| End-to-end | Time from arrival until the request's full output is available |
| Throughput | Output tokens / (last finish − first arrival) |

Each rate writes `results/online_<system>_r<rate>_<timestamp>.json`, including every request's arrival,
first-token and finish times so they can be plotted later.

```powershell
python -m benchmarks.online_bench --system engine --rates 1,2,3,4 --dtype float32
python -m benchmarks.online_bench --system hf     --rates 1,2,3,4 --dtype float32
```

## 11. Repeated runs and summaries

`scripts/summarize_results.py` reads every JSON in `results/` and groups runs that share the same
configuration **and the same code** (git commit, ignoring `-dirty`). A code change therefore shows up as
a new row, never as run-to-run spread. Each group shows the number of runs, the mean and the range.
Development runs and non-benchmark files (profiles, microbenchmarks, correctness checks) are skipped.

```powershell
python scripts/summarize_results.py --dtype float32            # markdown tables
python scripts/summarize_results.py --since 20261212 --files   # only newer runs, with file names
```

To measure run-to-run variation, run each headline configuration at least three times at one commit,
then summarise.
