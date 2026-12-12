# Benchmarking — methodology and results

**Rule:** a number may appear in the README, a talk or a resume only if it comes from a JSON file in
`results/` produced on the benchmark machine. Every number below names its file. Ratios and
percentages were computed from those files.

## 1. Machine

| | |
|---|---|
| Hardware | Windows 11 laptop · AMD Ryzen 5 5600H · NVIDIA GeForce GTX 1650, 4 GB (Turing, compute capability 7.5) |
| Software | Python 3.12.10 · torch 2.14.1+cu126 · transformers 5.27.0 — recorded in every JSON under `env` |
| Model | `Qwen/Qwen2.5-0.5B-Instruct`; also `Qwen/Qwen2.5-1.5B-Instruct` in the INT8 runs (§13–14) |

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
No run ran out of KV memory (`preemptions = 0`) except Qwen2.5-1.5B in fp16, where only a 0.1 GiB pool fits (§13.2, §14.3).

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
These are *offline completion times*, not the response times a live user would see. Time to first token is
measured by the online benchmark (§10) and the server load test (§12).

## 6. Results

### 6.1 Headline — fp32 (the right dtype for this GPU; see §7)

**Clean re-run — the figures to quote.** 2026-12-12, 20:40–21:25, commit `0da824e`, `run_sweep.py --plan
headline,block,int8small,conc` with no other Python process running (§14.4). Values are mean (min–max); the runs of
other plans with identical settings join these groups (engine at 32: 10 runs).

| System | Concurrency | Runs | Output tok/s | p50 latency (s) | p95 latency (s) | Wasted |
|---|---|---|---|---|---|---|
| HF static | 8 | 4 | 109.88 (109.64–110.23) | 43.59 (43.45–43.68) | 79.16 (78.91–79.33) | 42.2% |
| **Engine** | 8 | 4 | **168.58** (166.39–169.58) | 25.64 (25.49–25.96) | 45.69 (45.43–46.30) | 0% |
| HF static | 32 | 4 | 238.75 (238.35–239.39) | 27.08 (27.00–27.12) | 36.43 (36.33–36.49) | 45.6% |
| **Engine** | 32 | 10 | **419.40** (418.26–420.66) | 12.10 (12.06–12.13) | 18.58 (18.54–18.62) | 0% |

| Concurrency | Throughput, ratio of means | Range (engine worst ÷ HF best … engine best ÷ HF worst) | p95 latency |
|---|---|---|---|
| 8 | **1.53×** | 1.51× … 1.55× | **−42.3%** |
| 32 | **1.76×** | 1.75× … 1.77× | **−49.0%** |

Every configuration varied by under 1% (coefficient of variation 0.17–0.87%). Files: `baseline_hf_static_20261212-204007.json`
… `engine_20261212-212318.json`; the full list per group is in `plots/SOURCES.md`.

**Earlier repeated runs** (2026-12-11, commit `49d64b6`; superseded — the engine's 6–9% spread there came from other
programs running, §14.4, and pulled its means down: 1.54× and 1.66×). Each configuration was run 3 times in a row on 2026-12-11, at one commit (`49d64b6`),
in the order HF 8 → HF 32 → engine 8 → engine 32, three rounds. Values are mean (min–max).

| System | Concurrency | Output tok/s | p50 latency (s) | p95 latency (s) | Wasted |
|---|---|---|---|---|---|
| HF static | 8 | 104.80 (102.66–106.29) | 44.98 (44.76–45.41) | 83.01 (81.83–84.73) | 42.2% |
| **Engine** | 8 | **161.59** (149.97–169.33) | 27.09 (25.63–29.86) | 47.73 (45.53–51.66) | 0% |
| HF static | 32 | 235.56 (234.73–236.54) | 27.46 (27.36–27.57) | 36.92 (36.77–37.05) | 45.6% |
| **Engine** | 32 | **391.26** (353.55–419.91) | 12.46 (12.11–12.77) | 19.19 (18.58–19.60) | 0% |

| Concurrency | Throughput, ratio of means | Range (engine worst ÷ HF best … engine best ÷ HF worst) | p95 latency |
|---|---|---|---|
| 8 | **1.54×** | 1.41× … 1.65× | **−42.5%** |
| 32 | **1.66×** | 1.49× … 1.79× | **−48.0%** |

Files (`results/`): HF 8 `baseline_hf_static_20261211-143826.json`, `-144259.json`, `-144712.json`;
HF 32 `baseline_hf_static_20261211-143920.json`, `-144350.json`, `-144807.json`;
engine 8 `engine_20261211-144037.json`, `-144456.json`, `-144934.json`;
engine 32 `engine_20261211-144122.json`, `-144533.json`, `-145012.json`.
Regenerate the table with `python scripts/summarize_results.py --dtype float32 --since 20261211`.

**Run-to-run variation.** HF varied by under 2% (coefficient of variation 1.8% at 8, 0.4% at 32). The engine varied
more — 6.3% at 8 and 8.7% at 32 — and got faster each round (8: 149.97 → 165.46 → 169.33; 32: 353.55 → 400.33 → 419.91).
The cause has not been measured. One hypothesis: since the attention rewrite the engine spends about as much CPU time
per step as GPU time (DESIGN §10), so it is more sensitive than HF to CPU clock boost and background load on the laptop.

Correctness at this commit, on the same GPU: fp32 logits identical to HF (maximum difference 0) and the paged
batch identical to the contiguous reference (`correctness_vs_hf_20261211-143647.json`).

**First single runs** (earlier the same day, before the repeats; kept for the record):

| System | Concurrency | Output tok/s | p95 latency (s) | Commit | File in `results/` |
|---|---|---|---|---|---|
| HF static | 8 | 109.43 | 79.485 | `b1d6984` | `baseline_hf_static_20261211-031937.json` |
| Engine | 8 | 170.29 | 45.227 | `38373fa` | `engine_20261211-035331.json` |
| HF static | 32 | 239.23 | 36.359 | `b1d6984` | `baseline_hf_static_20261211-032025.json` |
| Engine | 32 | 420.39 | 18.501 | `1421b23` | `engine_20261211-034600.json` |

Those single runs gave 1.56× and 1.76×. Both sit inside the repeated runs' ranges, but 1.76× is near the top of
its range. The clean re-run above (1.53× and 1.76×) supersedes both.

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

1. **Online results are single runs.** The time-to-first-token results (§10.1) come from one run per rate,
   with one seeded arrival sequence each. The size of the gap is clear, but exact multiples should be quoted as ranges.
2. **Random-token prompts.** Fine for measuring speed; says nothing about the quality of the answers.
3. **Few repeats, and sensitivity to other programs.** Offline comparisons use 3–10 runs per configuration and the
   concurrency sweep one per point. On a quiet machine every configuration varies by under 1%; other programs running
   on the laptop slowed the 0.5B engine by 5–25% (§14.4). The clean re-runs (§6.1, §14) ran with no other Python
   process; the sweep runner now refuses to start otherwise. Results from noisier sessions are kept but marked superseded.
4. **One GPU; the main comparisons on one model** (Qwen2.5-0.5B), with Qwen2.5-1.5B only in the INT8 runs.
5. **The baseline is naive HF `generate()`**, not vLLM or another optimised server.
6. **`-dirty` in the recorded git commit of the existing results.** Until 2026-12-11 the check also counted
   untracked files — including earlier result JSONs not yet committed — so `-dirty` in those files does not
   by itself mean the code differed from the commit. Fixed: new results ignore untracked files, so `-dirty`
   now means the tracked code had uncommitted changes.

## 10. Online benchmark — requests arriving over time

The headline benchmark submits all 64 requests at once. A real server receives them one by one; that is
where continuous batching should matter most, because a new request can join the running batch on the
next step instead of waiting for a whole batch to finish. `benchmarks/online_bench.py` measures this.

**Status: run once per rate on the GTX 1650 (2026-12-11, commit `49d64b6`, fp32). Results in §10.1.**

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

### 10.1 Results

One run per rate. The *offered* rate is what the 64 seeded arrivals actually produced: the same seeded random
gaps are reused at every rate, only scaled by `1 / rate`, and in this sequence the 63 gaps happen to average
longer than `1 / rate` — so every offered rate is 0.787 × its nominal rate.

| Nominal / offered rate (req/s) | System | Median TTFT (s) | p95 TTFT (s) | Median time per token (ms) | p95 end-to-end (s) | Output tok/s |
|---|---|---|---|---|---|---|
| 1 / 0.787 | naive HF | 4.971 | 12.688 | 92.03 | 26.206 | 91.33 |
| 1 / 0.787 | **Engine** | **0.109** | **0.178** | 40.50 | **10.555** | 99.21 |
| 2 / 1.573 | naive HF | 7.369 | 15.310 | 96.46 | 29.083 | 145.99 |
| 2 / 1.573 | **Engine** | **0.120** | **0.214** | 56.51 | **14.686** | 177.85 |
| 3 / 2.36 | naive HF | 12.285 | 19.901 | 111.33 | 36.227 | 150.82 |
| 3 / 2.36 | **Engine** | **0.124** | **0.239** | 52.99 | **12.908** | 243.82 |
| 4 / 3.147 | naive HF | 7.589 | 16.738 | 114.19 | 33.585 | 195.80 |
| 4 / 3.147 | **Engine** | **0.125** | **0.235** | 49.29 | **12.020** | 301.72 |

Files (`results/`): `online_engine_r1_20261211-145154.json`, `online_engine_r2_20261211-145243.json`,
`online_engine_r3_20261211-145319.json`, `online_engine_r4_20261211-145348.json`, `online_hf_r1_20261211-145535.json`,
`online_hf_r2_20261211-145635.json`, `online_hf_r3_20261211-145733.json`, `online_hf_r4_20261211-145817.json`.

**What this shows.**
- **Time to first token:** the engine's median stays between 0.109 and 0.125 s at every rate, because a new request
  is prefilled on the next step. The naive HF server's median is 4.971–12.285 s, because a request waits for the
  batch in progress to finish before its own batch starts. That is 46–99× lower for the engine at the median.
- **End-to-end:** the engine's p95 is 50–64% lower at every rate.
- **Throughput:** at the lowest rate both systems are limited by how fast requests arrive (99.21 vs 91.33 tok/s);
  at the highest rate the engine delivers 1.54× HF's throughput (this online ratio is unrelated to the offline 1.53×).
- **Load:** the engine never needed more than 27 of its 32 slots (`max_running` 12, 18, 26, 27) and never preempted.
- **Caveat on HF's time per token:** HF returns a whole batch at once, so a short request's "finish" is the end of its
  batch. That inflates HF's time-per-token figures (p95 524–824 ms); they describe when results become available,
  not how fast HF computes a token.
- **Not monotonic:** HF's TTFT at 3 req/s is worse than at 4 req/s. With one run per rate, this comes from how that
  particular arrival sequence fell into batches; repeated runs are needed before reading anything into it.

## 11. Repeated runs and summaries

`scripts/summarize_results.py` reads every JSON in `results/` and groups runs that share the same
configuration (including, for the engine, block size, KV pool size and per-step token budget) **and the same code** (git commit, ignoring `-dirty`). A code change therefore shows up as
a new row, never as run-to-run spread. Each group shows the number of runs, the mean and the range.
Development runs and non-benchmark files (profiles, microbenchmarks, correctness checks) are skipped.

```powershell
python scripts/summarize_results.py --dtype float32            # markdown tables
python scripts/summarize_results.py --since 20261212 --files   # only newer runs, with file names
```

`scripts/make_plots.py` draws the README charts from the same files, with the same grouping: for each bar it takes
the group with the most runs (then the newest), and it writes `plots/SOURCES.md`, listing every plotted value with
its files and commit. A chart whose data is missing is skipped, never filled in. The two week-8 curves
(`block_size.png`, `concurrency.png`) take every point from a single commit — the one that measured the most
points — so runs of different code never share a line. Both are drawn from the §14 sweep.

```powershell
python scripts/make_plots.py      # plots/*.png (engine_vs_hf, ttft_vs_rate, int8, block_size, concurrency) and SOURCES.md
```

To measure run-to-run variation, run each headline configuration at least three times at one commit,
then summarise.

## 12. Server load test — over HTTP

`benchmarks/server_load.py` sends the same 64 requests, at the same seeded arrival times as §10, to the running
HTTP server (`python -m server`) and reads the streamed tokens. Prompts are sent as token ids with
`ignore_eos: true`, so every request produces exactly its chosen length. Comparing it with the in-process
online benchmark (§10.1) at the same rates shows what the HTTP and streaming layer costs.

**Status: run once per rate on the GTX 1650 (2026-12-11; server at commit `8e26be0`, client at `1303c65`, fp32).
Results in §12.1.**

- Times are taken by the client from each request's scheduled arrival: time to the first streamed token,
  time per output token after it, and time to the final `done` event.
- `--cancel-fraction 0.25` makes a quarter of the clients hang up after a few tokens. They are left out of the
  latency metrics; after every rate the client waits for the server to go idle and records whether every KV
  block was returned (`memory_returned`).
- Each rate writes `results/server_load_r<rate>_<timestamp>.json`.

```powershell
# terminal 1
python -m server --dtype float32
# terminal 2
python -m benchmarks.server_load --rates 1,2,3,4
python -m benchmarks.server_load --rates 2 --cancel-fraction 0.25
```

### 12.1 Results

The server and the load client ran on the same laptop, in two terminals. One run per rate; same requests and arrival
times as §10.1, so each row compares directly with the in-process engine at that rate.

| Nominal / offered rate (req/s) | Median TTFT (s): server / in-process | Median time per token (ms): server / in-process | Output tok/s: server / in-process | p95 end-to-end (s): server / in-process |
|---|---|---|---|---|
| 1 / 0.787 | 0.142 / 0.109 | 62.18 / 40.50 | 92.91 / 99.21 | 15.246 / 10.555 |
| 2 / 1.573 | 0.141 / 0.120 | 59.02 / 56.51 | 163.80 / 177.85 | 14.709 / 14.686 |
| 3 / 2.36 | 0.142 / 0.124 | 61.72 / 52.99 | 220.39 / 243.82 | 15.083 / 12.908 |
| 4 / 3.147 | 0.140 / 0.125 | 64.60 / 49.29 | 262.61 / 301.72 | 15.422 / 12.020 |

Files (`results/`): `server_load_r1_20261211-163932.json`, `server_load_r2_20261211-164026.json`,
`server_load_r3_20261211-164106.json`, `server_load_r4_20261211-164140.json`; in-process figures from §10.1.

**What the HTTP layer appeared to cost** (in-process runs from an earlier session — see §12.2, which corrects this):
- Median time to first token: **+15 to +33 ms**.
- Median time per output token: **+2.5 to +21.7 ms**.
- Throughput: **6.4% to 13.0% lower**, growing with load.

§12.2 re-measured this in one session and found most of it was session-to-session variation. The original
hypotheses, kept for the record: the event loop and the engine thread share one Python process, so
per-token work in the event loop (JSON encoding; the detokenizer re-decoding the whole output so far for every token)
competes with the engine for the interpreter lock and CPU; and the load client ran on the same CPU.

**Compared with the naive HF server (§10.1).** Even with HTTP, the server's median time to first token
(0.140–0.142 s) is 35–87× lower than the naive in-process HF server's (4.971–12.285 s), and its p95 end-to-end
latency is 42–58% lower. This comparison handicaps the engine: the HF figures include no HTTP layer at all.

**Cancellation.** With `--cancel-fraction 0.25` at 2 req/s, 12 of 64 clients hung up after a few tokens. All 52
others completed; afterwards the server had all 1,365 KV blocks free (`memory_returned: true`). The completed requests'
median time to first token was 0.145 s (`server_load_r2_20261211-164237.json`).

### 12.2 Same-session comparison — the overhead is small

Re-measured on 2026-12-12 at commit `45234f0`, after changing the server's detokenizer (below), with the in-process
online benchmark and the server load test run **in the same session**, minutes apart, on the idle laptop. One run per
rate each.

| Nominal / offered rate (req/s) | Median TTFT (s): server / in-process | Median time per token (ms): server / in-process | Output tok/s: server / in-process | p95 end-to-end (s): server / in-process |
|---|---|---|---|---|
| 1 / 0.787 | 0.130 / 0.122 | 42.53 / 59.22 | 99.25 / 93.31 | 12.057 / 15.680 |
| 2 / 1.573 | 0.134 / 0.139 | 54.24 / 58.12 | 178.12 / 177.48 | 12.684 / 14.452 |
| 3 / 2.36 | 0.142 / 0.126 | 54.19 / 51.95 | 242.73 / 243.79 | 13.150 / 12.842 |
| 4 / 3.147 | 0.143 / 0.129 | 51.88 / 54.34 | 298.69 / 298.00 | 12.476 / 13.018 |

Files (`results/`): `online_engine_r1_20261212-170355.json`, `online_engine_r2_20261212-170444.json`,
`online_engine_r3_20261212-170520.json`, `online_engine_r4_20261212-170549.json`; `server_load_r1_20261212-170919.json`,
`server_load_r2_20261212-171009.json`, `server_load_r3_20261212-171046.json`, `server_load_r4_20261212-171116.json`
(every server run: 64 completed, all KV blocks returned).

- **Throughput: no measurable cost.** At rates 2–4 the server is within 0.6% of in-process (rate 1 is excluded; see below).
- **Time to first token: −5 to +16 ms** (+8, −5, +16, +14 ms at rates 1–4) — smaller than the +15 to +33 ms of §12.1.
- **Time per token: no consistent cost** — the server is faster at rates 1, 2 and 4, slower at 3.
- **Most of §12.1's "overhead" was session-to-session variation.** Today's in-process engine was itself slower than
  yesterday's (time per token 51.95–59.22 ms vs 40.50–56.51 ms), and §12.1 compared a server run against in-process
  runs from about 1.5 hours earlier. The same lesson as §14.4: compare only within one session.
- **Rate 1 is not a fair comparison point.** The in-process rate-1 run (about 17:02:20–17:03:55) overlapped with the
  server being started and loading the model in another window (its processes started at 17:03:22). That explains it
  being the slowest point (59.22 ms per token, the only TTFT outlier at 1.61 s max). Rates 2–4 ran with the server
  idle but loaded, which §14.4 shows can cost the 0.5B engine about 5%; the server-vs-in-process gap at those rates is
  therefore, if anything, understated in the server's favour by that much.

**The detokenizer change.** The server's detokenizer re-decoded each request's whole output for every streamed
token — a 256-token answer meant 1 + 2 + … + 256 = 32,896 token decodes instead of 256. It now decodes a short window
(DESIGN §11); `tests/test_detokenizer.py` checks that the streamed text is identical to a full decode.
`scripts/detok_bench.py` timed both on the benchmark's 64 outputs (8,698 tokens) with the Qwen2.5 tokenizer on the
laptop's CPU (`detok_bench_20261212-170144.json`, median of 3, identical text):

| | Whole workload | Per token, mean | Last token of the 256-token output |
|---|---|---|---|
| Re-decode everything (old) | 0.252 s | 0.029 ms | 0.075 ms |
| Windowed (new) | 0.055 s | 0.006 ms | 0.006 ms |

4.6× less decoding, and the per-token cost no longer grows with the output length — **but the old cost was at most
0.075 ms per token, so it was never a meaningful part of a 15–33 ms gap.** That hypothesis from §12.1 was wrong.
Because the detokenizer and the session both changed between §12.1 and §12.2, this comparison cannot split the
difference between them; the microbenchmark shows the detokenizer's share is at most a fraction of a millisecond.

```powershell
python scripts/detok_bench.py
python -m benchmarks.online_bench --system engine --rates 1,2,3,4 --dtype float32
# terminal 2: python -m server --dtype float32        then in terminal 1:
python -m benchmarks.server_load --rates 1,2,3,4
```

## 13. INT8 weights — memory, quality and speed (week 6)

All on the GTX 1650 at commit `3bc7b05`. INT8 = int8 weights with one scale per output row, arithmetic in fp32
(DESIGN §12). The 1.5B reference is fp16 because fp32 1.5B (~5.8 GiB) does not fit in 4 GB.

### 13.1 Quality and memory — `scripts/quant_eval.py`
Perplexity on the first 32,768 tokens of the WikiText-2 test split (`Salesforce/wikitext`, `wikitext-2-raw-v1`),
in windows of 256 tokens; lower is better. One run each (perplexity is deterministic; timings are not).

| Model | Weights | Weight memory | Peak GPU memory | Perplexity | Eval time | Greedy outputs identical to reference (3 prompts × 32 tokens) | File |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | fp32 | 1.840 GiB | 2.03 GiB | 23.27 | 19.1 s | (reference) | `quant_eval_qwen25-05b-instruct_none_20261211-170714.json` |
| Qwen2.5-0.5B | int8 | **0.462 GiB** | 0.69 GiB | **23.16** | 19.8 s | 1 of 3 (others diverge at tokens 13 and 21) | `quant_eval_qwen25-05b-instruct_int8_20261211-201246.json` |
| Qwen2.5-1.5B | fp16 | 2.875 GiB | 3.03 GiB | 15.61 | 302.2 s | (reference) | `quant_eval_qwen25-15b-instruct_none_20261211-202523.json` |
| Qwen2.5-1.5B | int8 | **1.441 GiB** | 1.78 GiB | **15.70** | 92.5 s | 1 of 3 (others diverge at tokens 28 and 5) | `quant_eval_qwen25-15b-instruct_int8_20261211-214504.json` |

- **Memory:** int8 weights are 3.98× smaller than fp32 (0.5B) and 2.00× smaller than fp16 (1.5B).
- **Quality:** perplexity changes by −0.11 (0.5B, which is noise, not an improvement) and +0.08 (+0.5%, 1.5B).
  Greedy text diverges after a near-tie between two tokens and then naturally takes a different path; the code
  prompt matched all 32 tokens on both models.
- **Caveat on the eval times:** while these four ran, two idle copies of the HTTP server and an unrelated app were
  running on the laptop (found and stopped before §13.2). Perplexity is unaffected; the eval times may be. The
  speed comparison to rely on is §13.2.

### 13.2 Speed — `benchmarks/engine_bench.py`
The offline workload of §2 (64 requests, 128-token prompts, 8,698 output tokens, at most 32 running at once), on an
idle machine. One run each.

| Model | Weights | KV pool | Peak GPU memory | Output tok/s | Latency p50 / p95 | Most running at once | Preemptions | File |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | fp32 (§6.1, 3 runs at `49d64b6`) | 0.5 GiB | — | 391.3 (353.6–419.9) | 12.5 / 19.2 s | 32 | 0 | §6.1 |
| Qwen2.5-0.5B | int8 | 0.5 GiB | 1.10 GiB | **249.9** | 18.7 / 30.1 s | 32 | 0 | `engine_20261211-221225.json` |
| Qwen2.5-1.5B | int8 | 0.5 GiB | 2.25 GiB | **97.3** | 57.5 / 82.0 s | 32 | 0 | `engine_20261211-221424.json` |
| Qwen2.5-1.5B | fp16 | 0.1 GiB | 3.11 GiB | 30.2 | 168.5 / 271.1 s | 27 | 50 (7,457 tokens recomputed) | `engine_20261211-221950.json` |

- **0.5B: int8 is slower than fp32** (249.9 vs a mean of 391.3 here, from different commits; 31% slower in the
  clean same-commit repeats of §14.3). This was expected (DESIGN §12): every step converts the int8 weights to fp32
  before multiplying.
- **1.5B: int8 is 3.2× faster than fp16** (97.3 vs 30.2 tok/s; 3.23× over repeated runs in §14.3), using 0.86 GiB less peak memory while holding a 5×
  larger KV pool. Two causes, which this run does not separate: fp16 matmuls are slow on this GPU (§7, ADR-009),
  and the fp16 model left room for only a 0.1 GiB pool, so the scheduler preempted 50 times. The perplexity eval,
  which has no KV pool, shows the same 3.3× gap, so the slow fp16 arithmetic is a large part of it.
- **Conclusion:** on the GTX 1650, INT8 does not speed up a model that already fits in fp32, but it is what makes
  Qwen2.5-1.5B practical: half the memory of fp16, all 32 requests batched without preemption, 3.2× the
  throughput, for +0.5% perplexity.

### 13.3 Reproduce
```powershell
python scripts/quant_eval.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32
python scripts/quant_eval.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32 --quant int8 --compare-to <the file written by the previous line>
python scripts/quant_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --dtype float16
python scripts/quant_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --dtype float32 --quant int8 --compare-to <the file written by the previous line>
python -m benchmarks.engine_bench --max-num-seqs 32 --dtype float32 --quant int8
python -m benchmarks.engine_bench --max-num-seqs 32 --dtype float32 --quant int8 --model Qwen/Qwen2.5-1.5B-Instruct
python -m benchmarks.engine_bench --max-num-seqs 32 --dtype float16 --kv-gib 0.1 --model Qwen/Qwen2.5-1.5B-Instruct
```
Close everything else that uses the GPU or CPU first (check with `Get-Process python` and `nvidia-smi`).

## 14. One setting at a time (week 8)

All 32 runs by `scripts/run_sweep.py` on 2026-12-12, at commit `66e5344`, on the idle GTX 1650; 32 ok, 0 failed,
70 minutes. Charts: `plots/block_size.png`, `plots/concurrency.png`; every value and file: `plots/SOURCES.md`.

| Plan | What changes | Everything else | Runs |
|---|---|---|---|
| `block` | KV block size 8 / 16 / 32 | engine, 32 at once, fp32, 0.5B | 3 each |
| `conc` | requests at once 1, 2, 4, 8, 16, 32, 64 — engine and naive HF | fp32, 0.5B | 1 each |
| `int8` | 0.5B int8, 1.5B int8, 1.5B fp16 (0.1 GiB pool) | engine, 32 at once | 3 each |

Superseded first pass: the morning sweep at commit `66e5344` (files `*_20261212-15*.json`, `*_20261212-160*.json`,
`*_20261212-161*.json`) ran while other programs were active, and its 0.5B results varied by up to 25% (§14.4). The
1.5B results from it are kept: that model varies by under 1% in any session. The tables below use the clean re-run
at commit `0da824e` (2026-12-12, 20:40–21:25, no other Python process), unless stated.

### 14.1 Block size — no effect

| Block size | Output tok/s, mean (min–max) | Runs |
|---|---|---|
| 8 | 419.88 (419.38–420.13) | 3 |
| 16 | 419.40 (418.26–420.66) | 10 (the default configuration, shared with §6.1 and §14.3) |
| 32 | 419.16 (418.81–419.43) | 3 |

All three are within 0.2% of each other, and the spread of each is under 0.3%. Decode attention gathers keys and
values through the block table either way, and with a 0.5 GiB pool none of the sizes ran out of blocks (no
preemptions). **Block size 16 stays the default.** (The morning pass gave 308.7 / 345.4 / 323.2 tok/s with overlapping
25%-wide ranges — the same conclusion, but by luck.)

### 14.2 Requests at once — the engine's lead grows with load

| Requests at once | Naive HF tok/s | HF wasted compute | Engine tok/s | Engine ÷ HF |
|---|---|---|---|---|
| 1 | 32.16 | 0% | 28.73 | **0.89×** |
| 2 | 48.20 | 25.7% | 54.39 | 1.13× |
| 4 | 79.92 | 36.8% | 102.27 | 1.28× |
| 8 | 109.88 (mean of 4) | 42.2% | 168.58 (mean of 4) | 1.53× |
| 16 | 131.18 | 45.0% | 240.44 | 1.83× |
| 32 | 238.75 (mean of 4) | 45.6% | 419.40 (mean of 10) | 1.76× |
| 64 | 253.24 | 46.9% | 526.81 | **2.08×** |

- **With one request at a time the engine is 11% slower than HF.** There is nothing to batch, so the scheduler, block
  tables and Python per-step work are pure overhead. Continuous batching pays off only once requests share steps.
- **HF's waste grows with batch size** (0% → 47%): a static batch runs until its longest request ends. The engine wastes
  nothing at any size.
- **The engine keeps scaling to 64; HF flattens** (238.75 → 253.24 tok/s from 32 to 64), because its batch of 64 spends
  almost half its compute on finished requests.
- Points other than 8 and 32 are single runs; given the under-1% spread of the repeated points, single clean runs are
  close to their means. The morning pass's low-concurrency points were badly disturbed (engine at 1: 17.42 tok/s then,
  28.73 now) — its "4 → 8 jump" was noise.

### 14.3 INT8 repeats

| Configuration | Output tok/s, mean (min–max) | Runs | Commit |
|---|---|---|---|
| 0.5B fp32 | 419.40 (418.26–420.66) | 10 | `0da824e` |
| 0.5B int8 | 288.99 (288.84–289.11) | 3 | `0da824e` |
| 1.5B int8 | **97.37** (97.14–97.75) | 6 | `c21fbf6` (repeat plan, quiet machine) |
| 1.5B fp16, 0.1 GiB pool | 30.12 (30.08–30.17) | 3 | `66e5344` (morning pass; 1.5B unaffected by the noise) |

- **0.5B: int8 is 31% slower than fp32** (288.99 vs 419.40), every run of one below every run of the other. The earlier
  figures (36% at week 6 across commits, 23% in the noisy morning pass) both came from disturbed comparisons.
- **1.5B: int8 is 3.23× faster than fp16** (97.37 vs 30.12); every fp16 run was preempted 50 times (7,457 tokens
  recomputed). The week-6 single runs (97.3 and 30.2) hold.

### 14.4 Run-to-run variation (0.5B)

The 1.5B runs barely vary (coefficient of variation 0.2–0.5%). The 0.5B runs vary much more: the same block-16,
32-at-once configuration gave 314.1–331.9 tok/s at 15:02–15:07 and 416.9 tok/s at 15:45; the three 0.5B int8 runs
fell 290.1 → 266.8 → 242.3 across the sweep. A 0.5B step is short (~60 ms), so CPU-side work and clock or thermal
state are a large share of it, while a 1.5B step is dominated by GPU arithmetic. That explanation is a hypothesis —
clocks and temperatures were not recorded. Consequence for reporting: 0.5B comparisons need several interleaved runs
and are quoted as ranges; single 0.5B runs are not compared across sessions.

**Recording the GPU's state.** `benchmarks/gpu_monitor.py` runs one `nvidia-smi -lms 500` process during
`engine_bench`, `baseline_hf` and `online_bench` and stores, for the timed section only, the minimum, median and maximum
of the SM and memory clocks, temperature, power draw and GPU utilisation, the performance states seen, the share of
samples with each clock-lowering reason the driver reports, and the Windows power plan (`"gpu_monitor"` in each result,
with the raw samples).

**The answer: other programs, not the GPU.** `run_sweep.py --plan repeat` on 2026-12-12 at 20:10–20:23 (commit
`c21fbf6`), with no other Python process running, alternated the two models six times:

| Configuration | Output tok/s, 6 runs | Spread | SM clock median | Max temperature | Share of samples at the power cap |
|---|---|---|---|---|---|
| 0.5B fp32, 32 at once | 418.99, 420.17, 419.55, 420.59, 419.05, 419.72 | **0.4%** | 1785 → 1770 MHz | 57 → 70 °C | 31% → 59% |
| 1.5B int8, 32 at once | 97.75, 97.44, 97.36, 97.32, 97.18, 97.14 | 0.6% | 1785 → 1770 MHz | 67 → 72 °C | 48% → 80% |

Files: `engine_20261212-201001.json` to `engine_20261212-202320.json` (12 files). Power plan in every run: "Razer
Cortex Power Plan".

- **On a quiet machine the 0.5B engine is as steady as the 1.5B** — 418.99–420.59 tok/s, against 314–417 for the same
  configuration in the §14 sweep that morning.
- **The GPU's state drifted but did not matter much:** over 14 minutes it warmed from 57 to 72 °C, hit its power cap
  far more often and dropped one clock step, while the 0.5B showed no trend and the 1.5B lost 0.6%.
- **Something else on the laptop caused the earlier swings.** Direct evidence of one such cause: a single run at 20:08
  with the HTTP server idle but loaded in another window gave **398.2 tok/s** (`engine_20261212-200814.json`), 5% below
  the quiet runs, with the same GPU clocks and temperature. What ran during the morning sweep was not recorded.
  The 0.5B is the sensitive one because its steps are short (~50 ms) and much of each is CPU work.
- The "GPU idle" reason that the driver also reports falls exactly as the power-cap share rises; it is the driver's
  label for those samples, not evidence that the GPU was starved.

**Consequence.** The 0.5B results measured while other programs may have been running were re-run on a quiet machine:
41 runs at commit `0da824e`, 0 failed, every configuration within 1% (§6.1, §14.1–14.3). `run_sweep.py` now refuses
to start, and stops before the next run, while any other Python process is running. The command used:

```powershell
python scripts/run_sweep.py --plan headline,block,int8small,conc
```

```powershell
python scripts/run_sweep.py --dry-run     # the 32 runs and the time estimate
python scripts/run_sweep.py               # run them
```
