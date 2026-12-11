"""Summarise benchmark JSONs in results/: group identical configurations, show spread.

Runs are grouped only if they share the configuration (system, model, quantization,
concurrency, dtype, workload, arrival rate, and for the engine its block size, KV pool size and per-step token
budget) AND the code (git commit, ignoring a '-dirty' suffix) - so a
code change shows up as a new row, never as "run-to-run spread". Each group shows the
number of runs, the mean and the min-max range.
Output is a markdown table ready to paste into docs.

    python scripts/summarize_results.py                     # everything in results/
    python scripts/summarize_results.py --since 20261211    # only files from that date on
    python scripts/summarize_results.py --dtype float32 --kind offline

Standard library only: it reads JSON, it never runs a model.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

RESULTS = Path(__file__).resolve().parent.parent / "results"
STAMP = re.compile(r"_(\d{8})-(\d{6})\.json$")

OFFLINE_COLS = [("output_throughput_tok_s", "tok/s"), ("latency_p50_s", "p50 s"),
                ("latency_p95_s", "p95 s"), ("wasted_fraction", "wasted")]
ONLINE_COLS = [("output_throughput_tok_s", "tok/s"), ("ttft_p50_s", "TTFT p50 s"),
               ("ttft_p95_s", "TTFT p95 s"), ("tpot_p50_ms", "TPOT p50 ms"), ("e2e_p95_s", "e2e p95 s")]


def stamp(path: Path) -> str:
    m = STAMP.search(path.name)
    return m.group(1) + m.group(2) if m else ""


def group_key(d: dict) -> Optional[Tuple]:
    """Configuration identity of a run, or None for files that are not throughput benchmarks."""
    bench, c = d.get("benchmark", ""), d.get("config", {})
    dtype = str(c.get("dtype", "")).replace("torch.", "")
    workload = (c.get("num_requests"), c.get("prompt_len"), c.get("min_new"), c.get("max_new"), c.get("seed"))
    commit = str(d.get("git_commit", "unknown")).replace("-dirty", "")
    model = str(c.get("model", "")).split("/")[-1]
    quant = c.get("quant", "none") or "none"
    # Engine settings that change performance; None for the HF baselines, which have no such knobs.
    knobs = (c.get("block_size"), c.get("kv_gib"), c.get("max_num_batched_tokens"))
    if bench == "baseline_hf":
        system = f"HF {c.get('mode')}"
        conc = c.get("effective_batch")
        return ("offline", system, conc, dtype, workload, None, commit, model, "none", None)
    if bench == "engine":
        return ("offline", "Engine", c.get("max_num_seqs"), dtype, workload, None, commit, model, quant, knobs)
    if bench.startswith("online_"):
        engine = bench == "online_engine"
        return ("online", "Engine" if engine else "HF static", c.get("max_concurrency"), dtype, workload,
                c.get("rate"), commit, model, quant if engine else "none", knobs if engine else None)
    return None


def knobs_label(knobs) -> str:
    """'bs16 · kv 0.5 GiB' for engine rows, '—' for HF rows."""
    if not knobs or knobs[0] is None:
        return "—"
    bs, kv, _ = knobs
    return f"bs{bs} · kv {kv:g} GiB" if kv is not None else f"bs{bs}"


def fmt(values: List[float], key: str) -> str:
    if key == "wasted_fraction":
        values = [v * 100 for v in values]
    mean = statistics.fmean(values)
    digits = 1 if key == "wasted_fraction" or mean >= 100 else 2
    unit = "%" if key == "wasted_fraction" else ""
    if len(values) == 1:
        return f"{mean:.{digits}f}{unit}"
    return f"{mean:.{digits}f}{unit} ({min(values):.{digits}f}–{max(values):.{digits}f})"


def load(paths: Iterable[Path], since: str, dtype: Optional[str], kind: Optional[str]) -> Dict[Tuple, List[dict]]:
    groups: Dict[Tuple, List[dict]] = defaultdict(list)
    for p in sorted(paths):
        if since and stamp(p)[:len(since)] < since:
            continue
        d = json.loads(p.read_text())
        if d.get("dev_only"):
            continue
        key = group_key(d)
        if key is None or (dtype and key[3] != dtype) or (kind and key[0] != kind):
            continue
        d["_file"] = p.name
        groups[key].append(d)
    return groups


def table(groups: Dict[Tuple, List[dict]], kind: str) -> str:
    cols = OFFLINE_COLS if kind == "offline" else ONLINE_COLS
    head = ["System", "Model", "Weights", "Concurrency", "dtype", "Engine settings", "Commit"]
    head += ["Rate req/s"] if kind == "online" else []
    head += ["Runs"] + [label for _, label in cols]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    keys = sorted((k for k in groups if k[0] == kind),
                  key=lambda k: (str(k[4]), k[7], k[8], k[3], k[5] or 0, k[2] or 0, k[1], str(k[9]), k[6]))
    for k in keys:
        runs = groups[k]
        row = [k[1], k[7], k[8], str(k[2]), k[3], knobs_label(k[9]), k[6]] + ([f"{k[5]:g}"] if kind == "online" else [])
        row.append(str(len(runs)))
        row += [fmt([r["metrics"][key] for r in runs], key) for key, _ in cols]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(RESULTS))
    ap.add_argument("--since", default="", help="YYYYMMDD[HHMMSS]: ignore older result files")
    ap.add_argument("--dtype", choices=["float16", "float32"])
    ap.add_argument("--kind", choices=["offline", "online"])
    ap.add_argument("--files", action="store_true", help="also list the files in each group")
    args = ap.parse_args(argv)

    groups = load(Path(args.dir).glob("*.json"), args.since, args.dtype, args.kind)
    if not groups:
        print("no matching results")
        return 1
    for kind in ("offline", "online"):
        if any(k[0] == kind for k in groups):
            workloads = sorted({str(k[4]) for k in groups if k[0] == kind})
            print(f"\n## {kind} (workload: requests, prompt len, min/max new, seed = {', '.join(workloads)})\n")
            print(table(groups, kind))
    if args.files:
        print()
        for k, runs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            print(f"{k[1]} {k[7]} {k[8]} c={k[2]} {k[3]} {knobs_label(k[9])} @{k[6]}" + (f" rate={k[5]:g}" if k[5] else "") + ": "
                  + ", ".join(r["_file"] for r in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
