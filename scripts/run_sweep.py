"""Run the week-8 comparison benchmarks on the GPU machine, one setting changed at a time.

    python scripts/run_sweep.py --dry-run            # list the runs and the estimated time, run nothing
    python scripts/run_sweep.py                      # all plans (~40 min on the GTX 1650)
    python scripts/run_sweep.py --plan block,int8    # some plans

Plans (Qwen2.5-0.5B, fp32, the standard 64-request workload, unless stated):
  block  engine at 32 requests at once, KV block size 8 / 16 / 32            - 3 runs each
  conc   engine and naive HF at 1, 2, 4, 8, 16, 32, 64 requests at once      - 1 run each
  int8   engine at 32 at once: 0.5B int8, 1.5B int8, 1.5B fp16 (0.1 GiB pool) - 3 runs each
  repeat engine at 32 at once: 0.5B fp32 and 1.5B int8, alternating            - 6 runs each
         (run-to-run variation, with the GPU's clocks and temperature recorded in every result)
  headline  naive HF static and engine at 8 and 32 at once (the README headline)  - 3 runs each
  int8small engine at 32 at once: 0.5B fp32 and 0.5B int8                         - 3 runs each

Each run is a separate process (benchmarks/engine_bench.py or baseline_hf.py), so every one writes its own
JSON to results/ exactly as when run by hand. Repeats are interleaved in rounds (A B C, A B C, ...) so slow
drift in the machine spreads across configurations instead of landing on one.

Guards, because a result is only as good as the conditions it ran in:
  * refuses to start if tracked files differ from the commit (results would be stamped '-dirty');
  * refuses to start if the GPU already has more than 600 MiB in use (another program is on it) - --force skips this;
  * refuses to start, and stops before the next run, while any other Python process is running: an idle server
    or another app cost the 0.5B engine up to 25% of its throughput while using no GPU (BENCHMARKING §14.4);
  * a failed run (e.g. out of memory) is reported and the sweep continues; the exit code is 1 if any run failed.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
M05, M15 = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"

# (label, module, args, estimated seconds on the GTX 1650 including model load)
Run = Tuple[str, str, List[str], int]


def engine(label: str, conc: int, est: int, *extra: str) -> Run:
    return (label, "benchmarks.engine_bench", ["--max-num-seqs", str(conc), "--dtype", "float32", *extra], est)


def plans() -> Dict[str, Tuple[int, List[Run]]]:
    """{plan: (repeats, [distinct runs])}."""
    block = [engine(f"engine bs{bs}", 32, 45, "--block-size", str(bs)) for bs in (8, 16, 32)]
    conc_est = {1: 300, 2: 170, 4: 100, 8: 70, 16: 50, 32: 45, 64: 45}
    conc = []
    for c in (1, 2, 4, 8, 16, 32, 64):
        conc.append(engine(f"engine c{c}", c, conc_est[c]))
        conc.append((f"HF static c{c}", "benchmarks.baseline_hf",
                     ["--mode", "static", "--batch-size", str(c), "--dtype", "float32"], conc_est[c] + 20))
    int8 = [engine("0.5B int8", 32, 45, "--quant", "int8"),
            engine("1.5B int8", 32, 110, "--quant", "int8", "--model", M15),
            ("1.5B fp16 kv0.1", "benchmarks.engine_bench",
             ["--max-num-seqs", "32", "--dtype", "float16", "--kv-gib", "0.1", "--model", M15], 320)]
    repeat = [engine("0.5B fp32", 32, 45), engine("1.5B int8", 32, 110, "--quant", "int8", "--model", M15)]
    headline = [("HF static c8", "benchmarks.baseline_hf",
                 ["--mode", "static", "--batch-size", "8", "--dtype", "float32"], 90),
                ("HF static c32", "benchmarks.baseline_hf",
                 ["--mode", "static", "--batch-size", "32", "--dtype", "float32"], 55),
                engine("engine c8", 8, 70), engine("engine c32", 32, 45)]
    int8small = [engine("0.5B fp32", 32, 45), engine("0.5B int8", 32, 45, "--quant", "int8")]
    return {"block": (3, block), "conc": (1, conc), "int8": (3, int8), "repeat": (6, repeat),
            "headline": (3, headline), "int8small": (3, int8small)}


def schedule(selected: List[str], repeats: Optional[int] = None) -> List[Run]:
    """Runs in execution order: for each plan, round 1 of every run, then round 2, ..."""
    table = plans()
    order: List[Run] = []
    for name in selected:
        reps, runs = table[name]
        for _ in range(repeats or reps):
            order.extend(runs)
    return order


def tracked_changes(run: Callable = subprocess.run) -> str:
    """Tracked files that differ from HEAD ('' when clean)."""
    out = run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def gpu_mib_used(run: Callable = subprocess.run) -> Optional[int]:
    if not shutil.which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
              capture_output=True, text=True)
    try:
        return int(out.stdout.split()[0])
    except (IndexError, ValueError):
        return None


def other_pythons(run: Callable = subprocess.run, system: Optional[str] = None,
                  mine: Optional[set] = None) -> List[str]:
    """Python processes other than this one and its launcher, as 'name (pid N)'."""
    system = system or platform.system()
    mine = mine if mine is not None else {os.getpid(), os.getppid()}
    found = []
    try:
        if system == "Windows":
            out = run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=20).stdout
            for line in out.splitlines():
                parts = [p.strip('"') for p in line.split('","')]
                if len(parts) > 1 and parts[0].lower().startswith("python") and parts[1].isdigit():
                    if int(parts[1]) not in mine:
                        found.append(f"{parts[0]} (pid {parts[1]})")
        else:
            out = run(["ps", "-A", "-o", "pid=,comm="], capture_output=True, text=True, timeout=20).stdout
            for line in out.splitlines():
                pid, _, comm = line.strip().partition(" ")
                name = comm.strip().rsplit("/", 1)[-1]
                if pid.isdigit() and name.lower().startswith("python") and int(pid) not in mine:
                    found.append(f"{name} (pid {pid})")
    except (OSError, subprocess.SubprocessError):
        return []
    return found


def main(argv: Optional[List[str]] = None, run: Callable = subprocess.run) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", default="block,conc,int8",
                    help="comma-separated: block, conc, int8, repeat, headline, int8small")
    ap.add_argument("--repeats", type=int, help="override the number of rounds for every plan")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if the GPU is already in use")
    args = ap.parse_args(argv)

    selected = [p.strip() for p in args.plan.split(",") if p.strip()]
    unknown = [p for p in selected if p not in plans()]
    if unknown:
        ap.error(f"unknown plan(s) {unknown}; choose from {sorted(plans())}")
    order = schedule(selected, args.repeats)
    total = sum(r[3] for r in order)
    print(f"{len(order)} runs, about {total / 60:.0f} min on the GTX 1650")
    for i, (label, module, a, _) in enumerate(order, 1):
        print(f"  {i:2d}. {label:18s} python -m {module} {' '.join(a)}")
    if args.dry_run:
        return 0

    dirty = tracked_changes(run)
    if dirty:
        print("Refusing to start: tracked files differ from the commit, so results would be '-dirty':\n" + dirty)
        return 2
    used = gpu_mib_used(run)
    if used is not None and used > 600 and not args.force:
        print(f"Refusing to start: the GPU already has {used} MiB in use. Close other programs "
              "(check `nvidia-smi` and `Get-Process python`), or pass --force.")
        return 2

    others = other_pythons(run)
    if others and not args.force:
        print("Refusing to start: other Python processes are running (a server, a notebook, another app?):\n  "
              + "\n  ".join(others) + "\nStop them (Get-Process python; Stop-Process -Id ...), or pass --force.")
        return 2

    failed = []
    start = time.time()
    for i, (label, module, a, _) in enumerate(order, 1):
        if not args.force:
            others = other_pythons(run)
            if others:
                print(f"\nStopped before run {i}: another Python process started: {', '.join(others)}. "
                      "Results so far are kept; stop it and run the remaining plans again.")
                return 3
        print(f"\n[{i}/{len(order)}] {label}  ({(time.time() - start) / 60:.1f} min elapsed)", flush=True)
        rc = run([sys.executable, "-m", module, *a], cwd=ROOT).returncode
        if rc != 0:
            print(f"  FAILED with exit code {rc}")
            failed.append(label)
    print(f"\nDone in {(time.time() - start) / 60:.1f} min: {len(order) - len(failed)} ok, {len(failed)} failed"
          + (f" ({', '.join(failed)})" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
