"""Draw the project's headline charts from the JSON files in results/ - and only from them.

    python scripts/make_plots.py                 # writes plots/*.png and plots/SOURCES.md
    python scripts/make_plots.py --out /tmp/p    # somewhere else

Three charts:
  engine_vs_hf.png  offline throughput, engine vs naive HF, at 8 and 32 requests at once (fp32, Qwen2.5-0.5B)
  ttft_vs_rate.png  median time to first token as the request rate rises: engine, engine over HTTP, naive HF
  int8.png          INT8 weights vs unquantized: weight memory, perplexity, throughput (0.5B and 1.5B)
  block_size.png    engine throughput at KV block size 8 / 16 / 32            (week-8 sweep, drawn once it exists)
  concurrency.png   throughput vs requests at once, engine and naive HF       (week-8 sweep, drawn once it exists)

Which runs feed a chart is decided by rules, not by hand:
  * runs are grouped exactly as scripts/summarize_results.py groups them (same configuration AND same commit);
  * for each bar, the group with the most runs wins, then the newest - so a 3-run mean beats a single run;
  * for single-run measurements (online, server, quality), the newest matching file wins - except that the
    in-process engine and naive-HF time-to-first-token lines come from one commit that measured both;
  * a curve (block size, concurrency) takes all its points from ONE commit - the commit that measured the most
    points, then the newest - so runs from different code never share a line.
Every number drawn, with the files and commits behind it, is written to SOURCES.md next to the images.
A chart whose data is missing is skipped with a message, never drawn with made-up values.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_results import group_key, load, stamp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAIN_MODEL = "Qwen2.5-0.5B-Instruct"
BIG_MODEL = "Qwen2.5-1.5B-Instruct"

# Validated categorical slots 1-3 (dataviz reference palette, light surface): blue, orange, aqua.
# Colour follows the entity: engine / int8 = blue, naive HF / unquantized = orange, HTTP server = aqua.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ----------------------------------------------------------------------------- selection (pure)
DEFAULT_BLOCK = 16  # the engine's default; headline bars only use runs at this block size


def pick_group(groups: Dict[Tuple, List[dict]], *, system: str, conc: int, dtype: str, model: str,
               quant: str = "none", block_size: Optional[int] = DEFAULT_BLOCK) -> Optional[Tuple[Tuple, List[dict]]]:
    """The offline group for one bar: most runs first, then the newest file.

    Engine groups must also match `block_size`, so a block-size comparison run can never stand in
    for the default configuration. The KV pool size may differ (the fp16 1.5B run needed a smaller pool).
    """
    cands = [(k, runs) for k, runs in groups.items()
             if k[0] == "offline" and k[1] == system and k[2] == conc and k[3] == dtype
             and k[7] == model and k[8] == quant
             and (k[9] is None or block_size is None or k[9][0] == block_size)]
    if not cands:
        return None
    return max(cands, key=lambda kr: (len(kr[1]), max(r["_file"] for r in kr[1])))


def summary(runs: List[dict], metric: str) -> dict:
    vals = [r["metrics"][metric] for r in runs]
    return {"mean": statistics.fmean(vals), "min": min(vals), "max": max(vals), "n": len(vals),
            "preemptions": [r.get("engine_stats", {}).get("preemptions") for r in runs],
            "values": [r["metrics"][metric] for r in sorted(runs, key=lambda r: r["_file"])],
            "files": sorted(r["_file"] for r in runs),
            "commits": sorted({str(r.get("git_commit", "?")).replace("-dirty", "") for r in runs})}


def offline_data(groups) -> Dict[int, Dict[str, dict]]:
    """{concurrency: {"HF static": summary, "Engine": summary}} for fp32 Qwen2.5-0.5B, when both exist.

    Both bars of a pair come from ONE commit, so a ratio never compares different code. Among commits that
    measured both systems at the default engine settings, the one whose smaller group has the most runs wins,
    then the most runs in total, then the newest.
    """
    out = {}
    for conc in (8, 32):
        by_commit: Dict[str, Dict[str, List[dict]]] = {}
        for k, runs in groups.items():
            if (k[0] == "offline" and k[2] == conc and k[3] == "float32" and k[7] == MAIN_MODEL
                    and k[8] == "none" and k[1] in ("HF static", "Engine")
                    and (k[9] is None or (k[9][0] == DEFAULT_BLOCK and k[9][1] == 0.5))):
                by_commit.setdefault(k[6], {})[k[1]] = runs
        pairs = {c: row for c, row in by_commit.items() if len(row) == 2}
        if not pairs:
            continue
        best = max(pairs.values(), key=lambda row: (min(len(v) for v in row.values()),
                                                    sum(len(v) for v in row.values()),
                                                    max(r["_file"] for v in row.values() for r in v)))
        out[conc] = {system: summary(best[system], "output_throughput_tok_s") for system in ("HF static", "Engine")}
    return out


def curve_data(groups, *, systems: Tuple[str, ...], vary: str, dtype: str = "float32",
               model: str = MAIN_MODEL, conc: Optional[int] = None) -> Dict:
    """Points of one curve family, all from a single commit.

    vary="block": engine at `conc` requests at once, x = KV block size.
    vary="conc":  each system at the default block size (HF has none), x = requests at once.
    Returns {"commit": c, "series": {system: {x: summary}}}; a system with fewer than 3 points is left out,
    and {} is returned when no system has 3.
    """
    by_commit: Dict[str, Dict[str, Dict[int, List[dict]]]] = {}
    for k, runs in groups.items():
        if k[0] != "offline" or k[1] not in systems or k[3] != dtype or k[7] != model or k[8] != "none":
            continue
        knobs = k[9]
        if vary == "block":
            if k[2] != conc or not knobs or knobs[1] != 0.5:
                continue
            x = knobs[0]
        else:
            if knobs and (knobs[0] != DEFAULT_BLOCK or knobs[1] != 0.5):
                continue
            x = k[2]
        by_commit.setdefault(k[6], {}).setdefault(k[1], {})[x] = runs
    if not by_commit:
        return {}
    def score(item):
        commit, series = item
        return (sum(len(pts) for pts in series.values()),
                max(r["_file"] for pts in series.values() for runs in pts.values() for r in runs))
    commit, series = max(by_commit.items(), key=score)
    series = {sys_: pts for sys_, pts in series.items() if len(pts) >= 3}   # a line needs 3+ points
    if not series:
        return {}
    return {"commit": commit, "series": {sys_: {x: summary(runs, "output_throughput_tok_s")
                                                for x, runs in sorted(pts.items())}
                                         for sys_, pts in series.items()}}


def _newest(files: List[Tuple[Path, dict]]) -> Dict:
    """Keep the newest file per key (files are (path, json) with a '_key')."""
    best: Dict = {}
    for p, d in files:
        k = d["_key"]
        if k not in best or stamp(p) > stamp(best[k][0]):
            best[k] = (p, d)
    return best


def online_data(docs: List[Tuple[Path, dict]]) -> Dict[str, List[dict]]:
    """{series: [points sorted by offered rate]} - median TTFT for engine, naive HF and the HTTP server."""
    tagged = []
    for p, d in docs:
        c, bench = d.get("config", {}), d.get("benchmark", "")
        model = str(c.get("model", "")).split("/")[-1]
        dtype = str(c.get("dtype", "")).replace("torch.", "")
        if d.get("dev_only") or model != MAIN_MODEL or dtype != "float32":
            continue
        if bench in ("online_engine", "online_hf") and (c.get("quant") or "none") == "none":
            series = "Engine (in-process)" if bench == "online_engine" else "Naive HF server"
        elif bench == "server_load" and not c.get("cancel_fraction"):
            series = "Engine over HTTP"
        else:
            continue
        d = dict(d, _key=(series, c.get("rate")))
        tagged.append((p, d))
    # The engine and naive-HF lines are compared with each other, so both come from ONE commit: the newest
    # commit that measured both (the 0.5B engine's speed varies between sessions, BENCHMARKING §14.4).
    pair = ("Engine (in-process)", "Naive HF server")
    commit_of = lambda d: str(d.get("git_commit", "?")).replace("-dirty", "")  # noqa: E731
    both = [c for c in {commit_of(d) for _, d in tagged if d["_key"][0] == pair[0]}
            if any(commit_of(d) == c and d["_key"][0] == pair[1] for _, d in tagged)]
    if both:
        newest = max(both, key=lambda c: max(stamp(p) for p, d in tagged if commit_of(d) == c))
        tagged = [(p, d) for p, d in tagged if d["_key"][0] not in pair or commit_of(d) == newest]
    out: Dict[str, List[dict]] = {}
    for (series, _), (p, d) in sorted(_newest(tagged).items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
        m = d["metrics"]
        out.setdefault(series, []).append({
            "rate": m["offered_rate_req_s"], "ttft_p50_s": m["ttft_p50_s"], "file": p.name,
            "commit": str(d.get("git_commit", "?")),
            "server_commit": d.get("config", {}).get("server_git_commit")})
    for pts in out.values():
        pts.sort(key=lambda x: x["rate"])
    return out


def quality_data(docs: List[Tuple[Path, dict]]) -> Dict[Tuple[str, str], dict]:
    """{(model, "int8"|"none"): newest quant_eval result}."""
    tagged = []
    for p, d in docs:
        if d.get("benchmark") != "quant_eval" or d.get("dev_only"):
            continue
        c = d["config"]
        tagged.append((p, dict(d, _key=(str(c["model"]).split("/")[-1], c.get("quant") or "none"))))
    return {k: dict(d, _file=p.name) for k, (p, d) in _newest(tagged).items()}


def int8_data(groups, quality) -> Dict[str, dict]:
    """Per model: reference (fp32 for 0.5B, fp16 for 1.5B) and int8 - memory, perplexity, throughput."""
    plan = {MAIN_MODEL: ("float32", "0.5B"), BIG_MODEL: ("float16", "1.5B")}
    out = {}
    for model, (ref_dtype, label) in plan.items():
        q_ref, q_int8 = quality.get((model, "none")), quality.get((model, "int8"))
        t_ref = pick_group(groups, system="Engine", conc=32, dtype=ref_dtype, model=model)
        t_int8 = pick_group(groups, system="Engine", conc=32, dtype="float32", model=model, quant="int8")
        if not all((q_ref, q_int8, t_ref, t_int8)):
            continue
        out[label] = {
            "ref_dtype": ref_dtype,
            "ref": {"weights_gib": q_ref["memory"]["weights_gib"], "perplexity": q_ref["quality"]["perplexity"],
                    "quality_file": q_ref["_file"], "throughput": summary(t_ref[1], "output_throughput_tok_s"),
                    "kv_pool_gib": t_ref[1][-1]["config"].get("kv_gib")},
            "int8": {"weights_gib": q_int8["memory"]["weights_gib"], "perplexity": q_int8["quality"]["perplexity"],
                     "quality_file": q_int8["_file"], "throughput": summary(t_int8[1], "output_throughput_tok_s"),
                     "kv_pool_gib": t_int8[1][-1]["config"].get("kv_gib")},
        }
    return out


# ----------------------------------------------------------------------------- drawing
def _style(ax, ylabel: str):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK2)


def _titles(ax, title: str, subtitle: str):
    ax.set_title(title, color=INK, loc="left", fontsize=12, pad=24 + 11 * subtitle.count("\n"))
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=INK2, fontsize=8.5, va="bottom")


def _legend_below(fig, labels, colors, ncol=2):
    import matplotlib.pyplot as plt
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], labels=labels, frameon=False,
               loc="lower center", ncol=ncol, fontsize=9, labelcolor=INK2)


def _bar(ax, x, h, w, color, lo=None, hi=None):
    ax.bar(x, h, w, color=color, edgecolor="white", linewidth=2, zorder=2)
    if lo is not None and hi is not None and hi > lo:
        ax.errorbar(x, h, yerr=[[h - lo], [hi - h]], fmt="none", ecolor=INK2, elinewidth=1, capsize=4, zorder=3)


def draw_engine_vs_hf(data, path: Path):
    import matplotlib.pyplot as plt
    concs = sorted(data)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    w = 0.36
    top = max(s["max"] for row in data.values() for s in row.values())
    for i, conc in enumerate(concs):
        for j, (system, color) in enumerate((("HF static", ORANGE), ("Engine", BLUE))):
            s = data[conc][system]
            x = i + (j - 0.5) * w
            _bar(ax, x, s["mean"], w, color, s["min"], s["max"])
            ax.text(x, s["max"] + top * 0.02, f"{s['mean']:.0f}", ha="center", va="bottom", color=INK, fontsize=9)
        ratio = data[conc]["Engine"]["mean"] / data[conc]["HF static"]["mean"]
        pair_top = max(data[conc][s]["max"] for s in data[conc])
        ax.text(i, pair_top + top * 0.12, f"engine {ratio:.2f}× faster", ha="center", color=INK, fontsize=10,
                fontweight="bold")
    ax.set_xticks(range(len(concs)), [f"{c} requests at once" for c in concs])
    ax.set_ylim(0, top * 1.25)
    _style(ax, "output tokens / s")
    n = {s["n"] for row in data.values() for s in row.values()}
    _titles(ax, "Offline throughput: engine vs naive HF generate()",
            f"Qwen2.5-0.5B, fp32, GTX 1650, 64 requests · mean of {'/'.join(map(str, sorted(n)))} runs, "
            "whiskers = min–max")
    _legend_below(fig, ["Naive HF (static batches)", "Engine (continuous batching)"], [ORANGE, BLUE])
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def draw_ttft(data, path: Path):
    import matplotlib.pyplot as plt
    colors = {"Engine (in-process)": BLUE, "Engine over HTTP": AQUA, "Naive HF server": ORANGE}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    import math
    ends = []
    for series, pts in data.items():
        xs, ys = [p["rate"] for p in pts], [p["ttft_p50_s"] for p in pts]
        ax.plot(xs, ys, color=colors[series], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ends.append([math.log10(ys[-1]), series, xs[-1]])
    ends.sort()
    for a, b in zip(ends, ends[1:]):          # keep end labels at least 0.09 decades apart
        if b[0] - a[0] < 0.09:
            mid = (a[0] + b[0]) / 2
            a[0], b[0] = mid - 0.045, mid + 0.045
    for y, series, x in ends:
        ax.text(x + 0.08, 10 ** y, series, color=INK, fontsize=9, va="center")
    ax.set_yscale("log")
    ax.set_xlabel("offered load (requests / s)", color=INK2)
    all_x = [p["rate"] for pts in data.values() for p in pts]
    ax.set_xlim(min(all_x) - 0.15, max(all_x) + 1.1)
    _style(ax, "median time to first token (s, log scale)")
    commits = {sr: sorted({p["commit"] for p in pts}) for sr, pts in data.items()}
    pair = sorted(set(commits.get("Engine (in-process)", [])) | set(commits.get("Naive HF server", [])))
    http = commits.get("Engine over HTTP", [])
    where = f"engine and HF: commit {', '.join(pair)}" + (f"; over HTTP: commit {', '.join(http)}" if http else "")
    _titles(ax, "Time to first token as requests arrive faster",
            "Qwen2.5-0.5B, fp32, GTX 1650, 64 Poisson arrivals per point · one run per point\n" + where)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_int8(data, path: Path):
    import matplotlib.pyplot as plt
    labels = sorted(data)  # "0.5B", "1.5B"
    panels = [("Weight memory (GiB)", lambda e: e["weights_gib"], "{:.2f}", None),
              ("WikiText-2 perplexity (lower is better)", lambda e: e["perplexity"], "{:.2f}", None),
              ("Throughput, 32 at once (tok/s)", lambda e: e["throughput"]["mean"], "{:.0f}", "throughput")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), dpi=150)
    w = 0.36
    for ax, (title, get, fmt, spread) in zip(axes, panels):
        top = max(get(data[m][k]) if not spread else data[m][k]["throughput"]["max"]
                  for m in labels for k in ("ref", "int8"))
        for i, m in enumerate(labels):
            for j, (k, color) in enumerate((("ref", ORANGE), ("int8", BLUE))):
                e, x = data[m][k], i + (j - 0.5) * w
                v = get(e)
                lo = e["throughput"]["min"] if spread else None
                hi = e["throughput"]["max"] if spread else None
                _bar(ax, x, v, w, color, lo, hi)
                ax.text(x, (hi or v) + top * 0.02, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=8.5)
                tag = data[m]["ref_dtype"].replace("float", "fp") if k == "ref" else "int8"
                ax.text(x, top * -0.03, tag, ha="center", va="top", color=INK2, fontsize=8)
        ax.set_xticks(range(len(labels)), [f"Qwen2.5-{m}" for m in labels])
        ax.tick_params(axis="x", pad=16, labelcolor=INK, labelsize=9)
        ax.set_ylim(0, top * 1.15)
        _style(ax, "")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    _legend_below(fig, ["unquantized (fp32 for 0.5B, fp16 for 1.5B)", "int8 weights, fp32 compute"], [ORANGE, BLUE])
    fig.suptitle("INT8 weights on a 4 GB GTX 1650", color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def draw_block(data, path: Path):
    import matplotlib.pyplot as plt
    pts = data["series"]["Engine"]
    xs = list(pts)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    top = max(s["max"] for s in pts.values())
    for i, x in enumerate(xs):
        s = pts[x]
        _bar(ax, i, s["mean"], 0.55, BLUE)
        vals = s["values"]                                     # every run, so an outlier stays visible
        offs = [(j - (len(vals) - 1) / 2) * 0.08 for j in range(len(vals))]
        ax.scatter([i + o for o in offs], vals, s=30, color=INK, edgecolor="white", linewidth=1.5, zorder=4)
        ax.text(i, s["max"] + top * 0.03, f"mean {s['mean']:.0f}", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(range(len(xs)), [f"{x} tokens" for x in xs])
    ax.set_xlabel("KV cache block size", color=INK2)
    ax.set_ylim(0, top * 1.15)
    _style(ax, "output tokens / s")
    n = sorted({s["n"] for s in pts.values()})
    _titles(ax, "Engine throughput by KV block size",
            f"Qwen2.5-0.5B, fp32, 32 at once, 0.5 GiB pool, commit {data['commit']}\n"
            f"bar = mean of {'/'.join(map(str, n))} runs, dots = each run")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_concurrency(data, path: Path):
    import matplotlib.pyplot as plt
    colors = {"Engine": BLUE, "HF static": ORANGE}
    names = {"Engine": "Engine (continuous batching)", "HF static": "Naive HF (static batches)"}
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for system, pts in data["series"].items():
        xs, ys = list(pts), [s["mean"] for s in pts.values()]
        ax.plot(xs, ys, color=colors.get(system, AQUA), linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.text(xs[-1] * 1.12, ys[-1], names.get(system, system), color=INK, fontsize=9, va="center")
    all_x = sorted({x for pts in data["series"].values() for x in pts})
    ax.set_xscale("log", base=2)
    ax.set_xticks(all_x, [str(x) for x in all_x])
    ax.set_xlim(all_x[0] / 1.3, all_x[-1] * 4)
    ax.set_xlabel("requests at once (engine: max running; HF: batch size)", color=INK2)
    ax.set_ylim(bottom=0)
    _style(ax, "output tokens / s")
    multi = {x: st["n"] for pts in data["series"].values() for x, st in pts.items() if st["n"] > 1}
    ns = sorted({n for pts in data["series"].values() for st in pts.values() for n in [st["n"]] if n > 1})
    runs_note = "one run per point" + (
        f", except at {', '.join(map(str, sorted(multi)))} (means of {ns[0]}–{ns[-1]} runs)"
        if multi and ns[0] != ns[-1] else f", except at {', '.join(map(str, sorted(multi)))} (means of {ns[0]} runs)"
        if multi else "")
    _titles(ax, "Throughput as more requests run at once",
            f"Qwen2.5-0.5B, fp32, GTX 1650, 64 requests, commit {data['commit']}\n{runs_note}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------- sources
def curve_sources(title: str, xname: str, data: Dict) -> List[str]:
    L = [f"## {title} — output tok/s, commit {data['commit']}", "",
         f"| System | {xname} | Mean | Min–max | Runs | Files |", "|---|---|---|---|---|---|"]
    for system, pts in data["series"].items():
        for x, s in pts.items():
            L.append(f"| {system} | {x} | {s['mean']:.1f} | {s['min']:.1f}–{s['max']:.1f} | {s['n']} | "
                     f"{', '.join(s['files'])} |")
    return L + [""]


def sources_md(off, onl, i8, blk=None, cnc=None) -> str:
    L = ["# Plot sources", "",
         "Generated by `scripts/make_plots.py` from `results/`. Every value in the charts is listed here with",
         "the files and commits it came from. Regenerate with `python scripts/make_plots.py`.", ""]
    if off:
        L += ["## engine_vs_hf.png — offline throughput (output tok/s)", "",
              "| Requests at once | System | Mean | Min–max | Runs | Commit | Files |", "|---|---|---|---|---|---|---|"]
        for conc, row in sorted(off.items()):
            for system, s in row.items():
                L.append(f"| {conc} | {system} | {s['mean']:.1f} | {s['min']:.1f}–{s['max']:.1f} | {s['n']} | "
                         f"{', '.join(s['commits'])} | {', '.join(s['files'])} |")
        L.append("")
    if onl:
        L += ["## ttft_vs_rate.png — median time to first token", "",
              "| Series | Offered req/s | TTFT p50 (s) | Commit | File |", "|---|---|---|---|---|"]
        for series, pts in onl.items():
            for p in pts:
                commit = p["commit"] + (f" (server {p['server_commit']})" if p.get("server_commit") else "")
                L.append(f"| {series} | {p['rate']:.3f} | {p['ttft_p50_s']:.3f} | {commit} | {p['file']} |")
        L.append("")
    if i8:
        L += ["## int8.png — INT8 weights vs unquantized", "",
              "| Model | Weights | Weight GiB | Perplexity | tok/s (runs, min–max) | KV pool GiB | Quality file | Speed files |",
              "|---|---|---|---|---|---|---|---|"]
        for m, d in sorted(i8.items()):
            for k in ("ref", "int8"):
                e, t = d[k], d[k]["throughput"]
                name = d["ref_dtype"].replace("float", "fp") if k == "ref" else "int8"
                L.append(f"| {m} | {name} | {e['weights_gib']:.3f} | {e['perplexity']:.2f} | {t['mean']:.1f} ({t['n']}, "
                         f"{t['min']:.1f}–{t['max']:.1f}) | {e['kv_pool_gib']} | {e['quality_file']} | {', '.join(t['files'])} |")
        L.append("")
        for m, d in sorted(i8.items()):
            for k in ("ref", "int8"):
                pre = [p for p in d[k]["throughput"]["preemptions"] if p is not None]
                if pre and max(pre) > 0:
                    name = d["ref_dtype"].replace("float", "fp") if k == "ref" else "int8"
                    L.append(f"- {m} {name}: KV pool {d[k]['kv_pool_gib']} GiB; preemptions per run: "
                             f"{', '.join(map(str, pre))}.")
        L.append("")
    if blk:
        L += curve_sources("block_size.png", "Block size", blk)
    if cnc:
        L += curve_sources("concurrency.png", "Requests at once", cnc)
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "plots")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")

    paths = sorted(args.results.glob("*.json"))
    groups = load(paths, "", None, None)
    docs = [(p, json.loads(p.read_text())) for p in paths]
    off, onl = offline_data(groups), online_data(docs)
    i8 = int8_data(groups, quality_data(docs))
    blk = curve_data(groups, systems=("Engine",), vary="block", conc=32)
    cnc = curve_data(groups, systems=("Engine", "HF static"), vary="conc")

    args.out.mkdir(parents=True, exist_ok=True)
    drawn = []
    for name, data, draw in (("engine_vs_hf.png", off, draw_engine_vs_hf), ("ttft_vs_rate.png", onl, draw_ttft),
                             ("int8.png", i8, draw_int8), ("block_size.png", blk, draw_block),
                             ("concurrency.png", cnc, draw_concurrency)):
        if data:
            draw(data, args.out / name)
            drawn.append(name)
        else:
            print(f"skipped {name}: no matching results")
    (args.out / "SOURCES.md").write_text(sources_md(off, onl, i8, blk, cnc), encoding="utf-8")
    print(f"wrote {', '.join(drawn) or 'no charts'} and SOURCES.md to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
