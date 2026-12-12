"""scripts/make_plots.py: which result files feed each chart. Synthetic results only; no GPU, no model."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_plots as mp  # noqa: E402
from summarize_results import load  # noqa: E402

M05, M15 = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
WORK = dict(num_requests=64, prompt_len=128, min_new=16, max_new=256, seed=0)


def offline(bench, tok_s, commit="aaa", conc=32, dtype="float32", model=M05, quant=None, kv=0.5, bs=16):
    c = dict(WORK, model=model, dtype=f"torch.{dtype}", kv_gib=kv, block_size=bs)
    if bench == "engine":
        c.update(max_num_seqs=conc, quant=quant or "none")
    else:
        c.update(mode="static", effective_batch=conc)
    return {"benchmark": bench, "git_commit": commit, "config": c,
            "metrics": {"output_throughput_tok_s": tok_s, "latency_p50_s": 1, "latency_p95_s": 2,
                        "wasted_fraction": 0}}


def online(bench, rate, ttft, **extra):
    c = dict(WORK, model=M05, dtype="torch.float32", rate=rate, max_concurrency=32, **extra)
    return {"benchmark": bench, "git_commit": "bbb", "config": c,
            "metrics": {"offered_rate_req_s": rate * 0.787, "ttft_p50_s": ttft}}


def quality(model, quant, weights, ppl):
    return {"benchmark": "quant_eval", "git_commit": "ccc", "config": {"model": model, "quant": quant},
            "memory": {"weights_gib": weights}, "quality": {"perplexity": ppl}}


def write(tmp_path, files):
    for name, doc in files.items():
        (tmp_path / name).write_text(json.dumps(doc))
    return sorted(tmp_path.glob("*.json"))


def docs(paths):
    return [(p, json.loads(p.read_text())) for p in paths]


def test_bar_uses_the_group_with_most_runs_then_the_newest(tmp_path):
    paths = write(tmp_path, {
        "engine_20261201-100000.json": offline("engine", 400.0, commit="old"),        # newest single run...
        "engine_20261101-100000.json": offline("engine", 300.0, commit="three"),
        "engine_20261101-110000.json": offline("engine", 330.0, commit="three"),
        "engine_20261101-120000.json": offline("engine", 360.0, commit="three"),      # ...loses to 3 runs
        "engine_20261102-100000.json": offline("engine", 999.0, commit="three", dtype="float16"),
        # a newer 3-run block-size comparison must not replace the default-configuration bar
        "engine_20261202-100000.json": offline("engine", 111.0, commit="ablate", bs=8),
        "engine_20261202-110000.json": offline("engine", 111.0, commit="ablate", bs=8),
        "engine_20261202-120000.json": offline("engine", 111.0, commit="ablate", bs=8),
    })
    key, runs = mp.pick_group(load(paths, "", None, None), system="Engine", conc=32, dtype="float32",
                              model="Qwen2.5-0.5B-Instruct")
    s = mp.summary(runs, "output_throughput_tok_s")
    assert (s["n"], s["mean"], s["min"], s["max"], s["commits"]) == (3, 330.0, 300.0, 360.0, ["three"])


def test_offline_chart_needs_both_systems_at_a_concurrency(tmp_path):
    paths = write(tmp_path, {
        "engine_20261101-100000.json": offline("engine", 391.0, conc=32),
        "baseline_hf_static_20261101-100000.json": offline("baseline_hf", 235.0, conc=32),
        "engine_20261101-110000.json": offline("engine", 161.0, conc=8),               # no HF at 8
        "engine_20261101-120000.json": offline("engine", 250.0, conc=32, quant="int8"),  # int8 is not fp32 'none'
    })
    data = mp.offline_data(load(paths, "", None, None))
    assert list(data) == [32]
    assert data[32]["Engine"]["mean"] == 391.0 and data[32]["HF static"]["mean"] == 235.0


def test_online_series_skip_cancel_runs_dev_runs_and_other_models(tmp_path):
    dev = online("online_engine", 1.0, 9.9)
    dev["dev_only"] = True
    other = online("online_engine", 1.0, 9.9)
    other["config"]["model"] = M15
    paths = write(tmp_path, {
        "online_engine_r2_20261101-100000.json": online("online_engine", 2.0, 0.12),
        "online_engine_r1_20261101-100000.json": online("online_engine", 1.0, 0.30),
        "online_engine_r1_20261102-100000.json": online("online_engine", 1.0, 0.11),   # newer rerun wins
        "online_engine_r3_20261103-100000.json": dev,
        "online_engine_r4_20261103-100000.json": other,
        "online_hf_r1_20261101-100000.json": online("online_hf", 1.0, 5.0),
        "server_load_r1_20261101-100000.json": online("server_load", 1.0, 0.14, cancel_fraction=0.0),
        "server_load_r2_20261101-100000.json": online("server_load", 2.0, 0.15, cancel_fraction=0.2),
    })
    data = mp.online_data(docs(paths))
    assert set(data) == {"Engine (in-process)", "Naive HF server", "Engine over HTTP"}
    eng = data["Engine (in-process)"]
    assert [p["ttft_p50_s"] for p in eng] == [0.11, 0.12]                 # sorted by rate, newest r1
    assert eng[0]["file"] == "online_engine_r1_20261102-100000.json"
    assert len(data["Engine over HTTP"]) == 1                              # the cancel run is excluded


def test_int8_chart_pairs_quality_and_speed_and_drops_incomplete_models(tmp_path):
    paths = write(tmp_path, {
        "quant_eval_a_none_20261101-100000.json": quality(M05, "none", 1.84, 23.27),
        "quant_eval_a_int8_20261101-100000.json": quality(M05, "int8", 0.46, 23.16),
        "quant_eval_b_none_20261101-100000.json": quality(M15, "none", 2.88, 15.61),
        "quant_eval_b_int8_20261101-100000.json": quality(M15, "int8", 1.44, 15.70),
        "engine_20261101-100000.json": offline("engine", 391.0),
        "engine_20261101-110000.json": offline("engine", 250.0, quant="int8"),
        "engine_20261101-120000.json": offline("engine", 97.0, model=M15, quant="int8"),
        # no fp16 1.5B speed run -> the 1.5B pair is left out rather than drawn half-empty
    })
    data = mp.int8_data(load(paths, "", None, None), mp.quality_data(docs(paths)))
    assert list(data) == ["0.5B"]
    d = data["0.5B"]
    assert d["ref_dtype"] == "float32"
    assert (d["ref"]["weights_gib"], d["ref"]["perplexity"], d["ref"]["throughput"]["mean"]) == (1.84, 23.27, 391.0)
    assert (d["int8"]["weights_gib"], d["int8"]["perplexity"], d["int8"]["throughput"]["mean"]) == (0.46, 23.16, 250.0)


def test_main_writes_charts_and_sources_and_skips_missing_data(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    res, out = tmp_path / "results", tmp_path / "plots"
    res.mkdir()
    write(res, {"engine_20261101-100000.json": offline("engine", 391.0),
                "baseline_hf_static_20261101-100000.json": offline("baseline_hf", 235.0)})
    assert mp.main(["--results", str(res), "--out", str(out)]) == 0
    assert (out / "engine_vs_hf.png").stat().st_size > 10_000
    assert not (out / "ttft_vs_rate.png").exists() and not (out / "int8.png").exists()
    sources = (out / "SOURCES.md").read_text(encoding="utf-8")
    assert "engine_20261101-100000.json" in sources and "391.0" in sources
    assert "skipped ttft_vs_rate.png" in capsys.readouterr().out


def test_curves_take_every_point_from_one_commit(tmp_path):
    files = {}
    for i, c in enumerate((8, 32)):                       # old commit: 3 runs at two concurrencies
        for r in range(3):
            files[f"engine_20261101-1{i}{r}000.json"] = offline("engine", 100.0 + c, commit="old", conc=c)
    for i, c in enumerate((1, 2, 4, 8, 16, 32, 64)):      # sweep commit: one run at seven
        files[f"engine_20261201-1{i}0000.json"] = offline("engine", 10.0 * c, commit="sweep", conc=c)
        files[f"baseline_hf_static_20261201-1{i}0000.json"] = offline("baseline_hf", 5.0 * c, commit="sweep", conc=c)
    files["engine_20261201-200000.json"] = offline("engine", 1.0, commit="sweep", conc=4, bs=8)   # not default block
    groups = load(write(tmp_path, files), "", None, None)
    cur = mp.curve_data(groups, systems=("Engine", "HF static"), vary="conc")
    assert cur["commit"] == "sweep"
    assert list(cur["series"]["Engine"]) == [1, 2, 4, 8, 16, 32, 64]
    assert cur["series"]["Engine"][4]["mean"] == 40.0 and cur["series"]["Engine"][32]["n"] == 1
    assert cur["series"]["HF static"][64]["mean"] == 320.0


def test_block_curve_needs_three_sizes_at_32_with_the_default_pool(tmp_path):
    files = {f"engine_20261201-1{i}{r}000.json": offline("engine", 300.0 + bs + r, commit="s", bs=bs)
             for i, bs in enumerate((8, 16)) for r in range(3)}
    files["engine_20261201-150000.json"] = offline("engine", 9.0, commit="s", bs=32, conc=8)     # wrong concurrency
    files["engine_20261201-160000.json"] = offline("engine", 9.0, commit="s", bs=32, kv=0.1)     # wrong pool
    groups = load(write(tmp_path, files), "", None, None)
    assert mp.curve_data(groups, systems=("Engine",), vary="block", conc=32) == {}              # only 2 sizes
    write(tmp_path, {"engine_20261201-170000.json": offline("engine", 333.0, commit="s", bs=32)})
    cur = mp.curve_data(load(sorted(tmp_path.glob("*.json")), "", None, None), systems=("Engine",),
                        vary="block", conc=32)
    assert list(cur["series"]["Engine"]) == [8, 16, 32]
    assert cur["series"]["Engine"][16]["mean"] == 317.0 and cur["series"]["Engine"][16]["n"] == 3


def test_headline_pair_comes_from_one_commit(tmp_path):
    files = {}
    for r in range(3):                                   # old commit: 3 + 3 runs
        files[f"engine_20261101-10{r}000.json"] = offline("engine", 390.0, commit="old")
        files[f"baseline_hf_static_20261101-10{r}000.json"] = offline("baseline_hf", 235.0, commit="old")
    for r in range(4):                                   # new commit: 4 engine runs but only 1 HF run
        files[f"engine_20261201-10{r}000.json"] = offline("engine", 340.0, commit="new")
    files["baseline_hf_static_20261201-100000.json"] = offline("baseline_hf", 238.0, commit="new")
    files["engine_20261202-100000.json"] = offline("engine", 50.0, commit="newest")   # no HF partner
    data = mp.offline_data(load(write(tmp_path, files), "", None, None))
    assert data[32]["Engine"]["commits"] == data[32]["HF static"]["commits"] == ["old"]
    assert data[32]["Engine"]["mean"] == 390.0


def test_engine_and_hf_ttft_lines_come_from_one_commit(tmp_path):
    def at(doc, commit):
        doc["git_commit"] = commit
        return doc
    paths = write(tmp_path, {
        "online_engine_r1_20261101-100000.json": at(online("online_engine", 1.0, 0.11), "both"),
        "online_hf_r1_20261101-110000.json": at(online("online_hf", 1.0, 5.0), "both"),
        "online_engine_r1_20261201-100000.json": at(online("online_engine", 1.0, 0.12), "engine-only"),  # newer
        "server_load_r1_20261201-110000.json": at(online("server_load", 1.0, 0.13, cancel_fraction=0.0), "engine-only"),
    })
    data = mp.online_data(docs(paths))
    assert data["Engine (in-process)"][0]["commit"] == data["Naive HF server"][0]["commit"] == "both"
    assert data["Engine (in-process)"][0]["ttft_p50_s"] == 0.11
    assert data["Engine over HTTP"][0]["commit"] == "engine-only"                # its own newest run
