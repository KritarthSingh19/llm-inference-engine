"""scripts/summarize_results.py: grouping, spread and filters (stdlib only)."""
import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "summarize_results", Path(__file__).resolve().parent.parent / "scripts" / "summarize_results.py")
sr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sr)

WORKLOAD = dict(num_requests=64, prompt_len=128, min_new=16, max_new=256, seed=0)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def write(tmp: Path, name: str, tps: float, commit: str = "aaaaaaa", dev_only: bool = False,
          bench: str = "engine", **cfg) -> None:
    config = {**WORKLOAD, "model": MODEL, "dtype": "torch.float32", "max_num_seqs": 32,
              "block_size": 16, "kv_gib": 0.5, **cfg}
    (tmp / name).write_text(json.dumps({
        "benchmark": bench, "dev_only": dev_only, "git_commit": commit, "config": config,
        "metrics": {"output_throughput_tok_s": tps, "latency_p50_s": 1.0, "latency_p95_s": 2.0,
                    "wasted_fraction": 0.0}}))


def test_repeats_at_same_commit_are_grouped_with_spread(tmp_path, capsys):
    write(tmp_path, "engine_20261212-010000.json", 400.0)
    write(tmp_path, "engine_20261212-020000.json", 420.0, commit="aaaaaaa-dirty")  # dirty: same code
    write(tmp_path, "engine_20261212-030000.json", 410.0)
    assert sr.main(["--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert ("| Engine | Qwen2.5-0.5B-Instruct | none | 32 | float32 | bs16 · kv 0.5 GiB | aaaaaaa | 3 | "
            "410.0 (400.0–420.0) |") in out


def test_different_commits_never_merge(tmp_path):
    write(tmp_path, "engine_20261212-010000.json", 300.0, commit="1111111")
    write(tmp_path, "engine_20261212-020000.json", 400.0, commit="2222222")
    groups = sr.load(tmp_path.glob("*.json"), "", None, None)
    assert len(groups) == 2 and all(len(v) == 1 for v in groups.values())


def test_dev_only_and_non_benchmark_files_are_ignored(tmp_path):
    write(tmp_path, "engine_20261212-010000.json", 300.0, dev_only=True)
    (tmp_path / "profile_step_b32_20261212-010000.json").write_text(json.dumps({"benchmark": "profile_step"}))
    assert sr.load(tmp_path.glob("*.json"), "", None, None) == {}


def test_since_and_dtype_filters(tmp_path):
    write(tmp_path, "engine_20261210-120000.json", 100.0)
    write(tmp_path, "engine_20261212-120000.json", 400.0)
    write(tmp_path, "engine_20261212-130000.json", 90.0, dtype="torch.float16")
    groups = sr.load(tmp_path.glob("*.json"), "20261211", "float32", None)
    [(key, runs)] = groups.items()
    assert [r["metrics"]["output_throughput_tok_s"] for r in runs] == [400.0]


def test_hf_and_online_keys(tmp_path):
    write(tmp_path, "baseline_hf_static_20261212-010000.json", 200.0, bench="baseline_hf",
          mode="static", effective_batch=8)
    write(tmp_path, "online_engine_r2_20261212-010000.json", 300.0, bench="online_engine",
          max_concurrency=32, rate=2.0)
    keys = set(sr.load(tmp_path.glob("*.json"), "", None, None))
    w = tuple(WORKLOAD.values())
    assert ("offline", "HF static", 8, "float32", w, None, "aaaaaaa", "Qwen2.5-0.5B-Instruct", "none", None) in keys
    assert ("online", "Engine", 32, "float32", w, 2.0, "aaaaaaa", "Qwen2.5-0.5B-Instruct", "none",
            (16, 0.5, None)) in keys


def test_model_and_quantization_never_merge(tmp_path):
    write(tmp_path, "engine_20261212-010000.json", 400.0)
    write(tmp_path, "engine_20261212-020000.json", 300.0, quant="int8")
    write(tmp_path, "engine_20261212-030000.json", 150.0, model="Qwen/Qwen2.5-1.5B-Instruct", quant="int8")
    groups = sr.load(tmp_path.glob("*.json"), "", None, None)
    assert len(groups) == 3 and all(len(v) == 1 for v in groups.values())


def test_engine_settings_never_merge(tmp_path):
    """Block size, KV pool and token budget are separate configurations, not repeats of one."""
    write(tmp_path, "engine_20261212-010000.json", 400.0, block_size=16, kv_gib=0.5)
    write(tmp_path, "engine_20261212-020000.json", 390.0, block_size=16, kv_gib=0.5)
    write(tmp_path, "engine_20261212-030000.json", 350.0, block_size=8, kv_gib=0.5)
    write(tmp_path, "engine_20261212-040000.json", 300.0, block_size=16, kv_gib=0.1)
    groups = sr.load(tmp_path.glob("*.json"), "", None, None)
    sizes = sorted((k[9][:2], len(runs)) for k, runs in groups.items())
    assert sizes == [((8, 0.5), 1), ((16, 0.1), 1), ((16, 0.5), 2)]
    assert "bs8 · kv 0.5 GiB" in sr.table(groups, "offline")
