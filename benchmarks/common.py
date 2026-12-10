"""Shared benchmark helpers: device/dtype choice, environment capture, JSON output."""
from __future__ import annotations

import datetime as _dt
import json
import platform
import random
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import torch

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "auto":
        return torch.float32 if device.type == "cpu" else torch.float16
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[requested]
    if dtype is torch.bfloat16 and device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major < 8:
            raise SystemExit("bfloat16 is not supported on this GPU (Turing sm_75). Use --dtype float16.")
    return dtype


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, cwd=Path(__file__).parent, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, cwd=Path(__file__).parent, timeout=5).stdout.strip()
        return (out.stdout.strip() or "unknown") + ("-dirty" if dirty else "")
    except Exception:  # git missing is not fatal; record it honestly
        return "unknown"


def environment(device: torch.device) -> Dict[str, Any]:
    import transformers
    env: Dict[str, Any] = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "device": device.type,
    }
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        env.update(gpu=p.name, gpu_mem_gib=round(p.total_memory / 2**30, 2),
                   compute_capability=f"{p.major}.{p.minor}")
    return env


def make_prompts(vocab_size: int, n: int, prompt_len: int, seed: int) -> List[List[int]]:
    """Random token-id prompts: fixed length, reproducible, tokenizer-independent."""
    rng = random.Random(seed)
    lo = 100  # stay clear of special tokens at the start of the vocab
    return [[rng.randrange(lo, vocab_size - 1) for _ in range(prompt_len)] for _ in range(n)]


def make_output_lens(n: int, lo: int, hi: int, seed: int) -> List[int]:
    rng = random.Random(seed + 1)
    return [rng.randint(lo, hi) for _ in range(n)]


def percentile(xs: List[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q / 100
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def write_result(name: str, payload: Dict[str, Any], dev_only: bool = False) -> Path:
    """Reportable (CUDA) runs go to results/; dev-only runs to results/dev/ (git-ignored)."""
    out_dir = RESULTS_DIR / "dev" if dev_only else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{name}_{stamp}.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def force_plain_greedy(model) -> dict:
    """Replace the checkpoint's generation_config with library defaults.

    Instruct checkpoints (e.g. Qwen2.5-Instruct) ship generation_config.json with
    repetition_penalty=1.1, top_k, top_p, temperature. `do_sample=False` disables the
    sampling knobs but NOT repetition_penalty, so HF generate() is silently not plain
    greedy. Every benchmark/correctness run must use pure argmax decoding.
    Returns the effective config for logging in the result JSON.
    """
    from transformers import GenerationConfig

    old = model.generation_config
    model.generation_config = GenerationConfig(
        bos_token_id=old.bos_token_id, eos_token_id=old.eos_token_id, pad_token_id=old.pad_token_id,
    )
    gc = model.generation_config
    # transformers 5 leaves unset fields as None (= library default: 1.0 / False)
    rp = 1.0 if gc.repetition_penalty is None else gc.repetition_penalty
    if rp != 1.0 or gc.do_sample:
        raise RuntimeError(f"generation config not plain greedy: {gc}")
    return {"do_sample": False, "repetition_penalty": rp,
            "replaced_checkpoint_repetition_penalty": getattr(old, "repetition_penalty", None)}


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
