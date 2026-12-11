"""Memory and quality of a model with or without INT8 weights (week 6).

Loads one configuration, then reports:
  * weight memory (int8 / float) and peak GPU memory;
  * perplexity on WikiText-2 (test split), in non-overlapping windows - lower is better;
  * greedy tokens for 3 fixed prompts, so two runs can be compared afterwards.

Run one configuration per call (they do not all fit in 4 GB at once), e.g.:
    python scripts/quant_eval.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32
    python scripts/quant_eval.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32 --quant int8 \\
        --compare-to results/quant_eval_<the run above>.json
    python scripts/quant_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --dtype float16
    python scripts/quant_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --dtype float32 --quant int8

--compare-to adds how far the greedy outputs agree with an earlier run (same prompts).
Needs the `datasets` package for WikiText-2 (or pass --text-file).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from benchmarks.common import environment, git_commit, pick_device, pick_dtype, sync, write_result  # noqa: E402
from engine.model import greedy_generate, load_pretrained  # noqa: E402
from engine.quant import weight_bytes  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Explain continuous batching in one sentence:",
]


def load_text(args) -> str:
    if args.text_file:
        return Path(args.text_file).read_text(encoding="utf-8")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("WikiText-2 needs the `datasets` package: pip install datasets "
                         "(or pass --text-file)") from exc
    # Full repo id: newer huggingface_hub rejects the old bare name "wikitext".
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


@torch.inference_mode()
def perplexity(model, ids: List[int], seq_len: int, device, loss_chunk: int = 64) -> Dict[str, float]:
    """exp(mean next-token NLL) over non-overlapping windows of `seq_len` tokens.

    The loss is computed `loss_chunk` positions at a time in fp32, so the full
    [seq_len, vocab] log-softmax (vocab 151,936) is never materialised at once.
    """
    nll, count = 0.0, 0
    for start in range(0, len(ids) - 1, seq_len):
        window = ids[start:start + seq_len + 1]
        if len(window) < 2:
            break
        inp = torch.tensor([window[:-1]], device=device)
        target = torch.tensor(window[1:], device=device)
        logits = model(inp, model.new_cache(1, inp.shape[1]))[0]
        for c in range(0, logits.shape[0], loss_chunk):
            nll += F.cross_entropy(logits[c:c + loss_chunk].float(), target[c:c + loss_chunk],
                                   reduction="sum").item()
        count += target.numel()
        del logits
    return {"perplexity": round(math.exp(nll / count), 4), "eval_tokens": count}


def agreement(mine: Dict[str, List[int]], other: Dict[str, List[int]]) -> Dict[str, object]:
    rows = {}
    for prompt, a in mine.items():
        b = other.get(prompt)
        if b is None:
            continue
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        rows[prompt] = {"identical": a == b, "first_divergent_token": first_diff,
                        "matching_prefix": len(a) if first_diff is None else first_diff}
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--quant", default="none", choices=["none", "int8"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"],
                    help="compute dtype (weights too, unless --quant int8)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--max-eval-tokens", type=int, default=32768)
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--compare-to", default=None, help="an earlier quant_eval JSON to compare greedy outputs with")
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    quant = None if args.quant == "none" else args.quant
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(load_text(args)).input_ids[: args.max_eval_tokens + 1]

    t_load = time.perf_counter()
    model = load_pretrained(args.model, dtype, device, quant=quant)
    sync(device)
    load_s = time.perf_counter() - t_load
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    wb = weight_bytes(model)
    print(f"{args.model} quant={args.quant} dtype={dtype}: weights {wb['total'] / 2**30:.3f} GiB "
          f"(int8 {wb['int8'] / 2**30:.3f}, float {wb['float'] / 2**30:.3f})")

    t0 = time.perf_counter()
    quality = perplexity(model, ids, args.seq_len, device)
    sync(device)
    eval_s = time.perf_counter() - t0
    greedy = {p: greedy_generate(model, tok(p, return_tensors="pt").input_ids.to(device),
                                 args.new_tokens)[0].tolist() for p in PROMPTS}
    print(f"perplexity {quality['perplexity']} over {quality['eval_tokens']} tokens ({eval_s:.1f} s)")

    payload = {
        "benchmark": "quant_eval",
        "dev_only": device.type != "cuda",
        "git_commit": git_commit(),
        "env": environment(device),
        "config": {**vars(args), "dtype": str(dtype)},
        "memory": {
            "weights_gib": round(wb["total"] / 2**30, 4),
            "weights_int8_gib": round(wb["int8"] / 2**30, 4),
            "weights_float_gib": round(wb["float"] / 2**30, 4),
            **({"peak_allocated_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 4)}
               if device.type == "cuda" else {}),
        },
        "quality": {**quality, "dataset": args.text_file or "Salesforce/wikitext wikitext-2-raw-v1 test", "seq_len": args.seq_len},
        "timing": {"load_s": round(load_s, 2), "perplexity_eval_s": round(eval_s, 2)},
        "greedy": greedy,
        "greedy_text": {p: tok.decode(t) for p, t in greedy.items()},
    }
    if args.compare_to:
        other = json.loads(Path(args.compare_to).read_text())
        payload["agreement_with"] = {"file": Path(args.compare_to).name,
                                     "config": {k: other["config"].get(k) for k in ("model", "quant", "dtype")},
                                     "perplexity": other["quality"]["perplexity"],
                                     "greedy": agreement(greedy, other["greedy"])}
        for p, row in payload["agreement_with"]["greedy"].items():
            print(f"  vs {Path(args.compare_to).name}: {p!r} identical={row['identical']} "
                  f"matching_prefix={row['matching_prefix']}/{args.new_tokens}")
    tag = args.model.split("/")[-1].lower().replace(".", "")
    path = write_result(f"quant_eval_{tag}_{args.quant}", payload, dev_only=payload["dev_only"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
