"""How long does streaming detokenization take for the benchmark's outputs? Old vs windowed.

    python scripts/detok_bench.py                       # Qwen2.5-0.5B tokenizer, the standard 64 outputs

The HTTP server turns every generated token into text on its event loop (server/app.py,
IncrementalDetokenizer). Until 2026-12-12 it re-decoded the whole output so far for every token;
now it decodes a short window. This replays the standard workload's 64 output lengths
(8,698 tokens, `benchmarks/common.py`) through both versions and times only the decoding.

The token ids are random (like the benchmark prompts), not real model outputs: this measures decode
cost, which depends on how many tokens are decoded, not on what they say. CPU only; run it on the
benchmark laptop, where the server load test ran. Results from other machines go to results/dev/.
"""
from __future__ import annotations

import argparse
import platform
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch  # noqa: E402

from benchmarks.common import environment, git_commit, make_output_lens, write_result  # noqa: E402
from server.app import IncrementalDetokenizer  # noqa: E402


class FullRedecode:
    """The previous server detokenizer, kept here only as the baseline to time against."""

    def __init__(self, tokenizer):
        self.tokenizer, self.ids, self.text = tokenizer, [], ""

    def add(self, token_id):
        self.ids.append(token_id)
        full = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if full.endswith("�"):
            return ""
        piece, self.text = full[len(self.text):], full
        return piece


def run(cls, tokenizer, outputs):
    """Seconds to stream every output through `cls`, plus the per-token times of the longest one."""
    start = time.perf_counter()
    texts = []
    for ids in outputs:
        d = cls(tokenizer)
        for i in ids:
            d.add(i)
        texts.append(d.text)
    total = time.perf_counter() - start
    longest = max(outputs, key=len)
    d, per_token = cls(tokenizer), []
    for i in longest:
        t = time.perf_counter()
        d.add(i)
        per_token.append(time.perf_counter() - t)
    return total, per_token, texts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--min-new", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    lens = make_output_lens(args.num_requests, args.min_new, args.max_new, args.seed)
    rng = random.Random(args.seed + 7)
    vocab = len(tok)
    outputs = [[rng.randrange(100, vocab - 1) for _ in range(n)] for n in lens]
    print(f"{args.num_requests} outputs, {sum(lens)} tokens, longest {max(lens)}")

    res = {}
    for name, cls in (("full_redecode", FullRedecode), ("windowed", IncrementalDetokenizer)):
        totals, last = [], None
        for _ in range(args.repeats):
            total, per_token, texts = run(cls, tok, outputs)
            totals.append(total)
            last = (per_token, texts)
        per_token, texts = last
        res[name] = {"total_s": [round(t, 4) for t in totals],
                     "total_s_median": round(statistics.median(totals), 4),
                     "ms_per_token": round(1000 * statistics.median(totals) / sum(lens), 4),
                     "longest_last_token_ms": round(1000 * per_token[-1], 4),
                     "longest_first_token_ms": round(1000 * per_token[0], 4)}
        res[name]["_texts"] = texts
        print(f"{name:14s} total {res[name]['total_s_median']:.3f} s  "
              f"({res[name]['ms_per_token']:.3f} ms/token; last token of the longest output "
              f"{res[name]['longest_last_token_ms']:.3f} ms)")

    same = res["full_redecode"].pop("_texts") == res["windowed"].pop("_texts")
    print(f"identical text from both: {same}")
    speedup = res["full_redecode"]["total_s_median"] / res["windowed"]["total_s_median"]
    print(f"windowed is {speedup:.1f}x faster in total")

    payload = {"benchmark": "detok_bench", "git_commit": git_commit(),
               "dev_only": platform.system() != "Windows",
               "env": environment(torch.device("cpu")),
               "config": {**vars(args), "total_tokens": sum(lens), "token_ids": "random, seeded"},
               "results": res, "identical_text": same, "speedup_total": round(speedup, 2)}
    path = write_result("detok_bench", payload, dev_only=payload["dev_only"])
    print(f"wrote {path}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
