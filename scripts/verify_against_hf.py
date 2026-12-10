"""Check our Transformer against the real HF checkpoint (week 3 'done' criterion).

    python scripts/verify_against_hf.py                       # Qwen2.5-0.5B-Instruct
    python scripts/verify_against_hf.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

Reports max |logit difference| on real prompts and whether greedy outputs are
identical. Writes a JSON (results/ on CUDA, results/dev/ otherwise).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from benchmarks.common import environment, force_plain_greedy, git_commit, pick_device, pick_dtype, write_result  # noqa: E402
from engine.model import from_hf_model, greedy_generate, paged_greedy_generate  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Explain continuous batching in one sentence:",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"])
    ap.add_argument("--new-tokens", type=int, default=32)
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    gen_cfg = force_plain_greedy(hf)
    print(f"HF generation forced to plain greedy (checkpoint had repetition_penalty="
          f"{gen_cfg['replaced_checkpoint_repetition_penalty']})")
    ours = from_hf_model(hf, dtype=dtype, device=device)

    rows = []
    contiguous_outputs = []
    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt").input_ids.to(device)
        with torch.inference_mode():
            ref_logits = hf(ids).logits.float()
            our_logits = ours(ids, ours.new_cache(1, ids.shape[1])).float()
            ref_gen = hf.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                  max_new_tokens=args.new_tokens, min_new_tokens=args.new_tokens,
                                  pad_token_id=tok.eos_token_id)[:, ids.shape[1]:]
        our_gen = greedy_generate(ours, ids, args.new_tokens)
        contiguous_outputs.append(our_gen[0].tolist())
        same = torch.equal(ref_gen.cpu(), our_gen.cpu())
        first_diff = None
        if not same:
            neq = (ref_gen.cpu() != our_gen.cpu())[0].nonzero()
            first_diff = int(neq[0]) if len(neq) else None
        row = {
            "prompt": prompt,
            "max_abs_logit_diff": round((ref_logits - our_logits).abs().max().item(), 6),
            "argmax_agree_frac": round((ref_logits.argmax(-1) == our_logits.argmax(-1)).float().mean().item(), 4),
            "greedy_identical": same,
            "first_divergent_token": first_diff,
            "ours_text": tok.decode(our_gen[0]),
        }
        rows.append(row)
        print(f"{'OK ' if same else 'DIFF'} max|dlogit|={row['max_abs_logit_diff']:.4g}  {prompt!r}")
        if not same:
            print(f"     HF  : {tok.decode(ref_gen[0])!r}\n     ours: {row['ours_text']!r}")

    # Week 4: all prompts (different lengths) decoded TOGETHER through the paged KV
    # cache must give exactly what each gave alone through the contiguous cache.
    prompt_ids = [tok(p).input_ids for p in PROMPTS]
    paged = paged_greedy_generate(ours, prompt_ids, args.new_tokens, block_size=16)
    paged_same = [a == b for a, b in zip(paged, contiguous_outputs)]
    for prompt, same in zip(PROMPTS, paged_same):
        print(f"{'OK ' if same else 'DIFF'} paged(batched) == contiguous  {prompt!r}")

    payload = {
        "benchmark": "correctness_vs_hf",
        "dev_only": device.type != "cuda",
        "git_commit": git_commit(),
        "env": environment(device),
        "config": {**vars(args), "dtype": str(dtype), "generation": gen_cfg},
        "results": rows,
        "all_greedy_identical": all(r["greedy_identical"] for r in rows),
        "paged_batched_equals_contiguous": all(paged_same),
    }
    path = write_result("correctness_vs_hf", payload, dev_only=payload["dev_only"])
    print(f"all greedy identical: {payload['all_greedy_identical']}")
    print(f"paged batched == contiguous: {payload['paged_batched_equals_contiguous']}\nwrote {path}")


if __name__ == "__main__":
    main()
