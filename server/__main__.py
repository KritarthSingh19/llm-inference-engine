"""Start the server:   python -m server --dtype auto --port 8000

Loads the model and tokenizer, builds the engine with a paged KV pool, and serves
the API from server/app.py with uvicorn. Bind to 127.0.0.1 (default) unless you
mean to expose it on your network.
"""
from __future__ import annotations

import argparse

import torch
import uvicorn
from transformers import AutoTokenizer

from benchmarks.common import environment, git_commit, pick_device, pick_dtype
from engine.engine import LLMEngine
from engine.model import load_pretrained
from engine.paged import PagedKVPool
from server.app import create_app
from server.async_engine import AsyncEngine


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--kv-gib", type=float, default=0.5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "float32"])
    ap.add_argument("--quant", default="none", choices=["none", "int8"],
                    help="int8: int8 weights, compute in --dtype (engine/quant.py)")
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_pretrained(args.model, dtype, device, quant=None if args.quant == "none" else args.quant)
    c = model.cfg
    per_token = PagedKVPool.bytes_per_token(c.num_layers, c.num_kv_heads, c.head_dim, dtype)
    num_blocks = int(args.kv_gib * 2**30) // (per_token * args.block_size)
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if num_blocks * args.block_size * per_token > 0.8 * free:
            raise SystemExit(f"--kv-gib {args.kv_gib} does not fit: only {free / 2**30:.2f} GiB free.")
    engine = LLMEngine(model, num_blocks=num_blocks, block_size=args.block_size,
                       max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens)
    engine.generate([[1, 2, 3, 4]], 4)  # warm-up (CUDA kernels) before accepting requests
    info = {"model": args.model, "dtype": str(dtype), "quant": args.quant, "vocab_size": c.vocab_size,
            "max_num_seqs": args.max_num_seqs, "block_size": args.block_size,
            "git_commit": git_commit(), "env": environment(device)}
    print(f"serving {args.model} on http://{args.host}:{args.port}  dtype={dtype} "
          f"kv_pool={num_blocks} blocks x {args.block_size}")
    uvicorn.run(create_app(AsyncEngine(engine), tokenizer, info), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
