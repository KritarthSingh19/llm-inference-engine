"""Is the GPU itself running at spec? Matmul TFLOP/s (fp16 vs fp32) + memory bandwidth.

The step profile showed a decode step 100% GPU-bound but at a tiny fraction of
the GTX 1650's rated compute/bandwidth. This separates "our code" from "the GPU":
it times bare torch matmuls in the exact shapes Qwen2.5-0.5B uses, in fp16 and
fp32, plus a large square matmul and a big device-to-device copy.

    python scripts/gpu_microbench.py
Run it plugged in AND on battery if unsure; check `nvidia-smi -q -d CLOCK,POWER` meanwhile.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from benchmarks.common import environment, git_commit, write_result  # noqa: E402

# (name, M tokens, K in, N out) - decode with 32 sequences, Qwen2.5-0.5B
SHAPES = [
    ("q_proj      32x896x896", 32, 896, 896),
    ("gate/up     32x896x4864", 32, 896, 4864),
    ("down        32x4864x896", 32, 4864, 896),
    ("lm_head     32x896x151936", 32, 896, 151936),
    ("gate/up      8x896x4864", 8, 896, 4864),
    ("square    4096x4096x4096", 4096, 4096, 4096),
]


def bench(fn, iters: int = 50) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters / 1000  # seconds


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    dev = torch.device("cuda")
    print(torch.cuda.get_device_name(0))
    rows = []
    print(f"\n{'shape':28s} {'dtype':8s} {'ms':>8s} {'TFLOP/s':>8s} {'GB/s(weights)':>14s}")
    for name, M, K, N in SHAPES:
        for dtype in (torch.float16, torch.float32):
            x = torch.randn(M, K, device=dev, dtype=dtype)
            w = torch.randn(N, K, device=dev, dtype=dtype)  # nn.Linear layout [out, in]
            iters = 5 if M == 4096 else 50
            t = bench(lambda: torch.nn.functional.linear(x, w), iters)
            tflops = 2 * M * K * N / t / 1e12
            gbs = w.numel() * w.element_size() / t / 1e9
            dt = str(dtype).split(".")[1]
            print(f"{name:28s} {dt:8s} {t * 1000:8.3f} {tflops:8.2f} {gbs:14.1f}")
            rows.append({"shape": name.strip(), "dtype": dt, "ms": round(t * 1000, 4),
                         "tflops": round(tflops, 3), "weight_gbs": round(gbs, 1)})
            del x, w
    buf = torch.empty(256 * 2**20, dtype=torch.uint8, device=dev)
    out = torch.empty_like(buf)
    t = bench(lambda: out.copy_(buf), 20)
    bw = 2 * buf.numel() / t / 1e9  # read + write
    print(f"\ndevice copy 256 MiB: {t * 1000:.2f} ms -> {bw:.1f} GB/s (read+write)")
    path = write_result("gpu_microbench", {
        "benchmark": "gpu_microbench", "dev_only": False, "git_commit": git_commit(),
        "env": environment(dev), "matmul": rows, "copy_bandwidth_gbs": round(bw, 1)})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
