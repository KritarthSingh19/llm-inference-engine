"""Print what this machine can do. Run first on the GTX 1650 laptop.

    python scripts/check_env.py
"""
import platform
import sys


def main() -> None:
    print(f"python      : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    try:
        import torch
    except ImportError:
        print("torch       : NOT INSTALLED")
        return
    print(f"torch       : {torch.__version__} (CUDA build: {torch.version.cuda})")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        cc = (p.major, p.minor)
        print(f"gpu         : {p.name}, {p.total_memory / 2**30:.2f} GiB, sm_{p.major}{p.minor}")
        print(f"fp16        : yes")
        print(f"bf16        : {'yes' if cc >= (8, 0) else 'NO (Turing) -> use float16'}")
        print(f"flash-attn2 : {'possible' if cc >= (8, 0) else 'NO (needs sm_80+) -> use SDPA / own kernels'}")
        free, total = torch.cuda.mem_get_info()
        print(f"vram free   : {free / 2**30:.2f} / {total / 2**30:.2f} GiB")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("gpu         : Apple MPS (dev only - numbers from here are NOT reported)")
    else:
        print("gpu         : none (CPU only)")
    try:
        import transformers
        print(f"transformers: {transformers.__version__}")
    except ImportError:
        print("transformers: NOT INSTALLED")


if __name__ == "__main__":
    main()
