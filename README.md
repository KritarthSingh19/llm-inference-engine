# llm-inference-engine

A from-scratch LLM inference server: paged KV cache, continuous batching, INT8 weight
quantization and a streaming FastAPI server, benchmarked against naive HuggingFace `generate()`.

> No results yet. Numbers will appear here only once they exist in `results/`.

## Layout
```
engine/            block_allocator.py (paged KV blocks), scheduler.py (continuous batching)
benchmarks/        baseline_hf.py (naive HF baseline), common.py (env capture, JSON)
scripts/           check_env.py
tests/             unit tests (no GPU needed)
results/           benchmark JSON files - the only source of truth for claims
docs/ROADMAP.md    8-week plan
```

## Setup
Mac (dev):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch && pip install -r requirements.txt
pytest -q
```
Windows + GTX 1650 (benchmarks), PowerShell:
```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python scripts/check_env.py
python -m benchmarks.baseline_hf --mode sequential --num-requests 16
python -m benchmarks.baseline_hf --mode static --batch-size 8
```
