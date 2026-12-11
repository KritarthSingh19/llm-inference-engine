"""The real engine behind the HTTP server: outputs must stay exact (tiny model, CPU)."""
import asyncio
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from engine.engine import LLMEngine  # noqa: E402
from engine.model import from_hf_model, greedy_generate  # noqa: E402
from server.app import create_app  # noqa: E402
from server.async_engine import AsyncEngine  # noqa: E402

VOCAB = 97


class Tok:
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % VOCAB for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(ord("a") + i % 26) for i in ids)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=256, rms_norm_eps=1e-6, tie_word_embeddings=True)
    return from_hf_model(transformers.Qwen2ForCausalLM(cfg).float().eval(), dtype=torch.float32, device="cpu")


def ref(model, prompt, n):
    return greedy_generate(model, torch.tensor([prompt]), n)[0].tolist()


def test_http_outputs_exact(model):
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    client = TestClient(create_app(AsyncEngine(engine), Tok(), {"vocab_size": VOCAB}))
    with client:
        r = client.post("/generate", json={"prompt_token_ids": [5, 9, 2, 7], "max_tokens": 9, "stream": False})
        with client.stream("POST", "/generate", json={"prompt_token_ids": [3, 1, 4], "max_tokens": 7}) as s:
            events = [json.loads(l[6:]) for l in s.iter_lines() if l.startswith("data: ")]
    assert r.json()["token_ids"] == ref(model, [5, 9, 2, 7], 9)
    assert [e["token_id"] for e in events[:-1]] == ref(model, [3, 1, 4], 7)
    assert events[-1]["done"] and events[-1]["finish_reason"] == "length"
    assert engine.pool.allocator.num_free_blocks == 64


def test_concurrent_requests_through_async_engine_exact(model):
    engine = LLMEngine(model, num_blocks=16, block_size=4, max_num_seqs=3)   # more requests than slots: they queue
    ae = AsyncEngine(engine)
    prompts = [[1, 2, 3], [9, 8, 7, 6], [5], [10, 20, 30, 40, 50], [3, 3], [7, 1, 7]]
    lens = [12, 6, 14, 9, 11, 8]

    async def one(p, n):
        h = ae.submit(p, n)
        toks = []
        while True:
            kind, v = await h.events.get()
            if kind != "token":
                return toks, v
            toks.append(v)

    async def main():
        ae.start()
        try:
            return await asyncio.gather(*(one(p, n) for p, n in zip(prompts, lens)))
        finally:
            ae.stop()

    results = asyncio.run(main())
    for p, n, (toks, reason) in zip(prompts, lens, results):
        assert toks == ref(model, p, n) and reason == "length"
    assert engine.pool.allocator.num_free_blocks == 16
