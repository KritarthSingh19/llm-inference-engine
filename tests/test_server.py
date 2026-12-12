"""Server tests with a fake engine: the HTTP + threading layer, no PyTorch needed.

FakeEngine uses the real Scheduler and BlockAllocator, but instead of a model it
produces next_token = (last * 7 + 3) % 97, so every output is known in advance.
Real-model exactness through HTTP is in tests/test_server_model.py.
"""
import asyncio
import json
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from engine.block_allocator import BlockAllocator  # noqa: E402
from engine.scheduler import Scheduler, Sequence, SequenceStatus  # noqa: E402
from server.app import IncrementalDetokenizer, create_app  # noqa: E402
from server.async_engine import AsyncEngine  # noqa: E402

VOCAB = 97


def next_token(ids):
    return (ids[-1] * 7 + 3) % VOCAB


def expected(prompt, n, eos=None):
    ids, out = list(prompt), []
    for _ in range(n):
        t = next_token(ids)
        out.append(t)
        ids.append(t)
        if t == eos:
            break
    return out


class FakePool:
    def __init__(self, allocator):
        self.allocator = allocator


class FakeEngine:
    def __init__(self, num_blocks=64, block_size=4, max_num_seqs=8, step_delay=0.0, fail_after=None):
        alloc = BlockAllocator(num_blocks, block_size)
        self.pool = FakePool(alloc)
        self.scheduler = Scheduler(alloc, max_num_seqs, 2048)
        self.num_steps = self.num_preemptions = 0
        self.step_delay, self.fail_after = step_delay, fail_after

    def add_request(self, prompt_ids, max_new_tokens, eos_token_id=None):
        seq = Sequence(prompt_token_ids=list(prompt_ids), max_new_tokens=max_new_tokens,
                       eos_token_id=eos_token_id)
        self.scheduler.add_request(seq)
        return seq

    def has_unfinished(self):
        return self.scheduler.has_unfinished()

    def abort(self, seq):
        self.scheduler.abort(seq)

    def step(self):
        if self.fail_after is not None and self.num_steps >= self.fail_after:
            raise RuntimeError("simulated GPU failure")
        out = self.scheduler.schedule()
        self.num_preemptions += len(out.preempted_seqs)
        done = list(out.aborted_seqs)
        for s in out.prefill_seqs + out.decode_seqs:
            self.scheduler.append_token(s, next_token(s.all_token_ids))
            if s.status is SequenceStatus.FINISHED:
                done.append(s)
        self.num_steps += 1
        if self.step_delay:
            time.sleep(self.step_delay)
        return done


class FakeTokenizer:
    eos_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % VOCAB for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(ord("a") + i % 26) for i in ids)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "U:" + messages[-1]["content"] + "\nA:"


def make_client(engine=None, tokenizer=None):
    engine = engine or FakeEngine()
    app = create_app(AsyncEngine(engine), tokenizer or FakeTokenizer(), {"vocab_size": VOCAB})
    return TestClient(app), engine


def sse_events(response):
    return [json.loads(line[len("data: "):]) for line in response.iter_lines() if line.startswith("data: ")]


# ---------------------------------------------------------------- generation
def test_non_streaming_returns_exact_tokens():
    client, _ = make_client()
    with client:
        r = client.post("/generate", json={"prompt_token_ids": [5, 9, 2], "max_tokens": 6, "stream": False})
    assert r.status_code == 200
    body = r.json()
    assert body["token_ids"] == expected([5, 9, 2], 6)
    assert body["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 3, "output_tokens": 6}


def test_streaming_events_tokens_and_text_join_up():
    client, _ = make_client()
    with client, client.stream("POST", "/generate", json={"prompt_token_ids": [1, 2], "max_tokens": 5}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = sse_events(r)
    tokens, final = events[:-1], events[-1]
    assert [e["token_id"] for e in tokens] == expected([1, 2], 5)
    assert final["done"] and final["finish_reason"] == "length" and final["output_tokens"] == 5
    assert "".join(e["text"] for e in tokens) == final["text"]


def test_text_prompt_and_chat_template():
    client, _ = make_client()
    tok = FakeTokenizer()
    with client:
        plain = client.post("/generate", json={"prompt": "hi", "max_tokens": 3, "stream": False}).json()
        chat = client.post("/generate", json={"prompt": "hi", "chat": True, "max_tokens": 3, "stream": False}).json()
    assert plain["token_ids"] == expected(tok.encode("hi"), 3)
    assert chat["token_ids"] == expected(tok.encode("U:hi\nA:"), 3)


def test_eos_stops_with_finish_reason_stop_unless_ignored():
    prompt = [3, 4]
    ref = expected(prompt, 8)
    tok = FakeTokenizer()
    tok.eos_token_id = ref[2]
    client, _ = make_client(tokenizer=tok)
    with client:
        stopped = client.post("/generate", json={"prompt_token_ids": prompt, "max_tokens": 8, "stream": False}).json()
        full = client.post("/generate", json={"prompt_token_ids": prompt, "max_tokens": 8, "stream": False,
                                              "ignore_eos": True}).json()
    assert stopped["token_ids"] == ref[:3] and stopped["finish_reason"] == "stop"
    assert full["token_ids"] == ref and full["finish_reason"] == "length"


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("payload,status", [
    ({"max_tokens": 3}, 400),                                                  # no prompt
    ({"prompt": "a", "prompt_token_ids": [1], "max_tokens": 3}, 400),          # both
    ({"prompt_token_ids": [1], "max_tokens": 0}, 422),                         # max_tokens < 1
    ({"prompt_token_ids": [1, VOCAB], "max_tokens": 3}, 400),                  # id outside vocab
    ({"prompt_token_ids": [], "max_tokens": 3}, 400),                          # empty
    ({"prompt_token_ids": [1], "chat": True, "max_tokens": 3}, 400),           # chat needs text
])
def test_bad_requests_rejected(payload, status):
    client, _ = make_client()
    with client:
        assert client.post("/generate", json=payload).status_code == status


def test_prompt_that_can_never_fit_reports_error():
    client, engine = make_client(FakeEngine(num_blocks=2, block_size=4))   # 8 KV slots
    long_prompt = list(range(1, 21))
    with client:
        r = client.post("/generate", json={"prompt_token_ids": long_prompt, "max_tokens": 2, "stream": False})
        assert r.status_code == 422
        with client.stream("POST", "/generate", json={"prompt_token_ids": long_prompt, "max_tokens": 2}) as s:
            events = sse_events(s)
    assert "error" in events[-1]
    assert engine.pool.allocator.num_free_blocks == 2


# --------------------------------------------------- concurrency and cancel
def test_concurrent_requests_all_exact():
    engine = FakeEngine(max_num_seqs=4)
    ae = AsyncEngine(engine)
    prompts = [[i + 1, i + 2] for i in range(10)]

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
            return await asyncio.gather(*(one(p, 3 + i) for i, p in enumerate(prompts)))
        finally:
            ae.stop()

    results = asyncio.run(main())
    for i, (p, (toks, reason)) in enumerate(zip(prompts, results)):
        assert toks == expected(p, 3 + i) and reason == "length"
    assert engine.pool.allocator.num_free_blocks == engine.pool.allocator.num_blocks


def test_abort_mid_generation_frees_blocks_and_others_finish():
    engine = FakeEngine(step_delay=0.002)
    ae = AsyncEngine(engine)

    async def main():
        ae.start()
        try:
            long = ae.submit([1, 2, 3], 10_000)
            short = ae.submit([4, 5], 5)
            for _ in range(3):
                assert (await long.events.get())[0] == "token"
            ae.abort(long)
            while True:
                kind, v = await long.events.get()
                if kind != "token":
                    break
            assert (kind, v) == ("done", "cancelled")
            short_toks = []
            while True:
                kind, v = await short.events.get()
                if kind != "token":
                    break
                short_toks.append(v)
            assert short_toks == expected([4, 5], 5)
            for _ in range(200):                       # let the engine thread go idle
                if not engine.has_unfinished():
                    break
                await asyncio.sleep(0.01)
        finally:
            ae.stop()

    asyncio.run(main())
    assert long_status_ok(engine)


def long_status_ok(engine):
    return engine.pool.allocator.num_free_blocks == engine.pool.allocator.num_blocks and not engine.has_unfinished()


def test_client_disconnect_cancels_request():
    engine = FakeEngine(step_delay=0.002)
    client, _ = make_client(engine)
    with client:
        with client.stream("POST", "/generate", json={"prompt_token_ids": [1, 2], "max_tokens": 100_000}) as r:
            lines = r.iter_lines()
            for line in lines:
                if line.startswith("data: "):
                    break                                # got one token, then hang up
        for _ in range(300):
            if client.get("/stats").json()["active_requests"] == 0:
                break
            time.sleep(0.01)
        stats = client.get("/stats").json()
    assert stats["active_requests"] == 0
    assert stats["free_blocks"] == stats["total_blocks"]


# ------------------------------------------------------- health and failure
def test_stats_and_health():
    client, _ = make_client()
    with client:
        assert client.get("/health").json() == {"status": "ok"}
        s = client.get("/stats").json()
    assert s["vocab_size"] == VOCAB and s["free_blocks"] == s["total_blocks"] and s["engine_alive"]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_engine_failure_reaches_clients_and_health():
    client, _ = make_client(FakeEngine(fail_after=2))
    with client:
        with client.stream("POST", "/generate", json={"prompt_token_ids": [1], "max_tokens": 50}) as r:
            events = sse_events(r)
        assert "error" in events[-1] and "simulated GPU failure" in events[-1]["error"]
        assert client.get("/health").status_code == 503


# ------------------------------------------------------------- detokenizer
def test_detokenizer_holds_back_partial_characters():
    class Tok:                      # byte-level: "é" is two tokens (0xC3, 0xA9)
        table = {7: b"\xc3", 8: b"\xa9", 9: b"!"}
        def decode(self, ids, skip_special_tokens=True):
            return b"".join(self.table[i] for i in ids).decode("utf-8", errors="replace")
    d = IncrementalDetokenizer(Tok())
    assert [d.add(7), d.add(8), d.add(9)] == ["", "é", "!"]
    assert d.text == "é!"


# ------------------------------------------------------- load-test client
def test_load_client_measures_all_requests_and_checks_memory():
    httpx = pytest.importorskip("httpx")
    from benchmarks.server_load import run_rate

    engine = FakeEngine(max_num_seqs=4)
    ae = AsyncEngine(engine)
    app = create_app(ae, FakeTokenizer(), {"vocab_size": VOCAB})
    prompts = [[i + 1, i + 3, i + 5] for i in range(8)]
    lens = [3, 7, 2, 5, 4, 6, 3, 8]

    async def main():
        ae.start()   # ASGITransport does not run the app's lifespan
        try:
            return await run_rate("http://test", prompts, lens, rate=50.0, seed=0, cancel_fraction=0.0,
                                  cancel_after=5, transport=httpx.ASGITransport(app=app))
        finally:
            ae.stop()

    res = asyncio.run(main())
    assert res["completed"] == 8 and res["cancelled"] == 0 and res["memory_returned"]
    assert res["metrics"]["useful_output_tokens"] == sum(lens)
    assert all(r["outcome"] == "completed" and r["arrival"] <= r["first_token"] <= r["finish"]
               for r in res["requests"])


def test_wait_until_never_returns_early_even_with_a_coarse_timer():
    """Windows' asyncio timer can wake ~15 ms early; the client must not send requests early."""
    import time as _time
    from benchmarks.server_load import wait_until

    calls = []

    async def coarse_sleep(seconds):          # wakes 20 ms early, like a coarse event-loop clock
        calls.append(seconds)
        await asyncio.sleep(max(0.0, seconds - 0.02))

    async def main():
        target = _time.perf_counter() + 0.05
        await wait_until(target, sleep=coarse_sleep)
        return _time.perf_counter() - target

    late_by = asyncio.run(main())
    assert late_by >= 0
    assert len(calls) >= 2                     # it noticed the early wake-up and slept again
