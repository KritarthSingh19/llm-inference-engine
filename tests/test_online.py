"""Online (arrival-rate) benchmark logic, with a fake clock - no GPU, no waiting."""
import pytest

from benchmarks.online import (RequestRecord, make_arrivals, run_engine_online,
                               run_static_online, summarize)


class FakeClock:
    """Each now() call advances time a little; sleep() jumps forward."""

    def __init__(self, tick: float = 0.001) -> None:
        self.t = 100.0
        self.tick = tick
        self.slept = 0.0

    def now(self) -> float:
        self.t += self.tick
        return self.t

    def sleep(self, s: float) -> None:
        if s > 0:
            self.t += s
            self.slept += s


# ------------------------------------------------------------------ arrivals
def test_arrivals_seeded_sorted_and_start_at_zero():
    a = make_arrivals(500, rate=4.0, seed=0)
    assert a == make_arrivals(500, rate=4.0, seed=0)
    assert a != make_arrivals(500, rate=4.0, seed=1)
    assert a[0] == 0.0 and all(x <= y for x, y in zip(a, a[1:]))
    mean_gap = a[-1] / (len(a) - 1)
    assert 0.2 < mean_gap < 0.3  # Poisson with rate 4 -> mean gap 0.25 s


def test_arrivals_reject_bad_rate():
    with pytest.raises(ValueError):
        make_arrivals(3, rate=0, seed=0)
    assert make_arrivals(0, rate=1, seed=0) == []


# ------------------------------------------------------------ static (naive HF)
def test_static_server_batches_fcfs_and_times_requests():
    clock = FakeClock()
    arrivals = [0.0, 0.0, 0.0, 0.5, 0.5, 10.0]
    lens = [4, 2, 6, 3, 3, 5]
    batches = []

    def run_batch(idx):
        batches.append(list(idx))
        first = clock.now() + 0.01           # prefill
        clock.t += 0.02 * max(lens[i] for i in idx)
        return first

    recs = run_static_online(run_batch, arrivals, lens, batch_size=2, clock=clock)
    flat = [i for b in batches for i in b]
    assert flat == sorted(flat)              # first come, first served
    assert all(len(b) <= 2 for b in batches)
    assert batches[-1] == [5] and clock.slept > 5  # idled until the late arrival
    for r in recs:
        assert r.arrival <= r.first_token <= r.finish
    # requests in one batch get their results together
    assert recs[0].finish == recs[1].finish


def test_summarize_metrics():
    recs = [RequestRecord(0, 0.0, 3, first_token=0.5, finish=1.5),
            RequestRecord(1, 1.0, 1, first_token=1.2, finish=1.2)]
    m = summarize(recs)
    assert m["useful_output_tokens"] == 4
    assert m["makespan_s"] == 1.5
    assert m["ttft_max_s"] == 0.5
    assert m["tpot_p50_ms"] == 500.0          # (1.5 - 0.5) / 2 tokens; 1-token request excluded
    with pytest.raises(ValueError):
        summarize([RequestRecord(0, 0.0, 3)])


# ------------------------------------------------------- engine (continuous)
def tiny_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from engine.model import from_hf_model

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=256,
                                   rms_norm_eps=1e-6, tie_word_embeddings=True)
    return from_hf_model(transformers.Qwen2ForCausalLM(cfg).float().eval(),
                         dtype=torch.float32, device="cpu")


def test_engine_online_exact_and_timed():
    model = tiny_model()                          # skips this test only, if torch is missing
    import torch
    from engine.engine import LLMEngine
    from engine.model import greedy_generate

    prompts = [[1, 2, 3], [9, 8, 7, 6], [5], [10, 20, 30, 40, 50], [3, 3]]
    lens = [6, 3, 8, 5, 4]
    arrivals = [0.0, 0.0, 0.05, 30.0, 30.0]      # a gap: the engine must idle, then resume
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    clock = FakeClock()
    recs = run_engine_online(engine, prompts, lens, arrivals, clock)
    assert clock.slept > 20
    for p, n, r in zip(prompts, lens, recs):
        assert r.output_token_ids == greedy_generate(model, torch.tensor([p]), n)[0].tolist()
        assert r.arrival <= r.first_token <= r.finish
    assert recs[3].first_token >= 30.0           # timed from the real arrival, not from the start
    assert engine.pool.allocator.num_free_blocks == engine.pool.allocator.num_blocks
    m = summarize(recs)
    assert m["requests"] == 5 and m["useful_output_tokens"] == sum(lens)
