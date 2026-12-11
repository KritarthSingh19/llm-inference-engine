"""Continuous batching must not change any output (week 5).

Each request's tokens from the engine must equal greedy decoding of that prompt
alone - whatever else shares the batch, whenever it was admitted, and even when
it was preempted and recomputed. Tiny random models, CPU, float32.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from engine.engine import LLMEngine  # noqa: E402
from engine.model import from_hf_model, greedy_generate  # noqa: E402
from engine.scheduler import SequenceStatus  # noqa: E402

VOCAB = 97


def tiny_model(kind: str):
    torch.manual_seed(0)
    common = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                  rms_norm_eps=1e-6)
    if kind == "qwen2":
        hf = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**common, tie_word_embeddings=True))
    else:
        hf = transformers.LlamaForCausalLM(transformers.LlamaConfig(**common, tie_word_embeddings=False))
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if n.endswith("bias") or "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    return from_hf_model(hf.float().eval(), dtype=torch.float32, device="cpu")


@pytest.fixture(params=["qwen2", "llama"])
def model(request):
    return tiny_model(request.param)


def reference(model, prompt, n):
    return greedy_generate(model, torch.tensor([prompt]), n)[0].tolist()


PROMPTS = [[1, 2, 3, 4, 5], [9, 8, 7], [10, 20, 30, 40, 50, 60, 70, 80, 90], [33], [5, 5, 5, 5]]
NEW = [6, 13, 4, 11, 9]  # different lengths -> requests finish at different steps


def assert_exact(model, engine):
    outs = engine.generate(PROMPTS, NEW)
    for p, n, out in zip(PROMPTS, NEW, outs):
        assert out == reference(model, p, n)
    assert engine.pool.allocator.num_free_blocks == engine.pool.allocator.num_blocks


def test_roomy_pool_exact_outputs(model):
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    assert_exact(model, engine)
    assert engine.num_preemptions == 0
    assert engine.max_running == len(PROMPTS)  # everyone batched together


def test_tiny_pool_preempts_and_stays_exact(model):
    # 8 blocks * 4 slots = 32 KV slots; the 5 requests need ~70 at their peak.
    engine = LLMEngine(model, num_blocks=8, block_size=4)
    assert_exact(model, engine)
    assert engine.num_preemptions > 0
    assert engine.recomputed_tokens > 0


def test_max_num_seqs_limits_batch(model):
    engine = LLMEngine(model, num_blocks=64, block_size=4, max_num_seqs=2)
    assert_exact(model, engine)
    assert engine.max_running == 2


def test_small_token_budget_staggers_prefill(model):
    engine = LLMEngine(model, num_blocks=64, block_size=4, max_num_batched_tokens=10)
    assert_exact(model, engine)


def test_late_arrival_joins_running_batch(model):
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    first = engine.add_request(PROMPTS[0], 10)
    for _ in range(3):
        engine.step()
    late = engine.add_request(PROMPTS[1], 5)
    engine.step()
    assert late.status is SequenceStatus.RUNNING and first.status is SequenceStatus.RUNNING
    engine.run()
    assert first.output_token_ids == reference(model, PROMPTS[0], 10)
    assert late.output_token_ids == reference(model, PROMPTS[1], 5)


def test_eos_stops_request(model):
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    ref = reference(model, PROMPTS[2], 8)
    eos = ref[2]
    out = engine.generate([PROMPTS[2]], 8, eos_token_id=eos)[0]
    assert out == ref[:ref.index(eos) + 1]


def test_request_too_long_for_pool_raises(model):
    engine = LLMEngine(model, num_blocks=2, block_size=4)  # 8 slots
    with pytest.raises(RuntimeError):
        engine.generate([list(range(1, 12))], 3)


def test_abort_running_request_frees_blocks_and_others_stay_exact(model):
    engine = LLMEngine(model, num_blocks=64, block_size=4)
    keep = engine.add_request(PROMPTS[2], 10)
    drop = engine.add_request(PROMPTS[0], 50)
    for _ in range(3):
        engine.step()
    assert drop.status is SequenceStatus.RUNNING
    engine.abort(drop)
    assert drop.status is SequenceStatus.ABORTED and drop.block_table is None
    engine.run()
    assert keep.output_token_ids == reference(model, PROMPTS[2], 10)
    assert engine.pool.allocator.num_free_blocks == engine.pool.allocator.num_blocks
