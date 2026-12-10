"""Our Transformer must reproduce HuggingFace exactly (week 3 'done' criterion).

Uses tiny randomly initialised HF models -> no download, runs on CPU in seconds.
The real-checkpoint check is scripts/verify_against_hf.py.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from engine.model import ModelConfig, from_hf_model, greedy_generate  # noqa: E402


def tiny_hf(kind: str):
    torch.manual_seed(0)
    common = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                  rms_norm_eps=1e-6)
    if kind == "qwen2":
        cfg = transformers.Qwen2Config(**common, tie_word_embeddings=True)
        model = transformers.Qwen2ForCausalLM(cfg)
    else:
        cfg = transformers.LlamaConfig(**common, tie_word_embeddings=False)
        model = transformers.LlamaForCausalLM(cfg)
    model.config._attn_implementation = "eager"
    # random init leaves biases at 0; make them non-zero so the bias path is really tested
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("bias") or "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    return model.float().eval()


@pytest.fixture(params=["qwen2", "llama"])
def pair(request):
    hf = tiny_hf(request.param)
    ours = from_hf_model(hf, dtype=torch.float32, device="cpu")
    return hf, ours


def test_config_mapping():
    hf = tiny_hf("qwen2")
    c = ModelConfig.from_hf(hf.config)
    assert (c.num_heads, c.num_kv_heads, c.head_dim) == (4, 2, 16)
    assert c.attention_bias and c.tie_word_embeddings


def test_prefill_logits_match(pair):
    hf, ours = pair
    ids = torch.randint(0, 97, (2, 11))
    with torch.no_grad():
        ref = hf(ids).logits
    got = ours(ids, ours.new_cache(2, 32))
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


def test_incremental_decode_matches_full_forward(pair):
    _, ours = pair
    ids = torch.randint(0, 97, (1, 9))
    full = ours(ids, ours.new_cache(1, 16))
    cache = ours.new_cache(1, 16)
    parts = [ours(ids[:, :5], cache)] + [ours(ids[:, i:i + 1], cache) for i in range(5, 9)]
    torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)
    assert cache.length == 9


def test_greedy_tokens_identical_to_hf_generate(pair):
    hf, ours = pair
    ids = torch.randint(0, 97, (2, 7))
    with torch.no_grad():
        ref = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=12,
                          min_new_tokens=12, do_sample=False, pad_token_id=0)[:, 7:]
    got = greedy_generate(ours, ids, 12)
    assert torch.equal(got, ref)


def test_cache_overflow_raises(pair):
    _, ours = pair
    with pytest.raises(ValueError):
        ours(torch.zeros(1, 5, dtype=torch.long), ours.new_cache(1, 4))
