"""INT8 weight-only quantization and the low-memory loader (week 6). Tiny models, CPU."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
import torch.nn.functional as F  # noqa: E402

from engine.engine import LLMEngine  # noqa: E402
from engine.model import from_hf_model, greedy_generate, load_pretrained  # noqa: E402
from engine.quant import (Int8Embedding, Int8Linear, Int8LMHead, dequantize_rows,  # noqa: E402
                          quantize_model, quantize_rows, weight_bytes)

VOCAB = 97


def tiny_hf(kind):
    torch.manual_seed(0)
    common = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6)
    if kind == "qwen2":
        hf = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**common, tie_word_embeddings=True))
    else:
        hf = transformers.LlamaForCausalLM(transformers.LlamaConfig(**common, tie_word_embeddings=False))
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if n.endswith("bias") or "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    return hf.float().eval()


@pytest.fixture(params=["qwen2", "llama"])
def kind(request):
    return request.param


# ---------------------------------------------------------------- the maths
def test_quantize_rows_error_bound_range_and_zero_row():
    torch.manual_seed(1)
    w = torch.randn(50, 33) * torch.logspace(-3, 1, 50)[:, None]   # rows of very different size
    w[7] = 0.0
    q, s = quantize_rows(w)
    assert q.dtype == torch.int8 and int(q.abs().max()) <= 127
    err = (w - dequantize_rows(q, s)).abs()
    # at most half a quantization step per weight, plus fp32 rounding of the product q * scale
    assert torch.all(err <= s[:, None] / 2 + 1e-6 * w.abs() + 1e-9)
    assert torch.all(dequantize_rows(q, s)[7] == 0)
    assert torch.all(q.abs().amax(dim=1)[torch.arange(50) != 7] == 127)  # each row uses the full range


def test_chunked_quantization_matches_one_shot():
    w = torch.randn(1000, 17)
    q1, s1 = quantize_rows(w, chunk_rows=1000)
    q2, s2 = quantize_rows(w, chunk_rows=64)
    assert torch.equal(q1, q2) and torch.equal(s1, s2)


def test_int8_linear_equals_linear_with_dequantized_weight():
    torch.manual_seed(2)
    lin = torch.nn.Linear(24, 40, bias=True)
    ql = Int8Linear(lin)
    x = torch.randn(5, 24)
    ref = F.linear(x, dequantize_rows(ql.qweight, ql.scale), lin.bias)
    torch.testing.assert_close(ql(x), ref, atol=1e-5, rtol=1e-5)


def test_embedding_and_chunked_lm_head_match_dequantized_table():
    torch.manual_seed(3)
    table = torch.randn(VOCAB, 16)
    q, s = quantize_rows(table)
    emb = Int8Embedding(q, s, torch.float32)
    head = Int8LMHead(emb, chunk_rows=7)                           # 97 rows in uneven chunks
    deq = dequantize_rows(q, s)
    ids = torch.tensor([[0, 5, 96], [3, 3, 1]])
    torch.testing.assert_close(emb(ids), deq[ids])
    x = torch.randn(2, 3, 16)
    torch.testing.assert_close(head(x), x @ deq.T, atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------- whole model
def test_quantize_model_replaces_layers_and_cuts_weight_memory(kind):
    model = from_hf_model(tiny_hf(kind), dtype=torch.float32, device="cpu")
    before = weight_bytes(model)
    quantize_model(model)
    attn, mlp = model.layers[0].self_attn, model.layers[0].mlp
    assert all(isinstance(getattr(attn, n), Int8Linear) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
    assert all(isinstance(getattr(mlp, n), Int8Linear) for n in ("gate_proj", "up_proj", "down_proj"))
    assert isinstance(model.embed_tokens, Int8Embedding) and isinstance(model.lm_head, Int8LMHead)
    if kind == "qwen2":                                         # tied: one table for both
        assert model.lm_head.table is model.embed_tokens
    after = weight_bytes(model)
    assert after["int8"] > 0 and after["total"] < 0.35 * before["total"]
    with pytest.raises(ValueError):
        quantize_model(model)


def test_quantized_logits_stay_close_to_fp32(kind):
    hf = tiny_hf(kind)
    ref_model = from_hf_model(hf, dtype=torch.float32, device="cpu")
    q_model = quantize_model(from_hf_model(hf, dtype=torch.float32, device="cpu"))
    ids = torch.randint(0, VOCAB, (1, 12), generator=torch.Generator().manual_seed(4))
    ref = ref_model(ids, ref_model.new_cache(1, 12))[0]
    got = q_model(ids, q_model.new_cache(1, 12))[0]
    cos = F.cosine_similarity(got, ref, dim=-1)
    assert float(cos.min()) > 0.99
    assert float((got - ref).norm() / ref.norm()) < 0.05


def test_engine_with_int8_model_equals_its_own_greedy(kind):
    """Quantization changes the numbers, but batching still must not: same exactness chain."""
    model = quantize_model(from_hf_model(tiny_hf(kind), dtype=torch.float32, device="cpu"))
    # Same workload as test_engine.py's preemption test: 5 requests needing ~70 KV slots at
    # their peak, in a pool of 8 blocks x 4 slots = 32, so requests are preempted and recomputed.
    prompts = [[1, 2, 3, 4, 5], [9, 8, 7], [10, 20, 30, 40, 50, 60, 70, 80, 90], [33], [5, 5, 5, 5]]
    lens = [6, 13, 4, 11, 9]
    engine = LLMEngine(model, num_blocks=8, block_size=4)
    outs = engine.generate(prompts, lens)
    for p, n, out in zip(prompts, lens, outs):
        assert out == greedy_generate(model, torch.tensor([p]), n)[0].tolist()
    assert engine.num_preemptions > 0 and engine.recomputed_tokens > 0
    assert engine.pool.allocator.num_free_blocks == 8


# ------------------------------------------------------------------ loader
def test_loader_shares_tensors_ties_embeddings_and_builds_rotary(kind):
    hf = tiny_hf(kind)
    model = from_hf_model(hf, dtype=torch.float32, device="cpu")
    hf_state = hf.state_dict()
    assert model.layers[0].mlp.up_proj.weight.data_ptr() == hf_state["model.layers.0.mlp.up_proj.weight"].data_ptr()
    if kind == "qwen2":
        assert model.lm_head.weight is model.embed_tokens.weight
    else:
        assert model.lm_head.weight.data_ptr() != model.embed_tokens.weight.data_ptr()
    assert not model.rotary.inv_freq.is_meta
    assert model.device.type == "cpu" and model.dtype == torch.float32


def test_load_pretrained_rejects_unknown_quant():
    with pytest.raises(ValueError):
        load_pretrained("unused/model-id", torch.float32, "cpu", quant="int4")
