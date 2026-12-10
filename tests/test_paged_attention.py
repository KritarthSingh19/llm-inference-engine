"""Paged KV cache must give the same results as the contiguous cache (week 4).

The contiguous path is already proven equal to HuggingFace, so
paged == contiguous  =>  paged == HF. Tiny random models, CPU, float32.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from engine.model import from_hf_model, greedy_generate, paged_greedy_generate  # noqa: E402
from engine.paged import build_batch, context_slots  # noqa: E402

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


def contiguous_logits(model, ids):
    return model(torch.tensor([ids]), model.new_cache(1, len(ids)))[0]


def fragment(pool):
    """Shuffle the free list so sequences get non-adjacent, out-of-order blocks."""
    a = pool.allocator
    taken = [a.allocate() for _ in range(a.num_blocks)]
    for b in taken[::2] + taken[1::2][::-1]:
        a.free(b)


def test_context_slots_follow_block_table(model):
    pool = model.new_paged_pool(num_blocks=8, block_size=4)
    fragment(pool)
    t = pool.new_table()
    t.ensure_capacity(10)
    slots = context_slots(t, 10).tolist()
    assert slots == [t.slot(p) for p in range(10)]
    assert slots[4] != slots[3] + 1  # really non-contiguous
    t.release()


def test_paged_prefill_matches_contiguous_for_ragged_batch(model):
    prompts = [[5, 9, 2, 7, 1], [3, 3, 8, 1, 4, 6, 2, 9, 11], [42]]
    pool = model.new_paged_pool(num_blocks=16, block_size=4)
    fragment(pool)
    tables = [pool.new_table() for _ in prompts]
    for p, t in zip(prompts, tables):
        t.ensure_capacity(len(p))
    batch = build_batch([(p, 0, t) for p, t in zip(prompts, tables)], "cpu")
    logits = model.forward_paged(batch, pool)
    for p, s in zip(prompts, batch.seqs):
        got = logits[s.query_start:s.query_start + s.query_len]
        torch.testing.assert_close(got, contiguous_logits(model, p), atol=1e-5, rtol=1e-5)


def test_prefill_and_decode_share_one_step(model):
    """The continuous-batching case: A decodes while B prefills in the same batch."""
    a_prompt, b_prompt = [4, 8, 15, 16, 23], [42, 7, 7, 1, 9, 30, 2]
    pool = model.new_paged_pool(num_blocks=16, block_size=4)
    ta, tb = pool.new_table(), pool.new_table()
    ta.ensure_capacity(len(a_prompt))
    model.forward_paged(build_batch([(a_prompt, 0, ta)], "cpu"), pool)

    a_next = 11
    ta.ensure_capacity(len(a_prompt) + 1)
    tb.ensure_capacity(len(b_prompt))
    batch = build_batch([([a_next], len(a_prompt), ta), (b_prompt, 0, tb)], "cpu")
    logits = model.forward_paged(batch, pool)

    sa, sb = batch.seqs
    torch.testing.assert_close(logits[sa.query_start], contiguous_logits(model, a_prompt + [a_next])[-1],
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(logits[sb.query_start:sb.query_start + sb.query_len],
                               contiguous_logits(model, b_prompt), atol=1e-5, rtol=1e-5)


def test_paged_generate_equals_contiguous_greedy(model):
    """Different-length prompts decoded together, crossing several block boundaries."""
    prompts = [[1, 2, 3], [9, 8, 7, 6, 5, 4, 3], [50, 60]]
    pool = model.new_paged_pool(num_blocks=32, block_size=4)
    fragment(pool)
    got = paged_greedy_generate(model, prompts, max_new_tokens=14, pool=pool)
    for p, out in zip(prompts, got):
        ref = greedy_generate(model, torch.tensor([p]), 14)[0].tolist()
        assert out == ref
    assert pool.allocator.num_free_blocks == pool.allocator.num_blocks  # nothing leaked


def test_last_only_matches_full_logits(model):
    prompts = [[3, 1, 4, 1, 5], [9, 2, 6]]
    pool = model.new_paged_pool(num_blocks=8, block_size=4)
    tables = [pool.new_table() for _ in prompts]
    for p, t in zip(prompts, tables):
        t.ensure_capacity(len(p))
    batch = build_batch([(p, 0, t) for p, t in zip(prompts, tables)], "cpu")
    full = model.forward_paged(batch, pool)
    last = model.forward_paged(batch, pool, last_only=True)
    torch.testing.assert_close(last, full[batch.last_token_rows])


def test_build_batch_rejects_missing_capacity(model):
    pool = model.new_paged_pool(num_blocks=4, block_size=4)
    t = pool.new_table()
    t.ensure_capacity(4)
    with pytest.raises(ValueError):
        build_batch([([1, 2, 3, 4, 5], 0, t)], "cpu")


def test_batched_decode_with_ragged_contexts(model):
    """Several decodes of very different context lengths in ONE step.

    The padded decode path pads short contexts with slots from block 0, which
    here holds another sequence's real K/V - the mask must hide it completely.
    """
    prompts = [[7], [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22], [3, 1, 4, 1, 5]]
    pool = model.new_paged_pool(num_blocks=16, block_size=4)
    fragment(pool)
    tables = [pool.new_table() for _ in prompts]
    for p, t in zip(prompts, tables):
        t.ensure_capacity(len(p))
    model.forward_paged(build_batch([(p, 0, t) for p, t in zip(prompts, tables)], "cpu"), pool)

    nxt = [11, 12, 13]
    for p, t in zip(prompts, tables):
        t.ensure_capacity(len(p) + 1)
    batch = build_batch([([n], len(p), t) for p, n, t in zip(prompts, nxt, tables)], "cpu")
    assert batch.decode_rows is not None and not batch.prefill_seqs
    assert batch.decode_slots.shape == (3, max(len(p) for p in prompts) + 1)
    logits = model.forward_paged(batch, pool)
    for i, (p, n) in enumerate(zip(prompts, nxt)):
        torch.testing.assert_close(logits[i], contiguous_logits(model, p + [n])[-1], atol=1e-5, rtol=1e-5)


def test_one_token_prompt_goes_through_decode_path(model):
    pool = model.new_paged_pool(num_blocks=4, block_size=4)
    t = pool.new_table()
    t.ensure_capacity(1)
    batch = build_batch([([9], 0, t)], "cpu")
    assert batch.decode_rows is not None and not batch.prefill_seqs
    torch.testing.assert_close(model.forward_paged(batch, pool)[0], contiguous_logits(model, [9])[-1],
                               atol=1e-5, rtol=1e-5)
