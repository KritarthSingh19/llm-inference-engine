"""server.app.IncrementalDetokenizer against real tokenizer types, trained here (no download).

The streamed pieces must join to exactly what a full decode gives, for byte-level BPE (Qwen2,
GPT-2 style) and for SentencePiece-style tokenizers (Llama style, which drop the first token's
leading space) - while decoding only a short window per token.
"""
import random

import pytest

tokenizers = pytest.importorskip("tokenizers")
pytest.importorskip("fastapi")

from server.app import IncrementalDetokenizer  # noqa: E402

TEXT = [
    "Paged attention keeps the KV cache in fixed-size blocks, like pages in an operating system.",
    "Continuous batching rebuilds the batch at every step; finished requests leave at once.",
    "Unicode matters: café, naïve, 東京, 北京大学, emoji 🚀🔥🙂 and 한국어 text all stream correctly.",
    "  Leading spaces,\ttabs and\nnew lines   are kept as they are.",
]


def trained(kind):
    if kind == "bytelevel":
        tok = tokenizers.ByteLevelBPETokenizer()
    else:
        tok = tokenizers.SentencePieceBPETokenizer()
    # A small vocabulary leaves many characters split across several tokens - the hard case.
    tok.train_from_iterator(TEXT * 20, vocab_size=300, min_frequency=2, special_tokens=["<eos>"])
    return tok


@pytest.fixture(scope="module", params=["bytelevel", "sentencepiece"])
def tok(request):
    return trained(request.param)


def stream(tok, ids):
    d = IncrementalDetokenizer(tok)
    return [d.add(i) for i in ids], d


@pytest.mark.parametrize("text", TEXT)
def test_pieces_join_to_the_full_decode(tok, text):
    ids = tok.encode(text).ids
    pieces, d = stream(tok, ids)
    full = tok.decode(ids, skip_special_tokens=True)
    assert "".join(pieces) == d.text == full
    assert all("�" not in p for p in pieces)        # no half characters ever sent


def test_split_characters_are_held_back_then_released(tok):
    if not isinstance(tok, tokenizers.ByteLevelBPETokenizer):
        pytest.skip("SentencePiece-style tokenizer without byte fallback: characters are never split")
    # Not in the training text, so BPE can never merge all of its 4 bytes into one token
    # (its first bytes may merge, being shared with emoji that are in the text).
    ids = tok.encode("🦀").ids
    assert len(ids) >= 2
    pieces, d = stream(tok, ids)
    assert pieces == [""] * (len(ids) - 1) + ["🦀"] and d.text == "🦀"


def test_special_tokens_add_no_text(tok):
    eos = tok.token_to_id("<eos>")
    ids = tok.encode("café 東京").ids
    pieces, d = stream(tok, ids[:3] + [eos] + ids[3:])
    assert d.text == tok.decode(ids, skip_special_tokens=True)


def test_random_token_streams_match_full_decode(tok):
    """Arbitrary id sequences (as a model might produce) - including ones that end mid-character."""
    rng = random.Random(0)
    vocab = tok.get_vocab_size()
    for _ in range(200):
        ids = [rng.randrange(vocab) for _ in range(rng.randrange(1, 40))]
        pieces, d = stream(tok, ids)
        full = tok.decode(ids, skip_special_tokens=True)
        if full.endswith("�"):
            # The last character is incomplete: it is held back, everything before it is sent.
            assert full.startswith(d.text)
        else:
            assert "".join(pieces) == d.text == full


def test_each_call_decodes_a_short_window(tok):
    """The point of the change: per-token decode work no longer grows with the output length."""
    lengths = []

    class Counting:
        def decode(self, ids, skip_special_tokens=True):
            lengths.append(len(ids))
            return tok.decode(ids, skip_special_tokens=skip_special_tokens)

    ids = tok.encode(" ".join(TEXT)).ids * 8
    assert len(ids) > 300
    stream(Counting(), ids)
    assert max(lengths) <= 12            # the old version decoded up to len(ids) tokens per call
