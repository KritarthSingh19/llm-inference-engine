"""Our own decoder-only transformer for Qwen2 / Llama-family checkpoints (week 3).

Why write this instead of calling HF? Continuous batching and a paged KV cache
need full control over *where* K/V are stored and *which* tokens attend to what.
HF's model hides that. This file is the smallest faithful re-implementation:

  embed -> [RMSNorm -> attention(RoPE, GQA) -> +res -> RMSNorm -> SwiGLU MLP -> +res] x L
        -> RMSNorm -> lm_head

Two cache paths share the same weights and math:
  * forward(ids, ContiguousKVCache)  - week 3, rectangular batch, reference.
  * forward_paged(PagedBatch, pool)  - week 4, packed variable-length batch over
    a paged KV pool (see engine/paged.py). Attention is a plain PyTorch gather +
    batched matmul attention for all decode sequences, one SDPA call per prefill.

Supported: Qwen2 / Qwen2.5 (q/k/v bias, tied embeddings), Llama / TinyLlama.
Not supported (raises): rope_scaling, sliding-window attention.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from engine.paged import PagedBatch, PagedKVPool, build_batch

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    attention_bias: bool
    tie_word_embeddings: bool

    @classmethod
    def from_hf(cls, hf_cfg) -> "ModelConfig":
        model_type = getattr(hf_cfg, "model_type", "")
        if model_type not in ("qwen2", "llama"):
            raise NotImplementedError(f"model_type {model_type!r} not supported (qwen2, llama only)")
        rope_scaling = getattr(hf_cfg, "rope_scaling", None)
        if rope_scaling and rope_scaling.get("rope_type", rope_scaling.get("type")) not in (None, "default"):
            raise NotImplementedError(f"rope_scaling={rope_scaling} not implemented")
        if getattr(hf_cfg, "use_sliding_window", False):
            raise NotImplementedError("sliding-window attention not implemented")
        heads = hf_cfg.num_attention_heads
        if model_type == "qwen2":
            bias = True  # Qwen2 always has q/k/v bias
        else:
            bias = bool(getattr(hf_cfg, "attention_bias", False))
        return cls(
            vocab_size=hf_cfg.vocab_size,
            hidden_size=hf_cfg.hidden_size,
            intermediate_size=hf_cfg.intermediate_size,
            num_layers=hf_cfg.num_hidden_layers,
            num_heads=heads,
            num_kv_heads=getattr(hf_cfg, "num_key_value_heads", None) or heads,
            head_dim=getattr(hf_cfg, "head_dim", None) or hf_cfg.hidden_size // heads,
            rms_norm_eps=hf_cfg.rms_norm_eps,
            rope_theta=getattr(hf_cfg, "rope_theta", None)
            or (getattr(hf_cfg, "rope_parameters", None) or {}).get("rope_theta", 10000.0),
            max_position_embeddings=hf_cfg.max_position_embeddings,
            attention_bias=bias,
            tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", False)),
        )


# ------------------------------------------------------------------ KV cache
class ContiguousKVCache:
    """K/V buffers of shape [layers, batch, kv_heads, max_len, head_dim].

    Every row in the batch shares the same position counter (`length`), which is
    what static batching needs. Continuous batching (week 5) uses the paged cache.
    """

    def __init__(self, cfg: ModelConfig, batch: int, max_len: int, dtype, device) -> None:
        shape = (cfg.num_layers, batch, cfg.num_kv_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.length = 0

    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


# ------------------------------------------------------------------ building blocks
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()  # variance in fp32: fp16 overflows on x**2 for large activations
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype):
        """positions: [T] int64 -> cos, sin: [T, head_dim]."""
        freqs = torch.outer(positions.float(), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]; cos/sin: [T, D]."""
    return x * cos + _rotate_half(x) * sin


def apply_rope_packed(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [N, H, D]; cos/sin: [N, D] (one position per packed token)."""
    return x * cos[:, None, :] + _rotate_half(x) * sin[:, None, :]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg, self.layer_idx = cfg, layer_idx
        h, kv, d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, h * d, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, kv * d, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, kv * d, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(h * d, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, cache: ContiguousKVCache, start: int, mask) -> torch.Tensor:
        B, T, _ = x.shape
        h, kv, d = self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        q = self.q_proj(x).view(B, T, h, d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, kv, d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, kv, d).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # write new K/V into the cache, then attend over everything so far
        cache.k[self.layer_idx, :B, :, start:start + T] = k
        cache.v[self.layer_idx, :B, :, start:start + T] = v
        k_all = cache.k[self.layer_idx, :B, :, :start + T]
        v_all = cache.v[self.layer_idx, :B, :, :start + T]

        # GQA: each KV head serves h/kv query heads
        if kv != h:
            rep = h // kv
            k_all = k_all.repeat_interleave(rep, dim=1)
            v_all = v_all.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask,
                                             scale=1.0 / math.sqrt(d))
        return self.o_proj(out.transpose(1, 2).reshape(B, T, h * d))

    def forward_paged(self, x, cos, sin, pool: PagedKVPool, batch: PagedBatch) -> torch.Tensor:
        """x: [N, hidden] packed new tokens of all sequences."""
        N = x.shape[0]
        h, kv, d = self.cfg.num_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        q = self.q_proj(x).view(N, h, d)
        k = self.k_proj(x).view(N, kv, d)
        v = self.v_proj(x).view(N, kv, d)
        q, k = apply_rope_packed(q, cos, sin), apply_rope_packed(k, cos, sin)

        # 1) scatter every new token's K/V into its slot in the pool
        k_pool, v_pool = pool.k[self.layer_idx], pool.v[self.layer_idx]
        k_pool[batch.slot_mapping] = k
        v_pool[batch.slot_mapping] = v

        # 2) attend over each sequence's context, read through its block table
        out = torch.empty(N, h, d, dtype=q.dtype, device=q.device)
        scale = 1.0 / math.sqrt(d)
        gqa = kv != h  # SDPA shares each KV head across h // kv query heads, no copy

        # 2a) all decode sequences together, as plain batched matmuls.
        #     The g = h // kv query heads that share one KV head become g query
        #     ROWS, so each K/V head is read once for all of them. (A fused SDPA
        #     kernel tiles queries in blocks of 64; with 1 query token per head it
        #     wasted ~63/64 of each tile: 0.89 ms/layer on the GTX 1650 vs ~0.1 ms
        #     of memory traffic - see results/profile_step_b32_20261211-033552.json.)
        #     Keys are padded to the longest context; decode_mask hides the padding.
        if batch.decode_rows is not None:
            B, g = batch.decode_rows.numel(), h // kv
            qd = q[batch.decode_rows].view(B, kv, g, d)          # heads j*g..j*g+g-1 share KV head j
            kd = k_pool[batch.decode_slots].permute(0, 2, 3, 1)  # [B, kv, d, ctx]
            vd = v_pool[batch.decode_slots].permute(0, 2, 1, 3)  # [B, kv, ctx, d]
            scores = torch.matmul(qd, kd).float() * scale        # [B, kv, g, ctx], softmax in fp32
            scores = scores.masked_fill(~batch.decode_mask, float("-inf"))
            probs = scores.softmax(dim=-1).to(vd.dtype)
            od = torch.matmul(probs, vd)                         # [B, kv, g, d]
            out[batch.decode_rows] = od.reshape(B, h, d)

        # 2b) prefill sequences (few per step): one causal SDPA each
        for s in batch.prefill_seqs:
            rows = slice(s.query_start, s.query_start + s.query_len)
            qi = q[rows].transpose(0, 1).unsqueeze(0)                    # [1, h, ql, d]
            ki = k_pool[s.context_slots].transpose(0, 1).unsqueeze(0)    # [1, kv, ctx, d]
            vi = v_pool[s.context_slots].transpose(0, 1).unsqueeze(0)
            oi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=s.attn_mask,
                                                scale=scale, enable_gqa=gqa)
            out[rows] = oi[0].transpose(0, 1)
        return self.o_proj(out.reshape(N, h * d))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, cache, start, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, start, mask)
        return x + self.mlp(self.post_attention_layernorm(x))

    def forward_paged(self, x, cos, sin, pool, batch):
        x = x + self.self_attn.forward_paged(self.input_layernorm(x), cos, sin, pool, batch)
        return x + self.mlp(self.post_attention_layernorm(x))


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @property
    def device(self) -> torch.device:
        """Where the model runs. Read from the final norm, which is never quantized."""
        return self.norm.weight.device

    @property
    def dtype(self) -> torch.dtype:
        """Compute dtype of activations and KV cache (INT8 weights are converted to this)."""
        return self.norm.weight.dtype

    def new_cache(self, batch: int, max_len: int) -> ContiguousKVCache:
        return ContiguousKVCache(self.cfg, batch, max_len, self.dtype, self.device)

    def new_paged_pool(self, num_blocks: int, block_size: int) -> PagedKVPool:
        c = self.cfg
        return PagedKVPool(c.num_layers, c.num_kv_heads, c.head_dim, num_blocks, block_size,
                           self.dtype, self.device)

    @torch.inference_mode()
    def forward_paged(self, batch: PagedBatch, pool: PagedKVPool, last_only: bool = False) -> torch.Tensor:
        """Run one packed step. Returns logits [N, V], or [num_seqs, V] if last_only.

        last_only skips the vocab projection for every token except each
        sequence's last one - the only logits sampling needs. With a 152k vocab
        that saves a lot of memory on long prompts.
        """
        x = self.embed_tokens(batch.input_ids)
        cos, sin = self.rotary(batch.positions, x.dtype)
        for layer in self.layers:
            x = layer.forward_paged(x, cos, sin, pool, batch)
        if last_only:
            x = x[batch.last_token_rows]
        return self.lm_head(self.norm(x))

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, cache: ContiguousKVCache) -> torch.Tensor:
        """input_ids: [B, T] new tokens. Appends to `cache`. Returns logits [B, T, V]."""
        B, T = input_ids.shape
        start = cache.length
        if start + T > cache.max_len:
            raise ValueError(f"cache full: {start}+{T} > {cache.max_len}")
        device = input_ids.device
        positions = torch.arange(start, start + T, device=device)
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary(positions, x.dtype)

        # causal mask over [new queries] x [all keys]; None for 1-token decode (all visible)
        mask = None
        if T > 1:
            q_pos = positions.view(T, 1)
            k_pos = torch.arange(start + T, device=device).view(1, start + T)
            mask = k_pos <= q_pos  # bool: True = may attend

        for layer in self.layers:
            x = layer(x, cos, sin, cache, start, mask)
        cache.length = start + T
        return self.lm_head(self.norm(x))


# ------------------------------------------------------------------ loading
_HF_PREFIX = "model."


def load_state_from_hf(model: Transformer, hf_state: Dict[str, torch.Tensor]) -> None:
    """Put HF Qwen2/Llama weights into `model`. Strict: every tensor must match.

    The HF tensors are *adopted* (load_state_dict(assign=True)), not copied, so `model`
    may be built on the meta device and no second copy of the weights is ever made.
    """
    own = model.state_dict()
    mapped: Dict[str, torch.Tensor] = {}
    for name, tensor in hf_state.items():
        if name.endswith("rotary_emb.inv_freq"):
            continue
        if name == "lm_head.weight":
            if model.cfg.tie_word_embeddings:
                continue
            mapped[name] = tensor
        elif name.startswith(_HF_PREFIX):
            mapped[name[len(_HF_PREFIX):]] = tensor
        else:
            raise KeyError(f"unexpected HF tensor {name}")
    expected = {k for k in own if not (model.cfg.tie_word_embeddings and k == "lm_head.weight")}
    missing, extra = expected - set(mapped), set(mapped) - expected
    if missing or extra:
        raise KeyError(f"weight mismatch. missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
    for k, t in mapped.items():
        if own[k].shape != t.shape:
            raise ValueError(f"shape mismatch for {k}: ours {tuple(own[k].shape)} vs HF {tuple(t.shape)}")
    model.load_state_dict(mapped, strict=False, assign=True)  # strict check done above
    if model.cfg.tie_word_embeddings:  # assign replaced embed_tokens.weight: tie lm_head to it again
        model.lm_head.weight = model.embed_tokens.weight


def from_hf_model(hf_model, dtype: Optional[torch.dtype] = None, device=None) -> Transformer:
    """Build our Transformer from an already-loaded HF model, sharing its weight tensors.

    The structure is created on the meta device (no memory), then the HF tensors are
    adopted. Without this, loading Qwen2.5-1.5B made a second full fp32 copy (~6 GB of
    RAM) next to the checkpoint. Converting dtype or device afterwards copies as usual;
    if neither changes, the two models share storage (weights are never modified).
    """
    cfg = ModelConfig.from_hf(hf_model.config)
    with torch.device("meta"):
        model = Transformer(cfg)
    load_state_from_hf(model, hf_model.state_dict())
    model.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)  # its buffer was created on meta
    leftover = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if leftover:
        raise RuntimeError(f"tensors not loaded from the checkpoint: {leftover[:5]}")
    p = next(hf_model.parameters())
    return model.to(dtype=dtype or p.dtype, device=device or p.device).eval()


def load_pretrained(model_id: str, dtype: torch.dtype, device, quant: Optional[str] = None) -> Transformer:
    """Load a HF checkpoint on the CPU, convert it, then move it to `device`.

    dtype: compute dtype (activations, KV cache; weights too unless quantized).
    quant: None, or "int8" for int8 weights (engine/quant.py).

    Everything is prepared on the CPU first, so the GPU only ever receives the final
    weights - one copy, already quantized if requested. For int8 the checkpoint is read
    in bfloat16 (Qwen2.5's own storage format: no rounding, half the RAM of fp32) and
    quantized layer by layer.
    """
    from transformers import AutoModelForCausalLM

    if quant not in (None, "int8"):
        raise ValueError(f"unknown quant {quant!r}; use None or 'int8'")
    load_dtype = torch.bfloat16 if quant == "int8" else dtype
    hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype)
    model = from_hf_model(hf, dtype=load_dtype, device="cpu")
    del hf  # our model holds the only references to the weights now
    if quant == "int8":
        from engine.quant import quantize_model

        quantize_model(model, compute_dtype=dtype)
    return model.to(device=device, dtype=dtype)


@torch.inference_mode()
def greedy_generate(model: Transformer, prompt_ids: torch.Tensor, max_new_tokens: int):
    """prompt_ids: [B, T] (same length per row). Returns generated ids [B, max_new_tokens]."""
    B, T = prompt_ids.shape
    cache = model.new_cache(B, T + max_new_tokens)
    logits = model(prompt_ids, cache)
    nxt = logits[:, -1].argmax(-1, keepdim=True)
    out = [nxt]
    for _ in range(max_new_tokens - 1):
        logits = model(nxt, cache)
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out.append(nxt)
    return torch.cat(out, dim=1)


@torch.inference_mode()
def paged_greedy_generate(model: Transformer, prompts: List[List[int]], max_new_tokens: int,
                          block_size: int = 16, pool: Optional[PagedKVPool] = None) -> List[List[int]]:
    """Greedy-decode several prompts of DIFFERENT lengths together, no padding.

    Blocks are reserved step by step as each sequence grows and released at the
    end, so a pool passed in comes back with every block free.
    """
    device = model.device
    if pool is None:
        need = sum(-(-(len(p) + max_new_tokens) // block_size) for p in prompts)
        pool = model.new_paged_pool(need, block_size)
    tables = [pool.new_table() for _ in prompts]
    cached = [0] * len(prompts)
    pending = [list(p) for p in prompts]
    outputs: List[List[int]] = [[] for _ in prompts]
    try:
        for _ in range(max_new_tokens):
            items = []
            for i, table in enumerate(tables):
                table.ensure_capacity(cached[i] + len(pending[i]))
                items.append((pending[i], cached[i], table))
            batch = build_batch(items, device)
            nxt = model.forward_paged(batch, pool, last_only=True).argmax(-1).tolist()
            for i, tok in enumerate(nxt):
                cached[i] += len(pending[i])
                outputs[i].append(tok)
                pending[i] = [tok]
    finally:
        for table in tables:
            table.release()
    return outputs
