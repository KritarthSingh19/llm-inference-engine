"""INT8 weight-only quantization (week 6).

Goal on the GTX 1650: FIT a bigger model (Qwen2.5-1.5B is ~6 GB in fp32, the card has
~3.2 GiB free), not speed. Weights are stored as int8; activations, the KV cache and
all arithmetic stay in the model's compute dtype (fp32 on this GPU, where fp16 matmul
is ~4x slower - results/gpu_microbench_20261211-031553.json).

Scheme: symmetric, one scale per OUTPUT row ("per-channel"):
    scale[j] = max_i |W[j, i]| / 127          q[j, i] = round(W[j, i] / scale[j])  in [-127, 127]
    W[j, i] ~= q[j, i] * scale[j]             error per weight <= scale[j] / 2
Because the scale belongs to the output row, it can be applied AFTER the matmul:
    y[j] = sum_i x[i] * q[j, i] * scale[j] = scale[j] * (x . q[j, :])
so each layer converts its int8 weights to the compute dtype once and multiplies the
small output by the scales - the weights are never scaled element by element.

The embedding table is quantized per row too (a row = one token). With tied embeddings
(Qwen2.5) the same int8 table serves the input embedding and the output projection
(lm_head). lm_head is converted in chunks of rows, because converting a 151,936 x 1,536
table at once would need ~0.93 GB of temporary fp32 memory.

Not exact by design: unlike the rest of the engine, a quantized model's outputs differ
from the original. Quality is measured with perplexity (scripts/quant_eval.py).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

QMAX = 127


def quantize_rows(weight: torch.Tensor, chunk_rows: int = 8192) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row int8: returns (q int8 [rows, cols], scale float32 [rows]).

    Computed in fp32 whatever the input dtype, `chunk_rows` rows at a time, so a large
    table (Qwen2.5-1.5B's 151,936 x 1,536 embedding) never needs full-size fp32
    temporaries. An all-zero row gets scale 1 so it stays exactly zero.
    """
    rows = weight.shape[0]
    q = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
    scale = torch.empty(rows, dtype=torch.float32, device=weight.device)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        w = weight[r0:r1].detach().to(torch.float32)
        max_abs = w.abs().amax(dim=1)
        s = torch.where(max_abs > 0, max_abs / QMAX, torch.ones_like(max_abs))
        q[r0:r1] = torch.round(w / s[:, None]).clamp_(-QMAX, QMAX).to(torch.int8)
        scale[r0:r1] = s
    return q, scale


def dequantize_rows(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return q.to(dtype) * scale.to(dtype)[:, None]


class Int8Linear(nn.Module):
    """Drop-in for nn.Linear with int8 weights and a per-output-row scale."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        q, scale = quantize_rows(linear.weight)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("qweight", q)                    # int8: untouched by .to(dtype)
        self.register_buffer("scale", scale)                  # float: follows .to(dtype)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.qweight.to(x.dtype)) * self.scale.to(x.dtype)
        return y if self.bias is None else y + self.bias

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, int8 per-row"


class Int8Embedding(nn.Module):
    """Drop-in for nn.Embedding (lookup) over an int8 table with one scale per token row."""

    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, compute_dtype: torch.dtype) -> None:
        super().__init__()
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale.to(compute_dtype))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.qweight[ids].to(self.scale.dtype) * self.scale[ids].unsqueeze(-1)


class Int8LMHead(nn.Module):
    """Output projection over an int8 table, computed `chunk_rows` vocabulary rows at a time.

    With tied embeddings it holds a reference to the embedding module and reads the
    same table, so the vocabulary matrix is stored once.
    """

    def __init__(self, table: nn.Module, chunk_rows: int = 16384) -> None:
        super().__init__()
        self.table = table          # an Int8Embedding (shared when tied)
        self.chunk_rows = chunk_rows

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, scale = self.table.qweight, self.table.scale
        vocab = q.shape[0]
        out = torch.empty(*x.shape[:-1], vocab, dtype=x.dtype, device=x.device)
        for r0 in range(0, vocab, self.chunk_rows):
            r1 = min(r0 + self.chunk_rows, vocab)
            out[..., r0:r1] = F.linear(x, q[r0:r1].to(x.dtype)) * scale[r0:r1].to(x.dtype)
        return out


LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@torch.no_grad()
def quantize_model(model, compute_dtype: torch.dtype = torch.float32):
    """Quantize a Transformer in place: all projection and MLP weights, the embedding table
    and lm_head. Norm weights and biases stay in `compute_dtype`. Returns the model.

    Do this on the CPU before moving the model to the GPU, so the GPU only ever holds the
    int8 weights. Layers are converted one at a time and their float weights released.
    """
    if getattr(model, "quantized", False):
        raise ValueError("model is already quantized")
    for layer in model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in LINEAR_NAMES:
                lin = getattr(parent, name, None)
                if isinstance(lin, nn.Linear):
                    setattr(parent, name, Int8Linear(lin))
    tied = model.cfg.tie_word_embeddings
    q, scale = quantize_rows(model.embed_tokens.weight)
    embed = Int8Embedding(q, scale, compute_dtype)
    if tied:
        head_table = embed
    else:
        hq, hscale = quantize_rows(model.lm_head.weight)
        head_table = Int8Embedding(hq, hscale, compute_dtype)
    model.embed_tokens = embed
    model.lm_head = Int8LMHead(head_table)
    model.quantized = True
    for p in model.parameters():                 # norms, biases -> compute dtype
        p.data = p.data.to(compute_dtype)
    return model


def weight_bytes(model) -> Dict[str, int]:
    """Bytes held by parameters and buffers, split into int8 and floating point, counting
    shared tensors (e.g. a tied embedding table) once. Non-persistent buffers are included."""
    seen, out = set(), {"int8": 0, "float": 0}
    for t in list(model.parameters()) + list(model.buffers()):
        key = (t.data_ptr(), t.numel(), t.dtype)
        if key in seen:
            continue
        seen.add(key)
        out["int8" if t.dtype == torch.int8 else "float"] += t.numel() * t.element_size()
    out["total"] = out["int8"] + out["float"]
    return out
