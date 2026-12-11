"""Independent PyTorch KV inference for fixed batches."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .gpt import GPT
from .llama import Llama, rotate


class Cache:
    def __init__(self, model: GPT | Llama, batch: int, capacity: int) -> None:
        c = model.cfg
        if batch < 1 or not 1 <= capacity <= c.context:
            raise ValueError("invalid cache dimensions")
        self.model = model
        self.position = 0
        self.storage = model.token.weight.new_empty(
            (
                c.layers,
                2,
                batch,
                getattr(c, "kv_heads", c.heads),
                capacity,
                c.width // c.heads,
            )
        )

    def reset(self) -> None:
        self.position = 0

    @torch.inference_mode()
    def append(self, ids: Tensor) -> Tensor:
        """Consume [B,T] IDs and return [B,T,V] logits."""
        model = self.model
        c = model.cfg
        _, _, b, kv, capacity, d = self.storage.shape
        start = self.position
        if ids.ndim != 2 or ids.size(0) != b or not 0 < ids.size(1) <= capacity - start:
            raise ValueError("invalid chunk")
        if ids.min() < 0 or ids.max() >= c.vocab_size:
            raise ValueError("invalid token")
        t = ids.size(1)
        end = start + t
        pos = torch.arange(start, end, device=ids.device)
        visible = pos[:, None] >= torch.arange(end, device=ids.device)
        x = model.token(ids)
        if isinstance(model, GPT):
            x = x + model.position(pos)
            layers = model.blocks
        else:
            freq = 10000.0 ** (-torch.arange(0, d, 2, device=ids.device) / d)
            angles = torch.outer(pos, freq)
            phase = torch.polar(torch.ones_like(angles), angles)
            layers = model.layers
        for layer, (keys, values) in zip(layers, self.storage, strict=True):
            if isinstance(model, GPT):
                q, k, v = (
                    layer.qkv(layer.norm1(x))
                    .view(b, t, 3, c.heads, d)
                    .permute(2, 0, 3, 1, 4)
                )
            else:
                norm = layer.attention_norm(x)
                q, k, v = (
                    proj(norm).view(b, t, -1, d).transpose(1, 2)
                    for proj in (layer.q, layer.k, layer.v)
                )
                q, k = rotate(q, phase), rotate(k, phase)
            keys[:, :, start:end] = k
            values[:, :, start:end] = v
            k = keys[:, :, :end].repeat_interleave(c.heads // kv, 1)
            v = values[:, :, :end].repeat_interleave(c.heads // kv, 1)
            scores = (q @ k.transpose(-1, -2)) * d**-0.5
            y = scores.masked_fill(~visible, -torch.inf).softmax(-1) @ v
            y = y.transpose(1, 2).reshape(b, t, c.width)
            if isinstance(model, GPT):
                x = x + layer.proj(y)
                x = x + layer.down(F.gelu(layer.up(layer.norm2(x))))
            else:
                x = x + layer.out(y)
                norm = layer.ffn_norm(x)
                x = x + layer.down(F.silu(layer.gate(norm)) * layer.up(norm))
        self.position = end
        return F.linear(model.norm(x), model.token.weight)
