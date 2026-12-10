"""Independent CPU FP32 reference for the orvaxis-llama-v1 decoder."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional as F

from .gpt import Config


@dataclass(frozen=True, kw_only=True)
class LlamaConfig(Config):
    kv_heads: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.heads % self.kv_heads or (self.width // self.heads) % 2:
            raise ValueError("invalid grouped attention or rotary dimensions")


def rotate(x: Tensor, phase: Tensor) -> Tensor:
    """Apply complex rotation to adjacent pairs in [B,H,T,D]."""
    pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phase).flatten(-2)


class Layer(nn.Module):
    def __init__(self, cfg: LlamaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        kv = w // cfg.heads * cfg.kv_heads
        self.attention_norm = nn.RMSNorm(w, eps=1e-5)
        self.q = nn.Linear(w, w, bias=False)
        self.k = nn.Linear(w, kv, bias=False)
        self.v = nn.Linear(w, kv, bias=False)
        self.out = nn.Linear(w, w, bias=False)
        self.ffn_norm = nn.RMSNorm(w, eps=1e-5)
        self.gate = nn.Linear(w, cfg.ffn, bias=False)
        self.up = nn.Linear(w, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, w, bias=False)

    def forward(
        self, x: Tensor, phase: Tensor, trace: dict[str, Tensor] | None = None
    ) -> Tensor:
        b, t, w = x.shape
        d = w // self.cfg.heads
        groups = self.cfg.heads // self.cfg.kv_heads
        norm = self.attention_norm(x)

        def project(linear: nn.Linear) -> Tensor:
            return linear(norm).view(b, t, -1, d).transpose(1, 2)

        q = rotate(project(self.q), phase)
        k = rotate(project(self.k), phase).repeat_interleave(groups, 1)
        v = project(self.v).repeat_interleave(groups, 1)
        scores = (q @ k.transpose(-2, -1)) / d**0.5
        mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
        attention = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
        out = self.out(attention.transpose(1, 2).reshape(b, t, w))
        if trace is not None:
            trace.update(norm1=norm, q=q, k=k, v=v, attention=out)
        x = x + out
        norm = self.ffn_norm(x)
        ffn = self.down(F.silu(self.gate(norm)) * self.up(norm))
        if trace is not None:
            trace.update(norm2=norm, ffn=ffn, block=x + ffn)
        return x + ffn


class Llama(nn.Module):
    def __init__(self, cfg: LlamaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.width)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.width, eps=1e-5)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids: Tensor, trace: dict[str, Tensor] | None = None) -> Tensor:
        if ids.ndim != 2 or not ids.size(0) or not 1 <= ids.size(1) <= self.cfg.context:
            raise ValueError("invalid batch or context")
        d = self.cfg.width // self.cfg.heads
        freq = 10000.0 ** (-torch.arange(0, d, 2, device=ids.device) / d)
        angles = torch.outer(torch.arange(ids.size(1), device=ids.device), freq)
        phase = torch.polar(torch.ones_like(angles), angles)
        x = self.token(ids)
        if trace is not None:
            trace["token"] = x
        for layer in self.layers:
            x = layer(x, phase, trace)
        norm = self.norm(x)
        if trace is not None:
            trace["final_norm"] = norm
        return F.linear(norm, self.token.weight)

    def export(self, path: Path) -> None:
        metadata = {
            "format": "orvaxis-llama-v1",
            "config": json.dumps(asdict(self.cfg)),
        }
        save_file(self.state_dict(), path, metadata=metadata)

    @classmethod
    def load(cls, path: Path) -> "Llama":
        with safe_open(path, framework="pt", device="cpu") as file:
            meta = file.metadata() or {}
            if meta.get("format") != "orvaxis-llama-v1":
                raise ValueError("unsupported Llama format")
            cfg = LlamaConfig(**json.loads(meta["config"]))
            names = file.keys()
            if len(names) != 2 + 9 * cfg.layers:
                raise ValueError("invalid tensor count")
            state = {key: file.get_tensor(key) for key in names}
            if any(
                t.dtype != torch.float32 or not t.isfinite().all()
                for t in state.values()
            ):
                raise ValueError("expected finite FP32 weights")
            with torch.device("meta"):
                model = cls(cfg)
            model.load_state_dict(state, strict=True, assign=True)
            return model.eval()
