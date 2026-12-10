"""Independent CPU row-wise weight-only reference."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .gpt import GPT, Config
from .llama import Llama, LlamaConfig

SCHEME = "orvaxis-i8-row-v1"


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.dtype != torch.float32 or x.ndim != 2 or not x.isfinite().all():
        raise ValueError("expected finite FP32 matrix")
    peak = x.abs().amax(1)
    scale = torch.where(peak == 0, 1.0, peak / 127)
    if not (scale > 0).all() or not (scale * 127).isfinite().all():
        raise ValueError("unrepresentable scale")
    return (x / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale


def expand(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    if (
        q.dtype != torch.int8
        or q.ndim != 2
        or (q == -128).any()
        or s.dtype != torch.float32
        or s.shape != (q.shape[0],)
        or not (s > 0).all()
    ):
        raise ValueError("invalid row encoding")
    x = q.float() * s[:, None]
    if not x.isfinite().all():
        raise ValueError("nonfinite matrix")
    return x


def load_int8(path: Path) -> GPT | Llama:
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if set(meta) != {SCHEME}:
            raise ValueError("invalid scheme")
        cfg = json.loads(meta[SCHEME])
        with torch.device("cpu"):
            model = (
                Llama(LlamaConfig(**cfg)) if "kv_heads" in cfg else GPT(Config(**cfg))
            )
        state = model.state_dict()
        expected = set(state) | {k + ".scale" for k, v in state.items() if v.ndim == 2}
        if set(f.keys()) != expected:
            raise ValueError("invalid tensor names")
        for k, v in state.items():
            x = f.get_tensor(k)
            if x.shape != v.shape:
                raise ValueError("invalid shape")
            if v.ndim == 2:
                x = expand(x, f.get_tensor(k + ".scale"))
            elif x.dtype != torch.float32 or not x.isfinite().all():
                raise ValueError("invalid vector")
            state[k] = x
        model.load_state_dict(state, strict=True, assign=True)
        return model.eval()
