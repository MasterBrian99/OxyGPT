"""CPU FP32 pre-normalized decoder. Linear weights use [output, input] order."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 256
    width: int = 128
    layers: int = 4
    heads: int = 4
    ffn: int = 512

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in asdict(self).values()):
            raise ValueError("all model dimensions must be positive integers")
        if self.width % self.heads:
            raise ValueError("heads must divide width")


class Block(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(cfg.width, eps=1e-5)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width, eps=1e-5)
        self.up = nn.Linear(cfg.width, cfg.ffn)
        self.down = nn.Linear(cfg.ffn, cfg.width)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        batch, length, width = x.shape
        depth = width // self.heads
        # [B,T,3,H,D] -> three [B,H,T,D] tensors
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(batch, length, 3, self.heads, depth)
            .permute(2, 0, 3, 1, 4)
        )
        scores = (q @ k.transpose(-2, -1)) * depth**-0.5
        weights = scores.masked_fill(mask, -torch.inf).softmax(dim=-1)
        merged = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.proj(merged)
        return x + self.down(F.gelu(self.up(self.norm2(x)), approximate="none"))


class GPT(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.width)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width, eps=1e-5)
        self.register_buffer(
            "mask",
            torch.ones(cfg.context, cfg.context, dtype=torch.bool).triu(1),
            persistent=False,
        )
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, ids: Tensor) -> Tensor:
        """Map integer token IDs [B,T] to raw vocabulary logits [B,T,V]."""
        if (
            ids.ndim != 2
            or not ids.shape[0]
            or not 1 <= ids.shape[1] <= self.cfg.context
        ):
            raise ValueError("expected nonempty [batch, time] within context")
        length = ids.shape[1]
        x = self.token(ids) + self.position(torch.arange(length, device=ids.device))
        for block in self.blocks:
            x = block(x, self.mask[:length, :length])
        return F.linear(self.norm(x), self.token.weight)

    @torch.no_grad()
    def generate(self, ids: Tensor, steps: int) -> Tensor:
        """Greedy continuation, cropping the prefix to the trained context."""
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        for _ in range(steps):
            logits = self(ids[:, -self.cfg.context :])
            ids = torch.cat((ids, logits[:, -1].argmax(-1, keepdim=True)), dim=1)
        return ids

    def export(self, path: Path) -> None:
        save_file(
            self.state_dict(),
            path,
            metadata={
                "format": "orvaxis-gpt-v1",
                "config": json.dumps(asdict(self.cfg)),
            },
        )

    @classmethod
    def load(cls, path: Path) -> "GPT":
        with safe_open(path, framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            if metadata.get("format") != "orvaxis-gpt-v1":
                raise ValueError("unsupported GPT format")
            model = cls(Config(**json.loads(metadata["config"])))
            names = file.keys()
            state = {key: file.get_tensor(key) for key in names}
            if any(t.dtype != torch.float32 for t in state.values()):
                raise ValueError("reference weights must be float32")
            model.load_state_dict(state, strict=True)
        return model.eval()


def loss(model: GPT, ids: Tensor, targets: Tensor) -> Tensor:
    """Mean negative log likelihood for aligned, already shifted targets."""
    if targets.shape != ids.shape:
        raise ValueError("targets must match input shape")
    return F.cross_entropy(model(ids).transpose(1, 2), targets)
