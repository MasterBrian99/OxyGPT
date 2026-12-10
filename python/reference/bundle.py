"""Load the version 1 Rust inference directory on CPU."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .gpt import GPT
from .llama import Llama
from .quant import SCHEME, load_int8


@torch.no_grad()
def load_bundle(path: Path) -> tuple[GPT | Llama, Tokenizer]:
    files = ("config.json", "metadata.json", "model.safetensors", "tokenizer.json")
    hashes = {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in files
    }
    if hashes != json.loads((path / "checksums.json").read_text()):
        raise ValueError("invalid bundle checksums")
    meta = json.loads((path / "metadata.json").read_text())
    model_type = Llama if meta["architecture"] == "orvaxis-llama-v1" else GPT
    quantized = meta["version"] == 2 and meta["dtype"] == SCHEME
    loader = load_int8 if quantized else model_type.load
    model = loader(path / "model.safetensors")
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    if (
        (not quantized and (meta["version"] != 1 or meta["dtype"] != "F32"))
        or meta["architecture"] not in ("orvaxis-gpt-v1", "orvaxis-llama-v1")
        or not isinstance(model, model_type)
        or meta["parameters"] != sum(p.numel() for p in model.parameters())
        or asdict(model.cfg) != json.loads((path / "config.json").read_text())
        or meta["tokenizer"]["sha256"] != hashes["tokenizer.json"]
        or tokenizer.get_vocab_size() != model.cfg.vocab_size
        or tokenizer.token_to_id("<eos>") != meta["probe_id"]
    ):
        raise ValueError("incompatible inference bundle")
    logits = model(torch.tensor([[meta["probe_id"]]])).flatten()
    torch.testing.assert_close(
        logits, torch.tensor(meta["logits"]), atol=2e-5, rtol=1e-5
    )
    return model, tokenizer
