"""Regenerate the shared CPU fixture with python -m python.tests.test_llama."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from python.reference.llama import Llama, LlamaConfig

ROOT = Path(__file__).resolve().parents[2] / "tests/fixtures"
FIXTURE = ROOT / "llama_mini"
CFG = LlamaConfig(
    vocab_size=11, context=6, width=16, layers=1, heads=4, ffn=24, kv_heads=2
)


def parity(model: Llama) -> dict[str, torch.Tensor]:
    rows = torch.tensor(json.loads((ROOT / "gpt_mini/parity.json").read_text())["rows"])
    trace = {}
    logits = model(rows[:, :-1], trace)
    loss = F.cross_entropy(logits.transpose(1, 2), rows[:, 1:])
    result = {"logits": logits.detach(), "loss": loss.detach().reshape(1)}
    result.update({key: value.detach().contiguous() for key, value in trace.items()})
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, eps=1e-8, weight_decay=0
    )
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None
        result["grad." + name] = param.grad
    optimizer.step()
    for name, param in model.named_parameters():
        result["updated." + name] = param.detach()
    return result


def test_reference_fixture() -> None:
    model = Llama.load(FIXTURE / "reference.safetensors")
    assert model.cfg == CFG
    torch.testing.assert_close(
        parity(model), load_file(FIXTURE / "parity.safetensors"), atol=1e-6, rtol=1e-5
    )


@pytest.mark.parametrize("kv", [1, 2, 4])
def test_causality_and_reload(tmp_path: Path, kv: int) -> None:
    cfg = LlamaConfig(**{**vars(CFG), "kv_heads": kv})
    model = Llama(cfg)
    assert sum(p.numel() for p in model.parameters()) == 16 * (
        11 + 3 + 32 + 8 * kv + 72
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    logits = model(ids)
    assert logits.shape == (1, 4, 11) and logits.isfinite().all()
    torch.testing.assert_close(
        logits[:, :2], model(torch.tensor([[1, 2, 0, 0]]))[:, :2]
    )
    path = tmp_path / "model.safetensors"
    model.export(path)
    torch.testing.assert_close(Llama.load(path)(ids), logits)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 7, dtype=torch.long))
    with pytest.raises(ValueError):
        LlamaConfig(**{**vars(cfg), "kv_heads": 3})


if __name__ == "__main__":
    torch.manual_seed(13)
    torch.set_num_threads(1)
    FIXTURE.mkdir(exist_ok=True)
    reference = Llama(CFG)
    reference.export(FIXTURE / "reference.safetensors")
    save_file(parity(reference), FIXTURE / "parity.safetensors")
