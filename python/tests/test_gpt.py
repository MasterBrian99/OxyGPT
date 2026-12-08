import json
from pathlib import Path

import pytest
import torch

from python.reference.gpt import GPT, Config, loss


@pytest.fixture
def model() -> GPT:
    path = Path(__file__).resolve().parents[2] / "tests/fixtures/gpt_mini/config.json"
    torch.manual_seed(17)
    return GPT(Config(**json.loads(path.read_text())))


def test_shapes_count_causality(model):
    ids = torch.tensor([[0, 1, 2, 3, 4, 5]])
    logits = model(ids)
    assert logits.shape == (1, 6, 11)
    assert logits.isfinite().all()
    ids[0, 3:] = 8
    torch.testing.assert_close(model(ids)[:, :3], logits[:, :3], atol=0, rtol=0)
    assert sum(p.numel() for p in model.parameters()) == 752
    assert sum(p.numel() for p in GPT(Config(4096)).parameters()) == 1350400
    with pytest.raises(ValueError):
        model(torch.zeros((1, 7), dtype=torch.long))
    with pytest.raises(ValueError):
        Config(11, width=7, heads=2)


def test_loss_gradient_and_overfit(model):
    ids = torch.tensor([[0, 1, 2, 3]])
    targets = ids + 1
    objective = loss(model, ids, targets)
    logits = model(ids)
    expected = (
        logits.logsumexp(-1) - logits.gather(-1, targets[..., None]).squeeze(-1)
    ).mean()
    torch.testing.assert_close(objective, expected)
    objective.backward()
    assert all(
        p.grad.isfinite().all() and p.grad.abs().max() > 0 for p in model.parameters()
    )
    # Central difference includes both uses of the shared embedding parameter.
    p = model.token.weight
    with torch.no_grad():
        value = p[1, 0].item()
        p[1, 0] = value + 0.001
        plus = loss(model, ids, targets)
        p[1, 0] = value - 0.001
        minus = loss(model, ids, targets)
        p[1, 0] = value
        torch.testing.assert_close(
            (plus - minus) / 0.002, p.grad[1, 0], atol=0.0003, rtol=0
        )
    opt = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=0)
    for _ in range(80):
        opt.zero_grad()
        loss(model, ids, targets).backward()
        opt.step()
    final = loss(model, ids, targets).item()
    print(f"single batch loss {objective.item():.6f} -> {final:.6f}")
    assert final < 0.01
    assert model.generate(ids[:, :1], 4).tolist() == [[0, 1, 2, 3, 4]]


def test_export(model, tmp_path):
    ids = torch.tensor([[1, 2], [3, 4]])
    path = tmp_path / "model.safetensors"
    model.export(path)
    loaded = GPT.load(path)
    torch.testing.assert_close(loaded(ids), model(ids), rtol=0, atol=0)
    torch.manual_seed(17)
    torch.testing.assert_close(GPT(model.cfg)(ids), loaded(ids), rtol=0, atol=0)
