"""Independent CPU check of one FP32 gradient descent step."""

import tomllib
from pathlib import Path

import torch


def test_cpu_step() -> None:
    source = Path(__file__).resolve().parents[2] / "configs" / "smoke.toml"
    with source.open("rb") as file:
        config = tomllib.load(file)
    assert config == {"version": 1, "learning_rate": 0.25}
    x = torch.tensor([1.0, -2.0], dtype=torch.float32, device="cpu", requires_grad=True)
    loss = x.square().sum()
    assert loss.item() == 5.0
    loss.backward()
    assert x.grad is not None
    assert x.grad.tolist() == [2.0, -4.0]
    with torch.no_grad():
        x -= config["learning_rate"] * x.grad
        assert x.tolist() == [0.5, -1.0]
        assert x.square().sum().item() == 1.25
