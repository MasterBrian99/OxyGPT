"""Independent FP32 bigram trajectory. Run as a script to regenerate."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "crates/tensor/tests/torch-v1.json"


def reference() -> list[dict]:
    case = json.loads(
        (ROOT / "tests/fixtures/bigram_mini/parity_cases.json").read_text()
    )
    w = torch.tensor(case["weights"], dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, len(w), requires_grad=True)
    x = F.one_hot(torch.tensor(case["inputs"]), len(w)).float()
    y = torch.tensor(case["targets"])
    samples = []
    for step in range(41):
        z = x @ w + b
        loss = F.cross_entropy(z, y)
        dw, db = torch.autograd.grad(loss, (w, b))
        if step in (0, 1, 40):
            samples.append(
                {
                    k: v.detach().flatten().tolist()
                    for k, v in {
                        "loss": loss,
                        "logits": z,
                        "dw": dw,
                        "db": db,
                        "w": w,
                        "b": b,
                    }.items()
                }
            )
        with torch.no_grad():
            w -= case["learning_rate"] * dw
            b -= case["learning_rate"] * db
    return samples


def test_tensor_reference() -> None:
    for actual, expected in zip(
        reference(), json.loads(OUTPUT.read_text()), strict=True
    ):
        for key in actual:
            torch.testing.assert_close(
                torch.tensor(actual[key]),
                torch.tensor(expected[key]),
                atol=2e-6,
                rtol=1e-5,
            )


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(reference(), indent=2) + "\n")
