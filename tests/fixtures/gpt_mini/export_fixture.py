"""Run from the repository root with uv run -m tests.fixtures.gpt_mini.export_fixture."""

import json
from pathlib import Path

import torch

from python.reference.gpt import GPT, Config

root = Path(__file__).resolve().parent
torch.manual_seed(17)
model = GPT(Config(**json.loads((root / "config.json").read_text()))).eval()
ids = [[0, 1, 2, 3, 4, 5], [10, 9, 8, 7, 6, 5]]
with torch.no_grad():
    logits = model(torch.tensor(ids))
model.export(root / "reference.safetensors")
(root / "forward.json").write_text(
    json.dumps({"ids": ids, "logits": logits.tolist()}, indent=2) + "\n"
)
