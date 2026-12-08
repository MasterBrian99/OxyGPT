"""Generate Phase 7 expectations from the fixed Phase 6 export."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from python.reference.gpt import GPT, loss


def export(root: Path, output: Path) -> None:
    torch.set_num_threads(1)
    model = GPT.load(root / "reference.safetensors")
    rows = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [10, 9, 8, 7, 6, 5, 4]])
    ids, targets = rows[:, :-1], rows[:, 1:]
    expected = {}

    def capture(name):
        def hook(_module, _args, output):
            expected[name] = output.detach().clone()

        return hook

    block = model.blocks[0]
    hooks = [
        module.register_forward_hook(capture(name))
        for name, module in {
            "token": model.token,
            "position": model.position,
            "norm1": block.norm1,
            "packed": block.qkv,
            "attention": block.proj,
            "norm2": block.norm2,
            "ffn": block.down,
            "block": block,
            "final_norm": model.norm,
            "logits": model,
        }.items()
    ]
    objective = loss(model, ids, targets)
    for hook in hooks:
        hook.remove()
    qkv = expected.pop("packed").reshape(2, 6, 3, 2, 4).permute(2, 0, 3, 1, 4)
    for name, tensor in zip(("q", "k", "v"), qkv, strict=True):
        expected[name] = tensor
    expected["loss"] = objective.detach().reshape(1)
    expected["position"] = expected["position"].unsqueeze(0)
    prompts = [[6], [10, 9, 8, 7]]
    cases = {
        "rows": rows.tolist(),
        "generation": [
            {"prompt": p, "sequence": model.generate(torch.tensor([p]), 8)[0].tolist()}
            for p in prompts
        ],
    }
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, eps=1e-8, weight_decay=0
    )
    objective.backward()
    for name, param in model.named_parameters():
        expected["grad." + name] = param.grad.detach().clone()
    optimizer.step()
    for name, param in model.named_parameters():
        expected["updated." + name] = param.detach()
    save_file(
        {k: v.contiguous() for k, v in expected.items()}, output / "parity.safetensors"
    )
    (output / "parity.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    fixture = Path(__file__).resolve().parent
    export(fixture, fixture)
