"""INT8 reference boundary and CPU reload coverage."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from python.reference.gpt import GPT, Config
from python.reference.quant import SCHEME, expand, load_int8, quantize


def test_rows() -> None:
    x = torch.tensor([[0.0, 0.0], [-127.0, 127.0], [1e-20, -1e-20]])
    q, s = quantize(x)
    assert q.tolist() == [[0, 0], [-127, 127], [127, -127]]
    torch.testing.assert_close(expand(q, s), x)
    for bad in [0.0, -1.0, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            expand(q, s.fill_(bad))


def test_cpu_reload(tmp_path: Path) -> None:
    cfg = Config(vocab_size=31, width=16, context=8, heads=2, layers=1, ffn=32)
    model = GPT(cfg)
    state = model.state_dict()
    encoded = {}
    for name, x in state.items():
        if x.ndim == 2:
            q, s = quantize(x)
            encoded[name] = q
            encoded[name + ".scale"] = s
            state[name] = expand(q, s)
        else:
            encoded[name] = x
    model.load_state_dict(state)
    path = tmp_path / "weights"
    save_file(encoded, path, metadata={SCHEME: json.dumps(asdict(cfg))})
    ids = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(load_int8(path)(ids), model(ids), rtol=0, atol=0)
