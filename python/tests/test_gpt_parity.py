"""Keep the committed Rust expectations synchronized with the Python reference."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from tests.fixtures.gpt_mini.export_parity import export


def test_reference_reproduces_fixture(tmp_path: Path) -> None:
    fixture = Path(__file__).resolve().parents[2] / "tests/fixtures/gpt_mini"
    threads = torch.get_num_threads()
    try:
        export(fixture, tmp_path)
    finally:
        torch.set_num_threads(threads)
    assert json.loads((fixture / "parity.json").read_text()) == json.loads(
        (tmp_path / "parity.json").read_text()
    )
    saved = load_file(fixture / "parity.safetensors")
    actual = load_file(tmp_path / "parity.safetensors")
    assert actual.keys() == saved.keys()
    for key in saved:
        torch.testing.assert_close(actual[key], saved[key], atol=1e-5, rtol=1e-4)
