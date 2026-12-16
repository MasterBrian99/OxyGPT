"""Cross-process Rust training and independent PyTorch export checks."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from python.reference.bundle import load_bundle


@pytest.mark.parametrize("llama", [False, True], ids=["gpt", "llama"])
def test_restart_and_export(tmp_path: Path, llama: bool) -> None:
    root = Path(__file__).resolve().parents[2]
    shards = tmp_path / "shards"
    shutil.copytree(root / "tests/fixtures/shards_mini", shards)
    config = tmp_path / "run.toml"
    fixture = (root / "configs/train-fixture.toml").read_text()
    if llama:
        fixture = fixture.replace("[model]", "[model]\nkv_heads = 2")
    # Interrupt inside cosine decay, with two updates still to go.
    config.write_text(fixture.replace("steps = 3", "steps = 6"))
    tokenizer = tmp_path / "tokenizer.json"
    shutil.copy(root / "tests/fixtures/tokenizer_mini/tokenizer.json", tokenizer)

    def train(*args: str | Path, error: str = "") -> None:
        result = subprocess.run(
            [
                "cargo",
                "run",
                "--locked",
                "-q",
                "-p",
                "tiny-train",
                "--",
                "--config",
                config,
                "--shards",
                shards,
                "--tokenizer",
                tokenizer,
                *args,
            ],
            check=False,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if error:
            assert result.returncode and error in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr

    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train("--export", full)
    train("--checkpoints", tmp_path / "run", "--stop-after", "4")
    checkpoint = tmp_path / "run/step-4"
    assert json.loads((checkpoint / "state.json").read_text())["tokens"] == 256
    train("--resume", checkpoint, "--export", resumed)
    model, _ = load_bundle(resumed)
    reference, _ = load_bundle(full)
    torch.testing.assert_close(
        model.state_dict(), reference.state_dict(), atol=0, rtol=0
    )
    metadata = json.loads((resumed / "metadata.json").read_text())
    assert metadata["architecture"] == (
        "orvaxis-llama-v1" if llama else "orvaxis-gpt-v1"
    )
    assert metadata["version"] == 1 and metadata["step"] == 6
    assert metadata["training_tokens"] == 384
    bundled = resumed / "tokenizer.json"
    assert (
        hashlib.sha256(bundled.read_bytes()).hexdigest()
        == metadata["tokenizer"]["sha256"]
    )
    eos = Tokenizer.from_file(str(bundled)).token_to_id("<eos>")
    assert eos == metadata["probe_id"]
    logits = model(torch.tensor([[eos]])).flatten().detach()
    expected = torch.tensor(metadata["logits"])
    print("max absolute logit error", (expected - logits).abs().max().item())
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=0)

    (full / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksums"):
        load_bundle(full)

    original = config.read_text()
    config.write_text(original.replace("heads = 4", "heads = 2"))
    train("--resume", checkpoint, error="incompatible configuration")
    config.write_text(original)
    manifest = shards / "manifest.json"
    manifest.write_text(manifest.read_text().replace("train.jsonl", "other.jsonl"))
    train("--resume", checkpoint, error="incompatible configuration")
    tokenizer.write_text("{}")
    train("--resume", checkpoint, error="tokenizer checksum mismatch")
