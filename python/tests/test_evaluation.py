"""Phase 12 independent Python verification for held-out evaluation metrics."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from python.reference.bundle import load_bundle
from python.reference.evaluation import (
    EvaluationError,
    compute_metrics,
    evaluate_heldout,
    token_byte_len,
)
from python.reference.shards import ShardDataset
from python.reference.tokenizer import TokenizerArtifact

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "tests/fixtures/generation_mini"
SHARDS = ROOT / "tests/fixtures/shards_mini"
TOKENIZER_FIXTURE = ROOT / "tests/fixtures/tokenizer_mini"
EXPECTED = ROOT / "tests/fixtures/evaluation_mini/expected.json"


def load_fixture_reference():
    model, raw_tokenizer = load_bundle(BUNDLE)
    tokenizer = TokenizerArtifact(raw_tokenizer, BUNDLE / "tokenizer.json")
    return model, tokenizer


def test_token_byte_lengths_match_utf8_encoding_and_specials() -> None:
    tokenizer = TokenizerArtifact.from_file(TOKENIZER_FIXTURE / "tokenizer.json")
    for name, token_id in tokenizer.special_tokens.items():
        assert token_byte_len(tokenizer, token_id) == 0, name
    with pytest.raises(EvaluationError, match="invalid token id"):
        token_byte_len(tokenizer, tokenizer.vocab_size)
    with pytest.raises(EvaluationError, match="integer"):
        token_byte_len(tokenizer, True)

    total_tokens = 0
    total_bytes = 0
    for name in ("train.jsonl", "validation.jsonl"):
        for line in (TOKENIZER_FIXTURE / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            story = json.loads(line)["story"]
            ids = tokenizer.encode(story)
            byte_count = sum(token_byte_len(tokenizer, token_id) for token_id in ids)
            assert byte_count == len(story.encode("utf-8"))
            assert tokenizer.decode(ids) == story
            total_tokens += len(ids)
            total_bytes += byte_count
    assert total_bytes == 1120 + 246
    assert total_tokens < total_bytes
    unicode_text = "Zoë smiled at a 🐢.\n\tSecond line!"
    ids = tokenizer.encode(unicode_text)
    assert sum(token_byte_len(tokenizer, token_id) for token_id in ids) == len(
        unicode_text.encode("utf-8")
    )
    for token_id in range(tokenizer.vocab_size):
        length = token_byte_len(tokenizer, token_id)
        if token_id in tokenizer.special_tokens.values():
            assert length == 0
        else:
            assert length >= 1


def test_fixture_evaluation_matches_shared_expectations_and_repeats() -> None:
    torch.set_num_threads(1)
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    model, tokenizer = load_fixture_reference()
    with ShardDataset.open(SHARDS) as dataset:
        result = evaluate_heldout(
            model,
            tokenizer,
            dataset,
            context_length=8,
            windows=6,
            batch_size=2,
        )
        repeated = evaluate_heldout(
            model,
            tokenizer,
            dataset,
            context_length=8,
            windows=6,
            batch_size=2,
        )
        assert result == repeated
        assert [
            {"shard": shard, "start": start} for shard, start in result.windows
        ] == expected["windows"]
        assert result.batches == 3
        assert result.metrics.windows == expected["metrics"]["windows"]
        assert result.metrics.valid_tokens == expected["metrics"]["valid_tokens"]
        assert result.metrics.text_bytes == expected["metrics"]["text_bytes"]
        for key in ("nll_nats", "nll_bits", "loss", "perplexity", "bits_per_byte"):
            actual = getattr(result.metrics, key)
            wanted = expected["metrics"][key]
            assert abs(actual - wanted) <= 1e-5, (key, actual, wanted)

        single = evaluate_heldout(
            model,
            tokenizer,
            dataset,
            context_length=8,
            windows=6,
            batch_size=1,
        )
        assert single.windows == result.windows
        assert single.metrics.valid_tokens == result.metrics.valid_tokens
        assert single.metrics.text_bytes == result.metrics.text_bytes
        assert abs(single.metrics.loss - result.metrics.loss) <= 1e-5
        assert abs(single.metrics.bits_per_byte - result.metrics.bits_per_byte) <= 1e-5

        for kwargs in (
            {"context_length": 0, "windows": 1, "batch_size": 1},
            {"context_length": 17, "windows": 1, "batch_size": 1},
            {"context_length": 8, "windows": 0, "batch_size": 1},
            {"context_length": 8, "windows": 1, "batch_size": 0},
            {"context_length": 8, "windows": 1000, "batch_size": 1},
        ):
            with pytest.raises(EvaluationError):
                evaluate_heldout(model, tokenizer, dataset, **kwargs)


def test_metrics_reject_nonfinite_and_out_of_range_inputs() -> None:
    byte_lengths = [0, 1, 2]
    logits = torch.tensor([[[0.0, 0.0, -10.0]]])
    targets = torch.tensor([[0]])
    nll, text_bytes = compute_metrics(logits, targets, byte_lengths=byte_lengths)
    assert abs(nll - math.log(2.0 + math.exp(-10.0))) < 1e-12
    assert text_bytes == 0

    with pytest.raises(EvaluationError, match="nonfinite"):
        compute_metrics(
            torch.tensor([[[float("nan"), 0.0, 0.0]]]),
            targets,
            byte_lengths=byte_lengths,
        )
    with pytest.raises(EvaluationError, match="outside vocabulary"):
        compute_metrics(logits, torch.tensor([[3]]), byte_lengths=byte_lengths)
    with pytest.raises(EvaluationError, match="does not match"):
        compute_metrics(logits, torch.tensor([[0, 1]]), byte_lengths=byte_lengths)
    with pytest.raises(EvaluationError, match="no valid target"):
        compute_metrics(logits[:0], targets[:0], byte_lengths=byte_lengths)


def test_python_evaluation_cli_report_is_independent_and_reproducible() -> None:
    torch.set_num_threads(1)
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    command = [
        sys.executable,
        "-m",
        "python.reference.evaluation",
        "--bundle",
        str(BUNDLE),
        "--shards",
        str(SHARDS),
        "--context-length",
        "8",
        "--windows",
        "6",
        "--batch-size",
        "2",
    ]
    first = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True
    )
    second = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True
    )
    report = json.loads(first.stdout)
    repeat = json.loads(second.stdout)
    assert report["format_version"] == 1
    assert report["tool"] == "orvaxis-python-evaluation-reference"
    assert report["operation"] == "heldout_evaluation"
    assert report["bundle"]["parameters"] == 7_632
    assert report["identity_checks"] == {
        "tokenizer_sha256_matches_dataset": True,
        "tokenizer_contract_matches_dataset": True,
        "bundle_dataset_manifest_matches": False,
    }
    assert report["metrics"] == repeat["metrics"]
    assert report["settings"] == repeat["settings"]
    assert report["settings"]["window_specs"] == expected["windows"]
    for key in ("nll_nats", "nll_bits", "loss", "perplexity", "bits_per_byte"):
        assert abs(report["metrics"][key] - expected["metrics"][key]) <= 1e-5

    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "python.reference.evaluation",
            "--bundle",
            str(BUNDLE),
            "--shards",
            str(SHARDS),
            "--context-length",
            "17",
            "--windows",
            "1",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 1
    assert "context_length" in bad.stderr
