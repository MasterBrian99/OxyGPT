"""Regenerate the committed Phase 12 evaluation parity expectations.

Run from the repository root with:
uv run --locked -m tests.fixtures.evaluation_mini.generate_expected
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from python.reference.bundle import load_bundle
from python.reference.evaluation import evaluate_heldout
from python.reference.shards import ShardDataset
from python.reference.tokenizer import TokenizerArtifact

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def main() -> None:
    torch.set_num_threads(1)
    bundle = REPO / "tests/fixtures/generation_mini"
    shards = REPO / "tests/fixtures/shards_mini"
    model, raw_tokenizer = load_bundle(bundle)
    tokenizer = TokenizerArtifact(raw_tokenizer, bundle / "tokenizer.json")
    with ShardDataset.open(shards) as dataset:
        result = evaluate_heldout(
            model,
            tokenizer,
            dataset,
            context_length=8,
            windows=6,
            batch_size=2,
        )
    expected = {
        "format_version": 1,
        "fixture": "evaluation_mini",
        "description": (
            "Shared Rust/Python held-out evaluation parity case on the synthetic "
            "generation bundle and shards fixture."
        ),
        "bundle": "tests/fixtures/generation_mini",
        "shards": "tests/fixtures/shards_mini",
        "settings": {
            "context_length": result.context_length,
            "windows": len(result.windows),
            "batch_size": result.batch_size,
        },
        "windows": [
            {"shard": shard, "start": start} for shard, start in result.windows
        ],
        "metrics": asdict(result.metrics),
    }
    (ROOT / "expected.json").write_text(
        json.dumps(expected, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {ROOT / 'expected.json'}: loss={result.metrics.loss:.9f}")


if __name__ == "__main__":
    main()
