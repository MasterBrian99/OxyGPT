"""Phase 4 bigram loss, update, generation, checkpoint, and fixture tests."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from python.reference.bigram import (
    BigramError,
    BigramModel,
    GenerateOptions,
    SplitMix64,
    generate,
    inspect_checkpoint,
    load_checkpoint,
    load_checkpoint_with_info,
    save_checkpoint,
)
from python.reference.shards import ShardDataset, TrainingSampler

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
PARITY_FIXTURE = FIXTURE_DIR / "bigram_mini" / "parity_cases.json"
SHARDS_FIXTURE = FIXTURE_DIR / "shards_mini"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_checkpoint(header: dict[str, Any], weights: list[float]) -> bytes:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = b"ORVXBG01" + struct.pack("<I", len(header_bytes)) + header_bytes
    payload += struct.pack(f"<{len(weights)}f", *weights)
    return payload + hashlib.sha256(payload).digest()


def valid_header() -> dict[str, Any]:
    return {
        "format_version": 1,
        "architecture": "bigram",
        "vocab_size": 2,
        "dtype": "float32",
        "byte_order": "little",
        "shape": [2, 2],
    }


def test_parity_fixture_matches_loss_update_generation_and_checkpoint(
    tmp_path: Path,
) -> None:
    fixture = load_json(PARITY_FIXTURE)
    assert fixture["format_version"] == 1
    model = BigramModel(fixture["vocab_size"], fixture["weights"])
    assert model.parameter_count == fixture["vocab_size"] ** 2

    nll, count = model.nll_sum(fixture["inputs"], fixture["targets"])
    assert count == fixture["expected_pair_count"]
    assert nll == pytest.approx(fixture["expected_nll_sum"], abs=1e-10)
    loss = model.cross_entropy_loss(fixture["inputs"], fixture["targets"])
    assert loss == pytest.approx(fixture["expected_loss"], abs=1e-10)

    updated = BigramModel(fixture["vocab_size"], fixture["weights"])
    step_loss = updated.train_step(
        fixture["inputs"], fixture["targets"], fixture["learning_rate"]
    )
    assert step_loss == pytest.approx(fixture["expected_step_loss"], abs=1e-10)
    expected_weights = np.asarray(fixture["expected_updated_weights"], dtype=np.float32)
    assert np.max(np.abs(updated.weights - expected_weights)) <= 1e-6

    generation = fixture["generation"]
    greedy = generation["greedy"]
    assert (
        generate(
            model,
            generation["start_token"],
            GenerateOptions(
                max_new_tokens=greedy["max_new_tokens"],
                seed=None,
                temperature=greedy["temperature"],
            ),
        )
        == greedy["tokens"]
    )
    for case_name in ("sampled", "sampled_eos", "sampled_temperature"):
        case = generation[case_name]
        start = case.get("start_token", generation["start_token"])
        tokens = generate(
            model,
            start,
            GenerateOptions(
                max_new_tokens=case["max_new_tokens"],
                seed=case["seed"],
                temperature=case["temperature"],
                eos_token=case.get("eos_token"),
            ),
        )
        assert tokens == case["tokens"]

    path = tmp_path / "fixture.bigram"
    info = save_checkpoint(model, path)
    expected = fixture["checkpoint"]
    assert info.bytes == expected["bytes"]
    assert info.sha256 == expected["sha256"]
    assert info.payload_sha256 == expected["payload_sha256"]
    assert info.header_bytes == expected["header_bytes"]
    assert info.weights_sha256 == expected["weights_sha256"]
    assert info.format_version == expected["format_version"]
    assert info.architecture == expected["architecture"]
    assert info.vocab_size == expected["vocab_size"]
    assert info.dtype == expected["dtype"]
    assert info.byte_order == expected["byte_order"]
    assert list(info.shape) == expected["shape"]
    assert info.parameter_count == expected["parameter_count"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]
    loaded, loaded_info = load_checkpoint_with_info(path)
    assert np.array_equal(loaded.weights, model.weights)
    assert loaded_info.sha256 == expected["sha256"]
    assert inspect_checkpoint(path) == loaded_info


def test_zero_initialized_loss_and_single_pair_update() -> None:
    model = BigramModel(4)
    assert model.cross_entropy_loss([0, 1, 2], [1, 2, 3]) == pytest.approx(
        math.log(4), abs=1e-12
    )
    model = BigramModel(2)
    loss = model.train_step([0], [1], 1.0)
    assert loss == pytest.approx(math.log(2), abs=1e-12)
    assert model.weights.tolist() == [[-0.5, 0.5], [0.0, 0.0]]
    assert model.logits(0).tolist() == [-0.5, 0.5]


def test_controlled_loss_decreases_and_tiny_cycle_corpus_overfits() -> None:
    inputs = [index % 4 for index in range(200)]
    targets = [(token + 1) % 4 for token in inputs]
    model = BigramModel(4)
    initial = model.cross_entropy_loss(inputs, targets)
    losses = []
    for _ in range(700):
        losses.append(model.train_step(inputs, targets, 0.5))
    final_loss = model.cross_entropy_loss(inputs, targets)
    assert final_loss < initial
    assert final_loss < 0.01
    assert all(
        later <= earlier + 1e-12 for earlier, later in itertools.pairwise(losses)
    )
    generated = generate(model, 0, GenerateOptions(max_new_tokens=8))
    assert generated == [1, 2, 3, 0, 1, 2, 3, 0]


def test_invalid_tokens_arguments_and_configs_are_rejected() -> None:
    with pytest.raises(BigramError):
        BigramModel(0)
    with pytest.raises(BigramError):
        BigramModel(65_537)
    with pytest.raises(BigramError):
        BigramModel(2, [[0.0, 1.0]])
    with pytest.raises(BigramError):
        BigramModel(2, [[0.0, float("nan")], [0.0, 0.0]])
    model = BigramModel(4)
    for inputs, targets in (([], []), ([0], [0, 1]), ([4], [0]), ([0], [4])):
        with pytest.raises(BigramError):
            model.nll_sum(inputs, targets)
    with pytest.raises(BigramError):
        model.logits(4)
    with pytest.raises(BigramError):
        model.train_step([0], [1], 0.0)
    with pytest.raises(BigramError):
        model.train_step([0], [1], float("nan"))
    with pytest.raises(BigramError):
        generate(model, 0, GenerateOptions(max_new_tokens=0))
    with pytest.raises(BigramError):
        generate(model, 0, GenerateOptions(max_new_tokens=1, seed=0, temperature=0.0))
    with pytest.raises(BigramError):
        generate(model, 4, GenerateOptions(max_new_tokens=1))
    with pytest.raises(BigramError):
        generate(model, 0, GenerateOptions(max_new_tokens=1, eos_token=4))


def test_splitmix64_matches_reference_sequence() -> None:
    rng = SplitMix64(42)
    values = [rng.next_u64() for _ in range(4)]
    assert values == [
        13679457532755275413,
        2949826092126892291,
        5139283748462763858,
        6349198060258255764,
    ]


def test_checkpoints_round_trip_and_reject_corruption(tmp_path: Path) -> None:
    path = tmp_path / "model.bigram"
    model = BigramModel(2)
    model.train_step([0, 1], [1, 0], 0.5)
    info = save_checkpoint(model, path)
    assert info.bytes == path.stat().st_size
    loaded = load_checkpoint(path)
    assert np.array_equal(loaded.weights, model.weights)
    with pytest.raises(BigramError):
        save_checkpoint(model, path)
    overwritten = save_checkpoint(model, path, force=True)
    assert overwritten.sha256 == info.sha256
    assert [entry.name for entry in tmp_path.iterdir()] == ["model.bigram"]

    original = path.read_bytes()
    corrupt = tmp_path / "corrupt.bigram"
    bad_checksum = bytearray(original)
    bad_checksum[-1] ^= 0x01
    corrupt.write_bytes(bytes(bad_checksum))
    with pytest.raises(BigramError, match="checksum mismatch"):
        load_checkpoint(corrupt)
    corrupt.write_bytes(original[:-1])
    with pytest.raises(BigramError):
        load_checkpoint(corrupt)
    corrupt.write_bytes(original + b"\x00")
    with pytest.raises(BigramError):
        load_checkpoint(corrupt)
    bad_magic = bytearray(original)
    bad_magic[0] = ord("X")
    corrupt.write_bytes(bytes(bad_magic))
    with pytest.raises(BigramError):
        load_checkpoint(corrupt)

    header = valid_header()
    header["format_version"] = 2
    corrupt.write_bytes(build_checkpoint(header, [0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(BigramError):
        load_checkpoint(corrupt)

    cases = []
    for key, value in (
        ("architecture", "transformer"),
        ("vocab_size", 3),
        ("dtype", "float64"),
        ("byte_order", "big"),
        ("shape", [2, 3]),
        ("extra", True),
    ):
        header = valid_header()
        header[key] = value
        cases.append(header)
    header = valid_header()
    del header["dtype"]
    cases.append(header)
    for index, bad_header in enumerate(cases):
        case_path = tmp_path / f"case-{index}.bigram"
        case_path.write_bytes(build_checkpoint(bad_header, [0.0, 0.0, 0.0, 0.0]))
        with pytest.raises(BigramError):
            load_checkpoint(case_path)

    corrupt.write_bytes(build_checkpoint(valid_header(), [0.0, float("nan"), 0.0, 0.0]))
    with pytest.raises(BigramError):
        load_checkpoint(corrupt)


def test_fixture_shards_training_uses_shifted_targets_and_reloads(
    tmp_path: Path,
) -> None:
    with ShardDataset.open(SHARDS_FIXTURE) as dataset:
        vocab_size = dataset.manifest.tokenizer.vocab_size
        assert vocab_size == 320
        inputs, targets = dataset.window("train", 0, 0, 8)
        assert np.array_equal(inputs[1:], targets[:-1])

        model = BigramModel(vocab_size)
        sampler = TrainingSampler(dataset, "train", 8, 42)
        initial = 0.0
        for step in range(40):
            batch_inputs, batch_targets = sampler.next_batch(4)
            loss = model.train_step(
                batch_inputs.reshape(-1), batch_targets.reshape(-1), 0.5
            )
            if step == 0:
                initial = loss
        assert initial == pytest.approx(math.log(vocab_size), abs=1e-10)
        final = model.cross_entropy_loss(
            dataset.window("train", 0, 0, 8)[0],
            dataset.window("train", 0, 0, 8)[1],
        )
        assert final < initial

        path = tmp_path / "fixture.bigram"
        info = save_checkpoint(model, path)
        loaded = load_checkpoint(path)
        assert np.array_equal(loaded.weights, model.weights)
        assert inspect_checkpoint(path).sha256 == info.sha256
        window_inputs, window_targets = dataset.window("train", 0, 0, 8)
        assert loaded.cross_entropy_loss(window_inputs, window_targets) == (
            model.cross_entropy_loss(window_inputs, window_targets)
        )
        greedy = GenerateOptions(max_new_tokens=8)
        assert generate(loaded, 0, greedy) == generate(model, 0, greedy)
