"""Phase 3 token-shard validation, parity, boundary, and sampling tests."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from python.reference.shards import (
    ShardDataset,
    ShardError,
    ShardManifest,
    TrainingSampler,
)

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "shards_mini"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def as_list(values: np.ndarray) -> list[int]:
    return [int(value) for value in values.tolist()]


def copy_fixture(tmp_path: Path) -> Path:
    destination = tmp_path / "shards"
    shutil.copytree(FIXTURE_DIR, destination)
    return destination


def read_without_verification(directory: Path) -> ShardDataset:
    return ShardDataset.open(directory, verify_integrity=False)


def test_fixture_manifest_and_raw_little_endian_layout() -> None:
    manifest = ShardManifest.from_file(FIXTURE_DIR / "manifest.json")
    assert manifest.format_version == 1
    assert manifest.tool == "orvaxis-tiny-data"
    assert manifest.operation == "shard"
    assert manifest.tokenizer.bytes == 9288
    assert manifest.tokenizer.sha256 == (
        "09823510c55f1f9740d9ff5683a7ce07d56eec771a966e2b1e99c6cea9c46fc3"
    )
    assert manifest.tokenizer.vocab_size == 320
    assert manifest.tokenizer.special_tokens == {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<eos>": 3,
    }
    assert manifest.tokenizer.eos_token_id == 3
    assert manifest.encoding.dtype == "uint16"
    assert manifest.encoding.byte_order == "little"
    assert manifest.encoding.bytes_per_token == 2
    assert manifest.encoding.story_separator_id == 3
    assert manifest.encoding.bos_inserted is False
    assert manifest.encoding.cross_story_attention is True
    assert manifest.encoding.shard_boundary == "story"
    assert manifest.encoding.windows_within_shard is True
    train = manifest.splits["train"]
    validation = manifest.splits["validation"]
    assert train.token_count == 612
    assert train.unknown_token_count == 0
    assert train.shard_count == 15
    assert train.source.records == 16
    assert validation.token_count == 184
    assert validation.unknown_token_count == 0
    assert validation.shard_count == 4
    assert validation.source.records == 4
    tokenizer_path = FIXTURE_DIR.parent / "tokenizer_mini" / "tokenizer.json"
    assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == (
        "09823510c55f1f9740d9ff5683a7ce07d56eec771a966e2b1e99c6cea9c46fc3"
    )

    with ShardDataset.open(FIXTURE_DIR) as dataset:
        assert dataset.directory == FIXTURE_DIR
        for split_name in ("train", "validation"):
            split = dataset.split_manifest(split_name)
            assert dataset.shard_count(split_name) == split.shard_count
            assert dataset.token_count(split_name) == split.token_count
            for index, entry in enumerate(split.shards):
                raw = (FIXTURE_DIR / entry.file).read_bytes()
                assert len(raw) == entry.bytes == entry.tokens * 2
                assert hashlib.sha256(raw).hexdigest() == entry.sha256
                assert dataset.shard_tokens(split_name, index) == entry.tokens
                tokens = dataset.read_tokens(split_name, index, 0, entry.tokens)
                assert as_list(tokens) == [
                    int.from_bytes(raw[i : i + 2], "little")
                    for i in range(0, len(raw), 2)
                ]
                assert raw[:2] == int(tokens[0]).to_bytes(2, "little")
        assert as_list(dataset.read_tokens("train", 0, 0, 5)) == [304, 307, 224, 88, 83]
        assert (FIXTURE_DIR / "train-0000.bin").read_bytes()[:2] == b"\x30\x01"


def test_parity_cases_match_python_reader_and_sampler() -> None:
    cases = load_json(FIXTURE_DIR / "parity_cases.json")
    assert cases["format_version"] == 1
    with ShardDataset.open(FIXTURE_DIR) as dataset:
        manifest = dataset.manifest
        assert manifest.tokenizer.path == cases["tokenizer"]["path"]
        assert manifest.tokenizer.bytes == cases["tokenizer"]["bytes"]
        assert manifest.tokenizer.sha256 == cases["tokenizer"]["sha256"]
        assert manifest.tokenizer.vocab_size == cases["tokenizer"]["vocab_size"]
        assert manifest.tokenizer.special_tokens == cases["tokenizer"]["special_tokens"]
        assert manifest.tokenizer.eos_token_id == cases["tokenizer"]["eos_token_id"]
        for split_name, expected in cases["splits"].items():
            split = dataset.split_manifest(split_name)
            assert dataset.token_count(split_name) == expected["token_count"]
            assert dataset.shard_count(split_name) == expected["shard_count"]
            assert [entry.tokens for entry in split.shards] == expected["shard_tokens"]
            assert split.source.records == expected["records"]

        for case in cases["token_ranges"]:
            actual = dataset.read_tokens(
                case["split"], case["shard"], case["start"], case["length"]
            )
            assert as_list(actual) == case["ids"], case["name"]

        for case in cases["windows"]:
            inputs, targets = dataset.window(
                case["split"], case["shard"], case["start"], case["context_length"]
            )
            assert as_list(inputs) == case["inputs"], case["name"]
            assert as_list(targets) == case["targets"], case["name"]
            context = case["context_length"]
            assert as_list(targets[: context - 1]) == as_list(inputs[1:])
            full = as_list(
                dataset.read_tokens(
                    case["split"], case["shard"], case["start"], context + 1
                )
            )
            assert as_list(inputs) == full[:context]
            assert as_list(targets) == full[1:]

        for case in cases["batches"]:
            windows = [tuple(window) for window in case["windows"]]
            inputs, targets = dataset.batch(
                case["split"], windows, case["context_length"]
            )
            assert inputs.shape == (len(windows), case["context_length"])
            assert targets.shape == (len(windows), case["context_length"])
            assert [as_list(row) for row in inputs] == case["inputs"], case["name"]
            assert [as_list(row) for row in targets] == case["targets"], case["name"]
            for row, (shard, start) in enumerate(windows):
                expected_x, expected_y = dataset.window(
                    case["split"], shard, start, case["context_length"]
                )
                assert as_list(inputs[row]) == as_list(expected_x)
                assert as_list(targets[row]) == as_list(expected_y)

        for case in cases["fixed_windows"]:
            actual = [
                tuple(window)
                for window in dataset.fixed_windows(
                    case["split"], case["context_length"]
                )
            ]
            assert actual == [tuple(window) for window in case["windows"]], case["name"]
            for shard, start in actual:
                dataset.window(case["split"], shard, start, case["context_length"])

        for case in cases["samplers"]:
            sampler = TrainingSampler(
                dataset, case["split"], case["context_length"], case["seed"]
            )
            assert sampler.seed == case["seed"]
            assert sampler.context_length == case["context_length"]
            assert sampler.total_windows == case["total_windows"]
            draws = [list(sampler.next_window()) for _ in range(len(case["draws"]))]
            assert draws == case["draws"], case["name"]
            batch_sampler = TrainingSampler(
                dataset, case["split"], case["context_length"], case["seed"]
            )
            inputs, targets = batch_sampler.next_batch(len(case["batch_windows"]))
            assert inputs.shape == (len(case["batch_windows"]), case["context_length"])
            assert targets.shape == (len(case["batch_windows"]), case["context_length"])
            assert [as_list(row) for row in inputs] == case["batch_inputs"]
            assert [as_list(row) for row in targets] == case["batch_targets"]
            for row, (shard, start) in enumerate(case["batch_windows"]):
                expected_x, expected_y = dataset.window(
                    case["split"], shard, start, case["context_length"]
                )
                assert as_list(inputs[row]) == as_list(expected_x)
                assert as_list(targets[row]) == as_list(expected_y)


def test_shifted_targets_and_window_boundaries_are_enforced() -> None:
    with ShardDataset.open(FIXTURE_DIR) as dataset:
        assert dataset.shard_tokens("train", 0) == 45
        context = 8
        last_start = 45 - context - 1
        inputs, targets = dataset.window("train", 0, last_start, context)
        assert len(inputs) == len(targets) == context
        assert as_list(targets[: context - 1]) == as_list(inputs[1:])
        full = as_list(dataset.read_tokens("train", 0, last_start, context + 1))
        assert as_list(inputs) == full[:context]
        assert as_list(targets) == full[1:]
        original = as_list(inputs)
        inputs[0] = 0
        assert as_list(dataset.window("train", 0, last_start, context)[0]) == original

        with pytest.raises(ShardError, match="out of bounds"):
            dataset.window("train", 0, last_start + 1, context)
        with pytest.raises(ShardError, match="context_length"):
            dataset.window("train", 0, 0, 0)
        with pytest.raises(ShardError, match="context_length"):
            dataset.window("train", 0, 0, -1)
        with pytest.raises(ShardError, match="start"):
            dataset.window("train", 0, -1, context)
        with pytest.raises(ShardError, match="shard index"):
            dataset.window("train", 99, 0, context)
        with pytest.raises(ShardError, match="start"):
            dataset.read_tokens("train", 0, -1, 1)
        with pytest.raises(ShardError, match="out of bounds"):
            dataset.read_tokens("train", 0, 45, 1)
        assert as_list(dataset.read_tokens("train", 0, 45, 0)) == []
        with pytest.raises(ShardError, match="out of bounds"):
            dataset.read_tokens("train", 0, 46, 0)
        with pytest.raises(ShardError, match="length"):
            dataset.read_tokens("train", 0, 0, -1)
        with pytest.raises(ShardError, match="non-negative|positive"):
            dataset.read_tokens("train", 0, True, 1)
        with pytest.raises(ShardError, match="at least one window"):
            dataset.batch("train", [], context)
        with pytest.raises(ShardError, match="context_length"):
            dataset.batch("train", [(0, 0)], 0)
        with pytest.raises(ShardError, match="pair"):
            dataset.batch("train", [(0, 0, 1)], context)


def test_fixed_evaluation_windows_are_deterministic_and_boundary_limited() -> None:
    with ShardDataset.open(FIXTURE_DIR) as dataset:
        first = dataset.fixed_windows("validation", 8)
        second = dataset.fixed_windows("validation", 8)
        assert first == second
        assert len(first) == 22
        assert [window for window in first if window[0] == 0] == [
            (0, 0),
            (0, 8),
            (0, 16),
            (0, 24),
            (0, 32),
        ]
        assert [window for window in first if window[0] == 2] == [
            (2, 0),
            (2, 8),
            (2, 16),
            (2, 24),
            (2, 32),
            (2, 40),
        ]
        for shard, start in first:
            tokens = dataset.shard_tokens("validation", shard)
            assert start + 9 <= tokens
            dataset.window("validation", shard, start, 8)
        assert dataset.fixed_windows("validation", 51) == [(3, 0)]
        with pytest.raises(ShardError, match="context_length"):
            dataset.fixed_windows("validation", 0)
        with pytest.raises(ShardError, match="no eligible windows"):
            dataset.fixed_windows("validation", 52)


def test_training_sampler_is_deterministic_bounded_and_validated() -> None:
    with ShardDataset.open(FIXTURE_DIR) as dataset:
        split = dataset.split_manifest("train")
        context = 8
        expected_total = sum(max(0, entry.tokens - context) for entry in split.shards)
        assert expected_total == 492
        first = TrainingSampler(dataset, "train", context, 42)
        assert first.total_windows == expected_total
        draws = [first.next_window() for _ in range(200)]
        for shard, start in draws:
            assert start + context + 1 <= dataset.shard_tokens("train", shard)
        second = TrainingSampler(dataset, "train", context, 42)
        assert [second.next_window() for _ in range(200)] == draws
        different = TrainingSampler(dataset, "train", context, 43)
        assert [different.next_window() for _ in range(8)] != draws[:8]

        batch_sampler = TrainingSampler(dataset, "train", context, 42)
        inputs, targets = batch_sampler.next_batch(4)
        assert inputs.shape == (4, context)
        assert targets.shape == (4, context)
        for row, (shard, start) in enumerate(draws[:4]):
            expected_x, expected_y = dataset.window("train", shard, start, context)
            assert as_list(inputs[row]) == as_list(expected_x)
            assert as_list(targets[row]) == as_list(expected_y)

        with pytest.raises(ShardError, match="batch_size"):
            first.next_batch(0)
        with pytest.raises(ShardError, match="context_length"):
            TrainingSampler(dataset, "train", 0, 1)
        with pytest.raises(ShardError, match="seed"):
            TrainingSampler(dataset, "train", context, -1)
        with pytest.raises(ShardError, match="seed"):
            TrainingSampler(dataset, "train", context, 1 << 64)
        with pytest.raises(ShardError, match="seed"):
            TrainingSampler(dataset, "train", context, True)
        with pytest.raises(ShardError, match="no eligible windows"):
            TrainingSampler(dataset, "validation", 52, 1)
        with pytest.raises(ShardError, match="unknown split"):
            TrainingSampler(dataset, "test", context, 1)
        with pytest.raises(ShardError, match="unknown split"):
            dataset.read_tokens("test", 0, 0, 1)


def test_manifest_rejects_malformed_or_inconsistent_contracts(tmp_path: Path) -> None:
    cases = [
        ("format_version", lambda value: value.__setitem__("format_version", 2)),
        ("operation", lambda value: value.__setitem__("operation", "verify")),
        (
            "dtype",
            lambda value: value["encoding"].__setitem__("dtype", "uint32"),
        ),
        (
            "byte_order",
            lambda value: value["encoding"].__setitem__("byte_order", "big"),
        ),
        (
            "bytes_per_token",
            lambda value: value["encoding"].__setitem__("bytes_per_token", 4),
        ),
        (
            "cross_story_attention",
            lambda value: value["encoding"].__setitem__("cross_story_attention", False),
        ),
        (
            "shard_boundary",
            lambda value: value["encoding"].__setitem__("shard_boundary", "token"),
        ),
        (
            "shard_target_tokens",
            lambda value: value["encoding"].__setitem__("shard_target_tokens", 0),
        ),
        (
            "windows_within_shard",
            lambda value: value["encoding"].__setitem__("windows_within_shard", False),
        ),
        (
            "missing required special token <bos>",
            lambda value: value["tokenizer"]["special_tokens"].pop("<bos>"),
        ),
        (
            "eos_token_id",
            lambda value: value["tokenizer"].__setitem__("eos_token_id", 2),
        ),
        (
            "vocab_size",
            lambda value: value["tokenizer"].__setitem__("vocab_size", 65537),
        ),
        (
            "sha256",
            lambda value: value["tokenizer"].__setitem__("sha256", "A" * 64),
        ),
        (
            "shard_count",
            lambda value: value["splits"]["train"].__setitem__("shard_count", 14),
        ),
        (
            "token_count",
            lambda value: value["splits"]["train"].__setitem__("token_count", 611),
        ),
        (
            "records",
            lambda value: value["splits"]["train"]["source"].__setitem__("records", 0),
        ),
        (
            "index",
            lambda value: value["splits"]["train"]["shards"][0].__setitem__("index", 1),
        ),
        (
            "bytes",
            lambda value: value["splits"]["train"]["shards"][0].__setitem__(
                "bytes", 44
            ),
        ),
        (
            "unsafe",
            lambda value: value["splits"]["train"]["shards"][0].__setitem__(
                "file", "../train-0000.bin"
            ),
        ),
        (
            "duplicate shard",
            lambda value: value["splits"]["validation"]["shards"][0].__setitem__(
                "file", value["splits"]["train"]["shards"][0]["file"]
            ),
        ),
        (
            "invalid keys",
            lambda value: value.__setitem__("unexpected", True),
        ),
    ]
    for index, (pattern, edit) in enumerate(cases):
        directory = copy_fixture(tmp_path / f"case-{index}")
        manifest_path = directory / "manifest.json"
        value = load_json(manifest_path)
        edit(value)
        manifest_path.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(ShardError, match=pattern):
            ShardManifest.from_file(manifest_path)
        with pytest.raises(ShardError, match=pattern):
            ShardDataset.open(directory)


def test_reader_rejects_modified_truncated_missing_and_invalid_shards(
    tmp_path: Path,
) -> None:
    directory = copy_fixture(tmp_path)
    manifest_path = directory / "manifest.json"
    shard_path = directory / "train-0000.bin"
    original = shard_path.read_bytes()

    shard_path.write_bytes(original[:-2])
    with pytest.raises(ShardError, match="size"):
        ShardDataset.open(directory)
    shard_path.write_bytes(original)

    modified = bytearray(original)
    modified[0] ^= 0x01
    shard_path.write_bytes(bytes(modified))
    with pytest.raises(ShardError, match="checksum mismatch"):
        ShardDataset.open(directory)
    with read_without_verification(directory) as dataset:
        assert as_list(dataset.read_tokens("train", 0, 0, 1)) == [305]
        assert as_list(dataset.read_tokens("train", 0, 0, 2)) == [305, 307]
        # Modified bytes are served when integrity verification is explicitly
        # disabled; closing must not leave an exported buffer behind.
    shard_path.write_bytes(original)

    invalid = bytearray(original)
    invalid[0:2] = (65535).to_bytes(2, "little")
    shard_path.write_bytes(bytes(invalid))
    value = load_json(manifest_path)
    value["splits"]["train"]["shards"][0]["sha256"] = hashlib.sha256(
        bytes(invalid)
    ).hexdigest()
    manifest_path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ShardError, match="invalid token id 65535"):
        ShardDataset.open(directory)
    with read_without_verification(directory) as dataset:
        with pytest.raises(ShardError, match="invalid token id 65535"):
            dataset.read_tokens("train", 0, 0, 1)
        assert as_list(dataset.read_tokens("train", 0, 1, 1)) == [307]
    shard_path.write_bytes(original)

    shard_path.unlink()
    with pytest.raises(ShardError, match="cannot stat shard"):
        ShardDataset.open(directory)
    shard_path.write_bytes(original)

    manifest_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ShardError, match="invalid shard manifest"):
        ShardManifest.from_file(manifest_path)


def test_closed_dataset_rejects_further_reads() -> None:
    dataset = ShardDataset.open(FIXTURE_DIR)
    dataset.close()
    dataset.close()
    with pytest.raises(ShardError, match="closed"):
        dataset.read_tokens("train", 0, 0, 1)
    with pytest.raises(ShardError, match="closed"):
        dataset.split_manifest("train")
