"""Cross-language tokenizer parity tests against the committed Linux-trained fixture."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from python.reference.tokenizer import TokenizerArtifact

FIXTURE_DIR = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "tokenizer_mini"
)


def load_json(name: str) -> dict[str, Any]:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def test_fixture_metadata_matches_artifact() -> None:
    metadata = load_json("metadata.json")
    tokenizer_path = FIXTURE_DIR / "tokenizer.json"
    artifact = TokenizerArtifact.from_file(tokenizer_path)

    assert metadata["format_version"] == 1
    assert metadata["tokenizer"]["file"] == "tokenizer.json"
    assert (
        metadata["tokenizer"]["sha256"]
        == hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    )
    assert metadata["tokenizer"]["bytes"] == tokenizer_path.stat().st_size
    assert metadata["model"]["vocab_size_actual"] == artifact.vocab_size
    assert metadata["model"]["vocab_size_target"] == 320
    assert metadata["model"]["tokenizers_version"] == "0.22.2"
    assert metadata["special_tokens"] == artifact.special_tokens
    assert metadata["vocabulary"] == artifact.vocabulary
    assert len(metadata["vocabulary"]) == 320
    assert metadata["vocabulary"]["<eos>"] == 3
    assert metadata["byte_alphabet"] == {
        "size": 256,
        "all_single_byte_tokens_present": True,
    }
    assert artifact.special_tokens == {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<eos>": 3,
    }
    assert artifact.unk_token_id == 1


def test_golden_parity_cases_match_rust_and_python() -> None:
    fixture = load_json("parity_cases.json")
    tokenizer_path = FIXTURE_DIR / fixture["tokenizer_file"]
    assert (
        fixture["tokenizer_sha256"]
        == hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    )
    artifact = TokenizerArtifact.from_file(tokenizer_path)
    assert fixture["special_tokens"] == artifact.special_tokens

    for case in fixture["cases"]:
        ids, tokens = artifact.encode_detailed(
            case["text"], add_bos=case["add_bos"], add_eos=case["add_eos"]
        )
        assert ids == case["ids"], case["name"]
        assert tokens == case["tokens"], case["name"]
        assert artifact.decode(ids) == case["decoded"], case["name"]
        assert (
            artifact.decode(ids, skip_special_tokens=True)
            == case["decoded_skipping_specials"]
        ), case["name"]
        assert artifact.decode(artifact.encode(case["text"])) == case["text"], case[
            "name"
        ]
        # Encoding is deterministic across repeated calls.
        assert (
            artifact.encode(
                case["text"], add_bos=case["add_bos"], add_eos=case["add_eos"]
            )
            == case["ids"]
        )


def test_unicode_whitespace_boundary_and_special_token_behavior() -> None:
    artifact = TokenizerArtifact.from_file(FIXTURE_DIR / "tokenizer.json")
    texts = [
        "",
        " ",
        "\n\t\r\n",
        "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
        "Zoë saw a 🐢 near the pond.\n\tIt smiled.",
        "Café naïve — résumé… 你好 مرحبا",
        "a\u0000b\u007fc\u000bd",
        "<pad><unk><bos><eos>",
        "before <eos> after",
    ]
    for text in texts:
        ids = artifact.encode(text)
        assert artifact.decode(ids) == text
        expected_without_specials = text
        for special in ("<pad>", "<unk>", "<bos>", "<eos>"):
            expected_without_specials = expected_without_specials.replace(special, "")
        assert (
            artifact.decode(ids, skip_special_tokens=True) == expected_without_specials
        )

    bos_ids = artifact.encode("hello", add_bos=True, add_eos=True)
    assert bos_ids[0] == artifact.special_tokens["<bos>"]
    assert bos_ids[-1] == artifact.special_tokens["<eos>"]
    assert artifact.decode(bos_ids, skip_special_tokens=True) == "hello"


def test_invalid_token_ids_are_rejected() -> None:
    artifact = TokenizerArtifact.from_file(FIXTURE_DIR / "tokenizer.json")
    with pytest.raises(ValueError, match="invalid token id"):
        artifact.decode([artifact.vocab_size])
    with pytest.raises(ValueError, match="invalid token id"):
        artifact.decode([0, -1])
    assert artifact.decode([artifact.vocab_size - 1]) != ""
