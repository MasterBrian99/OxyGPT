"""Phase 11 generation parity and validation tests for the Python reference."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from python.reference.bundle import load_bundle
from python.reference.generate import (
    GenerateOptions,
    GenerationError,
    SplitMix64,
    generate,
)
from python.reference.tokenizer import TokenizerArtifact

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/generation_mini"


def load_reference():
    model, _ = load_bundle(FIXTURE)
    tokenizer = TokenizerArtifact.from_file(FIXTURE / "tokenizer.json")
    return model, tokenizer


def options_from_case(case: dict) -> GenerateOptions:
    return GenerateOptions(
        max_new_tokens=case["max_new_tokens"],
        seed=case["seed"],
        temperature=case["temperature"],
        top_k=case["top_k"],
        top_p=case["top_p"],
        eos_token=case["eos_token"],
    )


def test_splitmix64_matches_reference_sequence() -> None:
    rng = SplitMix64(42)
    assert [rng.next_u64() for _ in range(4)] == [
        13679457532755275413,
        2949826092126892291,
        5139283748462763858,
        6349198060258255764,
    ]


def test_fixture_cases_match_rust_parity_contract() -> None:
    parity = json.loads((FIXTURE / "parity_cases.json").read_text())
    assert parity["format_version"] == 1
    model, tokenizer = load_reference()
    assert tokenizer.vocab_size == parity["vocab_size"]
    assert tokenizer.token_to_id("<eos>") == parity["eos_token_id"]
    for case in parity["cases"]:
        prompt_ids = tokenizer.encode(case["prompt_text"])
        assert prompt_ids == case["prompt_token_ids"]
        streamed: list[int] = []
        result = generate(
            model,
            prompt_ids,
            options_from_case(case),
            on_token=streamed.append,
        )
        assert list(result.prompt_token_ids) == case["prompt_token_ids"]
        assert list(result.generated_token_ids) == case["generated_token_ids"], case[
            "name"
        ]
        assert result.stop_reason == case["stop_reason"], case["name"]
        assert list(streamed) == case["generated_token_ids"]
        assert (
            tokenizer.decode(list(result.generated_token_ids), skip_special_tokens=True)
            == case["generated_text"]
        )
        if case["seed"] is not None:
            repeated = generate(model, prompt_ids, options_from_case(case))
            assert repeated == result


def test_prompt_options_context_and_seeded_reproducibility() -> None:
    model, _ = load_reference()
    prompt = [1, 2]

    greedy = GenerateOptions(max_new_tokens=5)
    first = generate(model, prompt, greedy)
    second = generate(model, prompt, greedy)
    assert first == second

    sampled = GenerateOptions(
        max_new_tokens=5,
        seed=42,
        temperature=0.8,
        top_k=8,
        top_p=0.9,
    )
    first_sampled = generate(model, prompt, sampled)
    second_sampled = generate(model, prompt, sampled)
    assert first_sampled == second_sampled
    assert first_sampled.stop_reason == "max_new_tokens"

    full_context = generate(
        model, list(range(model.cfg.context)), GenerateOptions(max_new_tokens=1)
    )
    assert full_context.generated_token_ids == ()
    assert full_context.stop_reason == "context_limit"

    first_greedy = generate(
        model, prompt, GenerateOptions(max_new_tokens=1)
    ).generated_token_ids[0]
    eos = generate(
        model,
        prompt,
        GenerateOptions(max_new_tokens=4, eos_token=first_greedy),
    )
    assert eos.generated_token_ids == (first_greedy,)
    assert eos.stop_reason == "eos"


def test_generation_validation_rejects_bad_arguments() -> None:
    model, _ = load_reference()
    prompt = [1, 2]
    bad_options = [
        GenerateOptions(max_new_tokens=0),
        GenerateOptions(max_new_tokens=-1),
        GenerateOptions(max_new_tokens=True),  # type: ignore[arg-type]
        GenerateOptions(max_new_tokens=1, seed=-1),
        GenerateOptions(max_new_tokens=1, seed=1 << 64),
        GenerateOptions(max_new_tokens=1, seed=True),  # type: ignore[arg-type]
        GenerateOptions(max_new_tokens=1, temperature=0.0),
        GenerateOptions(max_new_tokens=1, temperature=-1.0),
        GenerateOptions(max_new_tokens=1, temperature=math.nan),
        GenerateOptions(max_new_tokens=1, temperature=math.inf),
        GenerateOptions(max_new_tokens=1, temperature=True),  # type: ignore[arg-type]
        GenerateOptions(max_new_tokens=1, top_k=0),
        GenerateOptions(max_new_tokens=1, top_k=-1),
        GenerateOptions(max_new_tokens=1, top_k=True),  # type: ignore[arg-type]
        GenerateOptions(max_new_tokens=1, top_p=0.0),
        GenerateOptions(max_new_tokens=1, top_p=-0.5),
        GenerateOptions(max_new_tokens=1, top_p=1.5),
        GenerateOptions(max_new_tokens=1, top_p=math.nan),
        GenerateOptions(max_new_tokens=1, top_p=math.inf),
        GenerateOptions(max_new_tokens=1, top_p=True),  # type: ignore[arg-type]
        GenerateOptions(max_new_tokens=1, eos_token=-1),
        GenerateOptions(max_new_tokens=1, eos_token=320),
        GenerateOptions(max_new_tokens=1, eos_token=True),  # type: ignore[arg-type]
    ]
    for options in bad_options:
        with pytest.raises(GenerationError):
            generate(model, prompt, options)

    for bad_prompt in ([], list(range(model.cfg.context + 1)), [-1], [320], [True]):
        with pytest.raises(GenerationError):
            generate(model, bad_prompt, GenerateOptions(max_new_tokens=1))
    with pytest.raises(GenerationError):
        generate(model, "not ids", GenerateOptions(max_new_tokens=1))  # type: ignore[arg-type]
