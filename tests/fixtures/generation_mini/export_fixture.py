"""Regenerate the committed synthetic Phase 11 bundle and parity cases.

Run from the repository root with:
uv run --locked -m tests.fixtures.generation_mini.export_fixture
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch

from python.reference.generate import GenerateOptions, generate
from python.reference.gpt import GPT, Config
from python.reference.tokenizer import TokenizerArtifact

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
TOKENIZER_SOURCE = REPO / "tests/fixtures/tokenizer_mini/tokenizer.json"
SEED = 20_261_223


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    cfg = Config(
        vocab_size=320,
        context=16,
        width=16,
        layers=1,
        heads=2,
        ffn=32,
    )
    model = GPT(cfg).eval()
    tokenizer_file = ROOT / "tokenizer.json"
    shutil.copyfile(TOKENIZER_SOURCE, tokenizer_file)
    tokenizer = TokenizerArtifact.from_file(tokenizer_file)
    eos_id = tokenizer.token_to_id("<eos>")
    assert eos_id is not None
    assert tokenizer.vocab_size == cfg.vocab_size

    model_path = ROOT / "model.safetensors"
    model.export(model_path)
    config_json = json.dumps(asdict(cfg), indent=2) + "\n"
    (ROOT / "config.json").write_text(config_json)
    with torch.no_grad():
        probe_logits = model(torch.tensor([[eos_id]])).flatten().tolist()
    metadata = {
        "version": 1,
        "step": 0,
        "architecture": "oxygpt-gpt-v1",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "dtype": "F32",
        "dataset_manifest_sha256": hashlib.sha256(
            b"oxygpt-generation-mini-fixture-v1"
        ).hexdigest(),
        "training_tokens": 0,
        "git_revision": "fixture",
        "burn": "0.22.1",
        "safetensors": "0.8.0",
        "tokenizer": {
            "path": "tests/fixtures/tokenizer_mini/tokenizer.json",
            "bytes": tokenizer_file.stat().st_size,
            "sha256": sha256(tokenizer_file),
            "vocab_size": tokenizer.vocab_size,
            "special_tokens": tokenizer.special_tokens,
            "eos_token_id": eos_id,
        },
        "probe_id": eos_id,
        "logits": probe_logits,
    }
    (ROOT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    files = ("config.json", "metadata.json", "model.safetensors", "tokenizer.json")
    checksums = {name: sha256(ROOT / name) for name in files}
    (ROOT / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")

    def prompt_ids(text: str) -> list[int]:
        return tokenizer.encode(text)

    def run_case(
        name: str,
        prompt_text: str,
        *,
        max_new_tokens: int,
        seed: int | None,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        eos_token: int | None,
    ) -> dict[str, object]:
        ids = prompt_ids(prompt_text)
        options = GenerateOptions(
            max_new_tokens=max_new_tokens,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token=eos_token,
        )
        result = generate(model, ids, options)
        generated_text = tokenizer.decode(
            list(result.generated_token_ids), skip_special_tokens=True
        )
        return {
            "name": name,
            "prompt_text": prompt_text,
            "prompt_token_ids": ids,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "eos_token": eos_token,
            "stop_reason": result.stop_reason,
            "generated_token_ids": list(result.generated_token_ids),
            "generated_text": generated_text,
        }

    greedy = run_case(
        "greedy_max_tokens",
        "Once",
        max_new_tokens=6,
        seed=None,
        temperature=1.0,
        top_k=None,
        top_p=None,
        eos_token=eos_id,
    )
    first_greedy = int(greedy["generated_token_ids"][0])
    sampled = run_case(
        "sampled_temperature_top_k_top_p",
        "Once",
        max_new_tokens=8,
        seed=42,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        eos_token=eos_id,
    )
    first_sampled = int(sampled["generated_token_ids"][0])
    cases = [
        greedy,
        run_case(
            "greedy_eos",
            "Once",
            max_new_tokens=4,
            seed=None,
            temperature=1.0,
            top_k=None,
            top_p=None,
            eos_token=first_greedy,
        ),
        run_case(
            "greedy_context_limit",
            "Once upon a time",
            max_new_tokens=32,
            seed=None,
            temperature=1.0,
            top_k=None,
            top_p=None,
            eos_token=None,
        ),
        sampled,
        run_case(
            "sampled_top_p",
            "Lily",
            max_new_tokens=6,
            seed=7,
            temperature=1.2,
            top_k=None,
            top_p=0.8,
            eos_token=eos_id,
        ),
        run_case(
            "sampled_top_k",
            "The little",
            max_new_tokens=6,
            seed=123,
            temperature=0.5,
            top_k=4,
            top_p=None,
            eos_token=eos_id,
        ),
        run_case(
            "sampled_eos",
            "Once",
            max_new_tokens=5,
            seed=42,
            temperature=0.8,
            top_k=16,
            top_p=0.9,
            eos_token=first_sampled,
        ),
    ]
    parity = {
        "format_version": 1,
        "fixture": "generation_mini",
        "context": cfg.context,
        "vocab_size": cfg.vocab_size,
        "model_sha256": sha256(model_path),
        "tokenizer_sha256": sha256(tokenizer_file),
        "eos_token_id": eos_id,
        "cases": cases,
    }
    (ROOT / "parity_cases.json").write_text(json.dumps(parity, indent=2) + "\n")
    print(
        f"wrote {model_path.stat().st_size} byte fixture with "
        f"{metadata['parameters']} parameters and {len(cases)} parity cases"
    )


if __name__ == "__main__":
    main()
