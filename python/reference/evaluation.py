"""Independent Python reference for deterministic held-out evaluation metrics.

This module loads the same portable bundle and memory-mapped token shards as the
Rust evaluator and computes exact token-weighted cross-entropy, perplexity, and
bits per raw UTF-8 byte on the first fixed validation windows. It does not
depend on the Rust evaluation library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .bundle import load_bundle
from .gpt import GPT
from .llama import Llama
from .shards import ShardDataset
from .tokenizer import TokenizerArtifact

FORMAT_VERSION = 1
TOOL = "orvaxis-python-evaluation-reference"
SPLIT = "validation"
LN_2 = math.log(2.0)


class EvaluationError(ValueError):
    """Raised when evaluation inputs, options, or metrics are invalid."""


@dataclass(frozen=True)
class LossMetrics:
    """Token-weighted held-out metrics matching the Rust report contract."""

    windows: int
    valid_tokens: int
    text_bytes: int
    nll_nats: float
    nll_bits: float
    loss: float
    perplexity: float
    bits_per_byte: float | None


@dataclass(frozen=True)
class HeldoutResult:
    """Selected windows and metrics from one deterministic held-out run."""

    metrics: LossMetrics
    windows: tuple[tuple[int, int], ...]
    context_length: int
    batch_size: int
    batches: int


def _printable_byte(byte: int) -> bool:
    return 33 <= byte <= 126 or 161 <= byte <= 172 or 174 <= byte <= 255


_EXCLUDED_BYTES = tuple(byte for byte in range(256) if not _printable_byte(byte))


def byte_level_byte(character: str) -> int:
    """Invert the GPT-2 byte-level mapping for one token-string character."""
    if len(character) != 1:
        raise EvaluationError(f"expected one character, got {character!r}")
    scalar = ord(character)
    if scalar <= 255 and _printable_byte(scalar):
        return scalar
    if scalar >= 256:
        index = scalar - 256
        if 0 <= index < len(_EXCLUDED_BYTES):
            return _EXCLUDED_BYTES[index]
    raise EvaluationError(
        f"character {character!r} (U+{scalar:04X}) is not byte-level encoded"
    )


def token_byte_len(tokenizer: TokenizerArtifact, token_id: int) -> int:
    """Return raw data byte length; project special tokens contribute zero."""
    if isinstance(token_id, bool) or not isinstance(token_id, int):
        raise EvaluationError(f"token id must be an integer, got {token_id!r}")
    if token_id in tokenizer.special_tokens.values():
        return 0
    token = tokenizer.id_to_token(token_id)
    if token is None:
        raise EvaluationError(
            f"invalid token id {token_id} for vocabulary size {tokenizer.vocab_size}"
        )
    for character in token:
        byte_level_byte(character)
    return len(token)


def select_fixed_windows(
    dataset: ShardDataset, context_length: int, windows: int
) -> list[tuple[int, int]]:
    """Return the first deterministic fixed validation windows."""
    if not isinstance(context_length, int) or context_length < 1:
        raise EvaluationError("context_length must be a positive integer")
    if not isinstance(windows, int) or windows < 1:
        raise EvaluationError("windows must be a positive integer")
    selected = dataset.fixed_windows(SPLIT, context_length)[:windows]
    if len(selected) != windows:
        raise EvaluationError(
            f"requested {windows} fixed windows at context length "
            f"{context_length}, but only {len(selected)} are available"
        )
    return [(int(shard), int(start)) for shard, start in selected]


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    byte_lengths: list[int],
) -> tuple[float, int]:
    """Accumulate float64 NLL and raw target bytes for one batch."""
    if logits.ndim != 3:
        raise EvaluationError(
            f"expected logits [B,T,V], got shape {tuple(logits.shape)}"
        )
    if tuple(logits.shape[:2]) != tuple(targets.shape):
        raise EvaluationError(
            f"logits shape {tuple(logits.shape)} does not match targets "
            f"{tuple(targets.shape)}"
        )
    vocab_size = int(logits.shape[2])
    if targets.numel() == 0:
        raise EvaluationError("evaluation batch has no valid target positions")
    if bool((targets < 0).any()) or bool((targets >= vocab_size).any()):
        raise EvaluationError("target outside vocabulary")
    logits64 = logits.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(logits64).all()):
        raise EvaluationError("nonfinite model logits")
    max_logits = logits64.max(dim=-1, keepdim=True).values
    exp_values = torch.exp(logits64 - max_logits)
    sum_exp = exp_values.sum(dim=-1, keepdim=True)
    if not bool(torch.isfinite(sum_exp).all()) or bool((sum_exp <= 0).any()):
        raise EvaluationError("invalid softmax denominator")
    log_sum_exp = max_logits + torch.log(sum_exp)
    targets_cpu = targets.detach().to(device="cpu", dtype=torch.long)
    target_logits = logits64.gather(-1, targets_cpu.unsqueeze(-1))
    nll = log_sum_exp.squeeze(-1) - target_logits.squeeze(-1)
    if not bool(torch.isfinite(nll).all()) or bool((nll < -1e-9).any()):
        raise EvaluationError("invalid negative log-likelihood")
    total_nll = float(nll.clamp_min(0.0).sum().item())
    flat_targets = targets_cpu.reshape(-1).tolist()
    text_bytes = sum(byte_lengths[int(token)] for token in flat_targets)
    return total_nll, int(text_bytes)


def evaluate_heldout(
    model: GPT | Llama,
    tokenizer: TokenizerArtifact,
    dataset: ShardDataset,
    *,
    context_length: int,
    windows: int,
    batch_size: int,
) -> HeldoutResult:
    """Evaluate deterministic held-out loss, perplexity, and bits per byte."""
    cfg = model.cfg
    if not isinstance(batch_size, int) or batch_size < 1:
        raise EvaluationError("batch_size must be a positive integer")
    if context_length < 1 or context_length > cfg.context:
        raise EvaluationError(
            f"context_length {context_length} must be in 1..={cfg.context}"
        )
    if tokenizer.vocab_size != cfg.vocab_size:
        raise EvaluationError(
            f"tokenizer vocabulary {tokenizer.vocab_size} differs from "
            f"model vocabulary {cfg.vocab_size}"
        )
    manifest = dataset.manifest
    if manifest.tokenizer.vocab_size != cfg.vocab_size:
        raise EvaluationError("shard manifest vocabulary differs from model vocabulary")
    tokenizer_sha = hashlib.sha256(tokenizer.path.read_bytes()).hexdigest()
    if manifest.tokenizer.sha256 != tokenizer_sha:
        raise EvaluationError(
            "shard manifest tokenizer hash differs from bundle tokenizer"
        )
    if manifest.tokenizer.special_tokens != tokenizer.special_tokens:
        raise EvaluationError(
            "shard manifest special tokens differ from bundle tokenizer"
        )
    if manifest.tokenizer.eos_token_id != tokenizer.token_to_id("<eos>"):
        raise EvaluationError(
            "shard manifest EOS token ID differs from bundle tokenizer"
        )
    selected = select_fixed_windows(dataset, context_length, windows)
    byte_lengths = [
        token_byte_len(tokenizer, token_id) for token_id in range(tokenizer.vocab_size)
    ]
    total_nll = 0.0
    valid_tokens = 0
    text_bytes = 0
    batches = 0
    for index in range(0, len(selected), batch_size):
        chunk = selected[index : index + batch_size]
        inputs, targets = dataset.batch(SPLIT, chunk, context_length)
        input_tensor = torch.from_numpy(inputs.astype("int64"))
        target_tensor = torch.from_numpy(targets.astype("int64"))
        with torch.no_grad():
            logits = model(input_tensor)
        nll, batch_bytes = compute_metrics(
            logits,
            target_tensor,
            byte_lengths=byte_lengths,
        )
        total_nll += nll
        valid_tokens += int(target_tensor.numel())
        text_bytes += batch_bytes
        batches += 1
    if not math.isfinite(total_nll) or total_nll < 0.0:
        raise EvaluationError(f"invalid total NLL {total_nll}")
    loss = total_nll / valid_tokens
    if not math.isfinite(loss):
        raise EvaluationError(f"nonfinite loss {loss}")
    perplexity = math.exp(loss)
    if not math.isfinite(perplexity):
        raise EvaluationError(f"perplexity overflow for loss {loss}")
    nll_bits = total_nll / LN_2
    bits_per_byte = nll_bits / text_bytes if text_bytes > 0 else None
    if bits_per_byte is not None and not math.isfinite(bits_per_byte):
        raise EvaluationError(f"nonfinite bits per byte {bits_per_byte}")
    metrics = LossMetrics(
        windows=len(selected),
        valid_tokens=valid_tokens,
        text_bytes=text_bytes,
        nll_nats=total_nll,
        nll_bits=nll_bits,
        loss=loss,
        perplexity=perplexity,
        bits_per_byte=bits_per_byte,
    )
    return HeldoutResult(
        metrics=metrics,
        windows=tuple(selected),
        context_length=context_length,
        batch_size=batch_size,
        batches=batches,
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hardware() -> dict[str, Any]:
    cpu_model = None
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    total_memory = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                fields = line.split(":", 1)[1].split()
                if len(fields) == 2 and fields[1] == "kB":
                    total_memory = int(fields[0]) * 1024
                break
    except (OSError, ValueError):
        pass
    return {
        "os": platform.system().lower(),
        "arch": platform.machine(),
        "logical_cpus": os.cpu_count() or 1,
        "cpu_model": cpu_model,
        "total_memory_bytes": total_memory,
    }


def _peak_rss_bytes() -> int | None:
    try:
        usage = resource.getrusage(resource.RUSAGE_SELF)
    except (AttributeError, OSError):
        return None
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    return int(usage.ru_maxrss) * (1024 if sys.platform.startswith("linux") else 1)


def build_report(
    bundle_path: Path,
    shards_path: Path,
    *,
    context_length: int,
    windows: int,
    batch_size: int,
) -> dict[str, Any]:
    """Load artifacts, evaluate, and assemble a machine-readable report."""
    started = time.perf_counter()
    model, raw_tokenizer = load_bundle(bundle_path)
    tokenizer = TokenizerArtifact(raw_tokenizer, bundle_path / "tokenizer.json")
    load_seconds = time.perf_counter() - started
    metadata = json.loads((bundle_path / "metadata.json").read_text(encoding="utf-8"))
    if context_length < 1 or context_length > model.cfg.context:
        raise EvaluationError(
            f"context_length {context_length} must be in 1..={model.cfg.context}"
        )
    shards_started = time.perf_counter()
    with ShardDataset.open(shards_path) as dataset:
        shards_open_seconds = time.perf_counter() - shards_started
        manifest = dataset.manifest
        manifest_path = shards_path / "manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest_file_sha256 = _sha256_bytes(manifest_bytes)
        manifest_semantic_sha256 = _sha256_bytes(
            json.dumps(json.loads(manifest_bytes), separators=(",", ":")).encode(
                "utf-8"
            )
        )
        if manifest.tokenizer.sha256 != metadata["tokenizer"]["sha256"]:
            raise EvaluationError(
                "bundle tokenizer SHA-256 does not match shard manifest"
            )
        if manifest.tokenizer.vocab_size != model.cfg.vocab_size:
            raise EvaluationError("shard manifest vocabulary differs from model")
        if manifest.tokenizer.special_tokens != metadata["tokenizer"]["special_tokens"]:
            raise EvaluationError("bundle special tokens differ from shard manifest")
        if manifest.tokenizer.eos_token_id != metadata["tokenizer"]["eos_token_id"]:
            raise EvaluationError("bundle EOS token ID differs from shard manifest")
        evaluate_started = time.perf_counter()
        result = evaluate_heldout(
            model,
            tokenizer,
            dataset,
            context_length=context_length,
            windows=windows,
            batch_size=batch_size,
        )
        evaluate_seconds = time.perf_counter() - evaluate_started
        split_manifest = manifest.splits[SPLIT]
    model_bytes = (bundle_path / "model.safetensors").stat().st_size
    tokenizer_bytes = (bundle_path / "tokenizer.json").stat().st_size
    metrics = asdict(result.metrics)
    return {
        "format_version": FORMAT_VERSION,
        "tool": TOOL,
        "operation": "heldout_evaluation",
        "bundle": {
            "path": str(bundle_path),
            "model_sha256": _sha256_bytes(
                (bundle_path / "model.safetensors").read_bytes()
            ),
            "model_file_bytes": model_bytes,
            "step": metadata["step"],
            "architecture": metadata["architecture"],
            "parameters": metadata["parameters"],
            "dtype": metadata["dtype"],
            "dataset_manifest_sha256": metadata["dataset_manifest_sha256"],
            "training_tokens": metadata["training_tokens"],
            "tokenizer_sha256": metadata["tokenizer"]["sha256"],
        },
        "dataset": {
            "path": str(shards_path),
            "manifest_file_sha256": manifest_file_sha256,
            "manifest_semantic_sha256": manifest_semantic_sha256,
            "format_version": manifest.format_version,
            "split": SPLIT,
            "source": {
                "path": split_manifest.source.path,
                "bytes": split_manifest.source.bytes,
                "sha256": split_manifest.source.sha256,
                "records": split_manifest.source.records,
            },
            "split_token_count": split_manifest.token_count,
            "split_unknown_token_count": split_manifest.unknown_token_count,
            "split_shard_count": split_manifest.shard_count,
            "tokenizer_sha256": manifest.tokenizer.sha256,
            "vocab_size": manifest.tokenizer.vocab_size,
        },
        "identity_checks": {
            "tokenizer_sha256_matches_dataset": True,
            "tokenizer_contract_matches_dataset": True,
            "bundle_dataset_manifest_matches": (
                metadata["dataset_manifest_sha256"] == manifest_semantic_sha256
            ),
        },
        "settings": {
            "context_length": result.context_length,
            "windows": len(result.windows),
            "batch_size": result.batch_size,
            "batches": result.batches,
            "window_specs": [
                {"shard": shard, "start": start} for shard, start in result.windows
            ],
        },
        "metrics": metrics,
        "hardware": _hardware(),
        "backend": {
            "device": "cpu",
            "backend": "pytorch-cpu",
            "dtype": "F32",
            "torch": torch.__version__,
        },
        "timing": {
            "load_seconds": load_seconds,
            "dataset_open_seconds": shards_open_seconds,
            "evaluate_seconds": evaluate_seconds,
            "tokens_per_second": (
                metrics["valid_tokens"] / evaluate_seconds
                if evaluate_seconds > 0.0
                else 0.0
            ),
        },
        "memory": {
            "peak_rss_bytes": _peak_rss_bytes(),
            "rss_bytes": None,
            "model_file_bytes": model_bytes,
            "tokenizer_file_bytes": tokenizer_bytes,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent Python held-out evaluation reference"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        model_config = json.loads(
            (args.bundle / "config.json").read_text(encoding="utf-8")
        )
        context_length = (
            args.context_length
            if args.context_length is not None
            else int(model_config["context"])
        )
        torch.set_num_threads(1)
        report = build_report(
            args.bundle,
            args.shards,
            context_length=context_length,
            windows=args.windows,
            batch_size=args.batch_size,
        )
    except (
        EvaluationError,
        OSError,
        ValueError,
        KeyError,
        json.JSONDecodeError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
