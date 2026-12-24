"""Independent Python reference implementation of the Phase 4 bigram model.

The model has dense float32 weights of shape `(vocab_size, vocab_size)` where
row `x` holds next-token logits after token `x`. It mirrors the Rust
`oxygpt-bigram` contract for cross-entropy, SGD updates, deterministic
generation, and the versioned checkpoint format.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MIN_VOCAB_SIZE = 1
MAX_VOCAB_SIZE = 65_536
BIGRAM_ARCHITECTURE = "bigram"

CHECKPOINT_MAGIC = b"OXYGBG01"
CHECKPOINT_FORMAT_VERSION = 1
CHECKPOINT_DTYPE = "float32"
CHECKPOINT_BYTE_ORDER = "little"
MAX_HEADER_BYTES = 1_048_576
CHECKSUM_BYTES = 32
CHECKPOINT_KEYS = (
    "format_version",
    "architecture",
    "vocab_size",
    "dtype",
    "byte_order",
    "shape",
)

MASK64 = (1 << 64) - 1
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
SPLITMIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
SPLITMIX_MULTIPLIER_2 = 0x94D049BB133111EB
TWO_POW_53 = 9007199254740992.0


class BigramError(ValueError):
    """Raised when bigram arguments, tokens, training, or checkpoints are invalid."""


@dataclass(frozen=True)
class CheckpointInfo:
    """Validated checkpoint metadata matching the Rust `CheckpointInfo` fields."""

    path: Path
    bytes: int
    sha256: str
    payload_sha256: str
    header_bytes: int
    weights_sha256: str
    format_version: int
    architecture: str
    vocab_size: int
    dtype: str
    byte_order: str
    shape: tuple[int, int]
    parameter_count: int


@dataclass(frozen=True)
class GenerateOptions:
    """Options for bigram autoregressive generation."""

    max_new_tokens: int = 32
    seed: int | None = None
    temperature: float = 1.0
    eos_token: int | None = None


class SplitMix64:
    """Deterministic SplitMix64 generator matching the Rust sampler contract."""

    def __init__(self, seed: int) -> None:
        if not _is_int(seed) or seed < 0 or seed > MASK64:
            raise BigramError(f"seed must be an unsigned 64-bit integer, got {seed!r}")
        self._state = seed

    def next_u64(self) -> int:
        """Draw the next 64-bit value."""
        self._state = (self._state + SPLITMIX_INCREMENT) & MASK64
        value = self._state
        value = ((value ^ (value >> 30)) * SPLITMIX_MULTIPLIER_1) & MASK64
        value = ((value ^ (value >> 27)) * SPLITMIX_MULTIPLIER_2) & MASK64
        return (value ^ (value >> 31)) & MASK64


class BigramModel:
    """Dense token-to-next-token bigram model with cross-entropy SGD."""

    def __init__(
        self,
        vocab_size: int,
        weights: np.ndarray | Sequence[Sequence[float]] | None = None,
    ) -> None:
        _validate_vocab_size(vocab_size)
        self._vocab_size = vocab_size
        if weights is None:
            self._weights = np.zeros((vocab_size, vocab_size), dtype=np.float32)
        else:
            self._weights = _validate_weights(vocab_size, weights)

    @property
    def vocab_size(self) -> int:
        """Vocabulary size V."""
        return self._vocab_size

    @property
    def parameter_count(self) -> int:
        """Number of scalar parameters V * V."""
        return self._vocab_size * self._vocab_size

    @property
    def weights(self) -> np.ndarray:
        """Copy of the row-major float32 weights of shape `(V, V)`."""
        return self._weights.copy()

    def logits(self, token_id: int) -> np.ndarray:
        """Copy of the length-V logit row for the next token after `token_id`."""
        checked = self._validate_token_id(token_id, "logits")
        return self._weights[checked].copy()

    def nll_sum(
        self, inputs: Sequence[int] | np.ndarray, targets: Sequence[int] | np.ndarray
    ) -> tuple[float, int]:
        """Return summed negative log-likelihood and pair count."""
        inputs_arr, targets_arr = self._validate_pairs(inputs, targets)
        total_loss = 0.0
        for row, group_targets in _sorted_groups(inputs_arr, targets_arr):
            row_logits = self._weights[row].astype(np.float64)
            max_logit = float(row_logits.max())
            exp_values = np.exp(row_logits - max_logit)
            sum_exp = float(exp_values.sum(dtype=np.float64))
            log_z = max_logit + math.log(sum_exp)
            unique_targets, counts = np.unique(group_targets, return_counts=True)
            target_logit = 0.0
            for target, count in zip(unique_targets, counts, strict=True):
                target_logit += float(count) * float(row_logits[int(target)])
            total_loss += len(group_targets) * log_z - target_logit
            if not math.isfinite(total_loss):
                raise BigramError(f"cross-entropy loss became {total_loss}")
        return total_loss, int(inputs_arr.size)

    def cross_entropy_loss(
        self, inputs: Sequence[int] | np.ndarray, targets: Sequence[int] | np.ndarray
    ) -> float:
        """Mean cross-entropy over shifted input/target pairs."""
        total_loss, count = self.nll_sum(inputs, targets)
        return total_loss / count

    def train_step(
        self,
        inputs: Sequence[int] | np.ndarray,
        targets: Sequence[int] | np.ndarray,
        learning_rate: float,
    ) -> float:
        """Apply one SGD update and return the pre-update mean loss."""
        rate = _validate_learning_rate(learning_rate)
        inputs_arr, targets_arr = self._validate_pairs(inputs, targets)
        pair_count = float(inputs_arr.size)
        total_loss = 0.0
        for row, group_targets in _sorted_groups(inputs_arr, targets_arr):
            row_logits = self._weights[row].astype(np.float64)
            max_logit = float(row_logits.max())
            exp_values = np.exp(row_logits - max_logit)
            sum_exp = float(exp_values.sum(dtype=np.float64))
            log_z = max_logit + math.log(sum_exp)
            unique_targets, counts = np.unique(group_targets, return_counts=True)
            target_logit = 0.0
            for target, count in zip(unique_targets, counts, strict=True):
                target_logit += float(count) * float(row_logits[int(target)])
            row_count = float(len(group_targets))
            total_loss += row_count * log_z - target_logit
            if not math.isfinite(total_loss):
                raise BigramError(f"cross-entropy loss became {total_loss}")

            factor = rate * row_count / pair_count
            updated = row_logits - factor * (exp_values / sum_exp)
            updated[unique_targets] += (rate / pair_count) * counts.astype(np.float64)
            if not np.all(np.isfinite(updated)):
                raise BigramError(f"updated weights for row {row} became non-finite")
            updated_f32 = updated.astype(np.float32)
            if not np.all(np.isfinite(updated_f32)):
                raise BigramError(
                    f"updated float32 weights for row {row} became non-finite"
                )
            self._weights[row] = updated_f32
        return total_loss / pair_count

    def _validate_token_id(self, token_id: int, context: str, position: int = 0) -> int:
        if not _is_int(token_id):
            raise BigramError(
                f"invalid {context} token id {token_id!r} at position {position} "
                f"(vocabulary size {self._vocab_size})"
            )
        value = int(token_id)
        if value < 0 or value >= self._vocab_size:
            raise BigramError(
                f"invalid {context} token id {value} at position {position} "
                f"(vocabulary size {self._vocab_size})"
            )
        return value

    def _validate_pairs(
        self, inputs: Sequence[int] | np.ndarray, targets: Sequence[int] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        inputs_arr = _validate_token_array(inputs, self._vocab_size, "input")
        targets_arr = _validate_token_array(targets, self._vocab_size, "target")
        if inputs_arr.size != targets_arr.size:
            raise BigramError(
                f"inputs length {inputs_arr.size} does not match "
                f"targets length {targets_arr.size}"
            )
        return inputs_arr, targets_arr


def generate(
    model: BigramModel,
    start_token: int,
    options: GenerateOptions,
) -> list[int]:
    """Generate new tokens after `start_token` using greedy or seeded sampling."""
    current = model._validate_token_id(start_token, "start")
    if not _is_int(options.max_new_tokens) or options.max_new_tokens < 1:
        raise BigramError(
            f"max_new_tokens must be a positive integer, got {options.max_new_tokens!r}"
        )
    if (
        isinstance(options.temperature, bool)
        or not isinstance(options.temperature, (int, float))
        or not math.isfinite(float(options.temperature))
        or float(options.temperature) <= 0.0
    ):
        raise BigramError(
            f"temperature must be finite and positive, got {options.temperature!r}"
        )
    temperature = float(options.temperature)
    eos_token: int | None = None
    if options.eos_token is not None:
        eos_token = model._validate_token_id(options.eos_token, "eos")
    rng: SplitMix64 | None = None
    if options.seed is not None:
        rng = SplitMix64(options.seed)
    generated: list[int] = []
    for _ in range(int(options.max_new_tokens)):
        logits = model._weights[current]
        if rng is None:
            next_token = int(np.argmax(logits))
        else:
            next_token = _sample_categorical(logits, rng, temperature)
        generated.append(next_token)
        if eos_token is not None and next_token == eos_token:
            break
        current = next_token
    return generated


def save_checkpoint(
    model: BigramModel, path: str | Path, *, force: bool = False
) -> CheckpointInfo:
    """Atomically save a version-1 checkpoint, rejecting existing outputs unless forced."""
    resolved = Path(path)
    if resolved.exists() and not force:
        raise BigramError(f"output file already exists: {resolved}")
    if resolved.is_dir():
        raise BigramError(f"checkpoint output path is a directory: {resolved}")
    resolved.parent.mkdir(parents=True, exist_ok=True)

    vocab_size = model.vocab_size
    header = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": BIGRAM_ARCHITECTURE,
        "vocab_size": vocab_size,
        "dtype": CHECKPOINT_DTYPE,
        "byte_order": CHECKPOINT_BYTE_ORDER,
        "shape": [vocab_size, vocab_size],
    }
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise BigramError(
            f"checkpoint header {len(header_bytes)} bytes exceeds limit {MAX_HEADER_BYTES}"
        )
    weights = np.ascontiguousarray(model._weights, dtype="<f4")
    if not np.all(np.isfinite(weights)):
        raise BigramError("checkpoint weights contain non-finite values")
    weights_bytes = weights.tobytes(order="C")
    payload = (
        CHECKPOINT_MAGIC
        + struct.pack("<I", len(header_bytes))
        + header_bytes
        + weights_bytes
    )
    payload_digest = hashlib.sha256(payload).digest()
    full_bytes = payload + payload_digest
    full_sha256 = hashlib.sha256(full_bytes).hexdigest()
    payload_sha256 = payload_digest.hex()
    weights_sha256 = hashlib.sha256(weights_bytes).hexdigest()

    temp_path = resolved.parent / (
        f".{resolved.name}.tmp-{os.getpid()}-{time.time_ns()}"
    )
    try:
        with temp_path.open("wb") as handle:
            handle.write(full_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, resolved)
    except Exception:
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise
    return CheckpointInfo(
        path=resolved,
        bytes=len(full_bytes),
        sha256=full_sha256,
        payload_sha256=payload_sha256,
        header_bytes=len(header_bytes),
        weights_sha256=weights_sha256,
        format_version=CHECKPOINT_FORMAT_VERSION,
        architecture=BIGRAM_ARCHITECTURE,
        vocab_size=vocab_size,
        dtype=CHECKPOINT_DTYPE,
        byte_order=CHECKPOINT_BYTE_ORDER,
        shape=(vocab_size, vocab_size),
        parameter_count=model.parameter_count,
    )


def load_checkpoint(path: str | Path) -> BigramModel:
    """Load and fully validate a version-1 bigram checkpoint."""
    model, _info = load_checkpoint_with_info(path)
    return model


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    """Validate a checkpoint and return its metadata."""
    _model, info = load_checkpoint_with_info(path)
    return info


def load_checkpoint_with_info(
    path: str | Path,
) -> tuple[BigramModel, CheckpointInfo]:
    """Validate a checkpoint and return both the model and metadata."""
    resolved = Path(path)
    try:
        data = resolved.read_bytes()
    except OSError as error:
        raise BigramError(
            f"I/O error reading checkpoint {resolved}: {error}"
        ) from error
    minimum_len = 8 + 4 + CHECKSUM_BYTES
    if len(data) < minimum_len:
        raise BigramError(
            f"invalid bigram checkpoint {resolved}: file is {len(data)} bytes, "
            f"smaller than minimum {minimum_len}"
        )
    if data[:8] != CHECKPOINT_MAGIC:
        raise BigramError(
            f"invalid bigram checkpoint {resolved}: bad magic {data[:8]!r} "
            f"(expected {CHECKPOINT_MAGIC!r})"
        )
    header_len = struct.unpack("<I", data[8:12])[0]
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise BigramError(
            f"invalid bigram checkpoint {resolved}: header length {header_len} "
            f"is outside 1..={MAX_HEADER_BYTES}"
        )
    header_end = 12 + header_len
    if len(data) < header_end + CHECKSUM_BYTES:
        raise BigramError(
            f"invalid bigram checkpoint {resolved}: file is truncated inside the "
            f"header or checksum (length {len(data)})"
        )
    try:
        raw_header = json.loads(data[12:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BigramError(
            f"invalid bigram checkpoint {resolved}: invalid header JSON: {error}"
        ) from error
    header = _validate_header(resolved, raw_header)
    vocab_size = int(header["vocab_size"])
    weights_len = vocab_size * vocab_size * 4
    expected_len = header_end + weights_len + CHECKSUM_BYTES
    if len(data) != expected_len:
        raise BigramError(
            f"invalid bigram checkpoint {resolved}: file size {len(data)} does not "
            f"match expected size {expected_len} for vocab_size {vocab_size}"
        )
    payload = data[:-CHECKSUM_BYTES]
    trailer = data[-CHECKSUM_BYTES:]
    payload_digest = hashlib.sha256(payload).digest()
    if trailer != payload_digest:
        raise BigramError(
            f"checksum mismatch for checkpoint {resolved}: expected "
            f"{trailer.hex()}, actual {payload_digest.hex()}"
        )
    weights_bytes = payload[header_end:]
    weights = np.frombuffer(weights_bytes, dtype="<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(weights)):
        bad_index = int(np.flatnonzero(~np.isfinite(weights))[0])
        raise BigramError(
            f"invalid bigram checkpoint {resolved}: weight at flat index "
            f"{bad_index} is non-finite ({weights[bad_index]})"
        )
    model = BigramModel(vocab_size, weights.reshape(vocab_size, vocab_size))
    info = CheckpointInfo(
        path=resolved,
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        payload_sha256=payload_digest.hex(),
        header_bytes=header_len,
        weights_sha256=hashlib.sha256(weights_bytes).hexdigest(),
        format_version=int(header["format_version"]),
        architecture=str(header["architecture"]),
        vocab_size=vocab_size,
        dtype=str(header["dtype"]),
        byte_order=str(header["byte_order"]),
        shape=(int(header["shape"][0]), int(header["shape"][1])),
        parameter_count=vocab_size * vocab_size,
    )
    return model, info


def _validate_header(path: Path, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise BigramError(
            f"invalid bigram checkpoint {path}: header must be a JSON object"
        )
    expected_keys = set(CHECKPOINT_KEYS)
    actual_keys = set(raw.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unknown = sorted(actual_keys - expected_keys)
        raise BigramError(
            f"invalid bigram checkpoint {path}: invalid header keys "
            f"(missing {missing}, unknown {unknown})"
        )
    format_version = _require_int(raw["format_version"], path, "format_version")
    if format_version != CHECKPOINT_FORMAT_VERSION:
        raise BigramError(
            f"invalid bigram checkpoint {path}: unsupported format_version "
            f"{format_version} (expected {CHECKPOINT_FORMAT_VERSION})"
        )
    architecture = raw["architecture"]
    if architecture != BIGRAM_ARCHITECTURE:
        raise BigramError(
            f"invalid bigram checkpoint {path}: unsupported architecture "
            f"{architecture!r} (expected {BIGRAM_ARCHITECTURE!r})"
        )
    vocab_size = _require_int(raw["vocab_size"], path, "vocab_size")
    if vocab_size < MIN_VOCAB_SIZE or vocab_size > MAX_VOCAB_SIZE:
        raise BigramError(
            f"invalid bigram checkpoint {path}: vocab_size {vocab_size} is outside "
            f"supported range {MIN_VOCAB_SIZE}..={MAX_VOCAB_SIZE}"
        )
    dtype = raw["dtype"]
    if dtype != CHECKPOINT_DTYPE:
        raise BigramError(
            f"invalid bigram checkpoint {path}: unsupported dtype {dtype!r} "
            f"(expected {CHECKPOINT_DTYPE!r})"
        )
    byte_order = raw["byte_order"]
    if byte_order != CHECKPOINT_BYTE_ORDER:
        raise BigramError(
            f"invalid bigram checkpoint {path}: unsupported byte_order "
            f"{byte_order!r} (expected {CHECKPOINT_BYTE_ORDER!r})"
        )
    shape = raw["shape"]
    if not isinstance(shape, list) or len(shape) != 2:
        raise BigramError(
            f"invalid bigram checkpoint {path}: shape must be a two-element array"
        )
    rows = _require_int(shape[0], path, "shape[0]")
    cols = _require_int(shape[1], path, "shape[1]")
    if rows != vocab_size or cols != vocab_size:
        raise BigramError(
            f"invalid bigram checkpoint {path}: shape {[rows, cols]} does not match "
            f"[vocab_size, vocab_size] = [{vocab_size}, {vocab_size}]"
        )
    return raw


def _require_int(value: Any, path: Path, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BigramError(
            f"invalid bigram checkpoint {path}: {context} must be an integer"
        )
    return int(value)


def _validate_vocab_size(vocab_size: int) -> None:
    if not _is_int(vocab_size):
        raise BigramError(f"vocab_size must be an integer, got {vocab_size!r}")
    if vocab_size < MIN_VOCAB_SIZE or vocab_size > MAX_VOCAB_SIZE:
        raise BigramError(
            f"vocab_size {vocab_size} is outside supported range "
            f"{MIN_VOCAB_SIZE}..={MAX_VOCAB_SIZE}"
        )


def _validate_learning_rate(learning_rate: float) -> float:
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0.0
    ):
        raise BigramError(
            f"learning_rate must be finite and positive, got {learning_rate!r}"
        )
    return float(learning_rate)


def _validate_weights(
    vocab_size: int, weights: np.ndarray | Sequence[Sequence[float]]
) -> np.ndarray:
    try:
        array = np.array(weights, dtype=np.float32, order="C", copy=True)
    except (TypeError, ValueError) as error:
        raise BigramError(f"invalid weights: {error}") from error
    expected_shape = (vocab_size, vocab_size)
    if array.shape != expected_shape:
        raise BigramError(
            f"weights shape {array.shape} does not match {expected_shape}"
        )
    if not np.all(np.isfinite(array)):
        bad_index = int(np.flatnonzero(~np.isfinite(array.ravel()))[0])
        raise BigramError(f"weight at flat index {bad_index} is non-finite")
    return array


def _validate_token_array(
    values: Sequence[int] | np.ndarray, vocab_size: int, context: str
) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise BigramError(f"{context}s must be a one-dimensional sequence")
    if array.size == 0:
        raise BigramError(f"{context}s must not be empty")
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.integer):
        raise BigramError(f"{context}s must contain integer token IDs")
    invalid = np.flatnonzero((array < 0) | (array >= vocab_size))
    if invalid.size:
        position = int(invalid[0])
        raise BigramError(
            f"invalid {context} token id {int(array[position])} at position "
            f"{position} (vocabulary size {vocab_size})"
        )
    return array.astype(np.int64, copy=False)


def _sorted_groups(
    inputs: np.ndarray, targets: np.ndarray
) -> list[tuple[int, np.ndarray]]:
    order = np.lexsort((targets, inputs))
    sorted_inputs = inputs[order]
    sorted_targets = targets[order]
    boundaries = np.flatnonzero(sorted_inputs[1:] != sorted_inputs[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [sorted_inputs.size]))
    return [
        (int(sorted_inputs[int(start)]), sorted_targets[int(start) : int(end)])
        for start, end in zip(starts, ends, strict=True)
    ]


def _sample_categorical(logits: np.ndarray, rng: SplitMix64, temperature: float) -> int:
    values = logits.tolist()
    max_scaled = -math.inf
    for value in values:
        scaled = value / temperature
        max_scaled = max(max_scaled, scaled)
    exp_values: list[float] = []
    sum_exp = 0.0
    for value in values:
        exponent = math.exp(value / temperature - max_scaled)
        exp_values.append(exponent)
        sum_exp += exponent
    unit = (rng.next_u64() >> 11) * (1.0 / TWO_POW_53)
    target = unit * sum_exp
    cumulative = 0.0
    for index, exponent in enumerate(exp_values):
        cumulative += exponent
        if cumulative > target:
            return index
    return len(exp_values) - 1


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )
