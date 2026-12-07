"""Validated memory-mapped reader and deterministic sampler for token shards.

The binary contract matches `oxygpt-shards` format version 1: separate train
and validation shard sets of little-endian unsigned 16-bit token IDs with a
versioned manifest, SHA-256 checksums, and windows confined to single shards.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import mmap
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Self

import numpy as np

MANIFEST_FILE = "manifest.json"
FORMAT_VERSION = 1
TOKEN_DTYPE = "uint16"
TOKEN_BYTE_ORDER = "little"
TOKEN_BYTES_PER_ID = 2
SHARD_BOUNDARY_POLICY = "story"
REQUIRED_SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
MASK64 = (1 << 64) - 1
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
SPLITMIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
SPLITMIX_MULTIPLIER_2 = 0x94D049BB133111EB


class ShardError(ValueError):
    """Raised when a shard manifest, file, range, or sampling request is invalid."""


@dataclass(frozen=True)
class TokenizerIdentity:
    """Tokenizer artifact identity stored in the manifest."""

    path: str
    bytes: int
    sha256: str
    vocab_size: int
    special_tokens: dict[str, int]
    eos_token_id: int


@dataclass(frozen=True)
class EncodingDescriptor:
    """Binary encoding and packing policy stored in the manifest."""

    dtype: str
    byte_order: str
    bytes_per_token: int
    story_separator: str
    story_separator_id: int
    bos_inserted: bool
    cross_story_attention: bool
    shard_boundary: str
    shard_target_tokens: int
    windows_within_shard: bool


@dataclass(frozen=True)
class SourceIdentity:
    """Normalized JSONL source identity."""

    path: str
    bytes: int
    sha256: str
    records: int


@dataclass(frozen=True)
class ShardEntry:
    """One validated shard manifest entry."""

    index: int
    file: str
    tokens: int
    bytes: int
    sha256: str


@dataclass(frozen=True)
class SplitManifest:
    """Validated metadata for one split."""

    source: SourceIdentity
    token_count: int
    unknown_token_count: int
    shard_count: int
    shards: tuple[ShardEntry, ...]


@dataclass(frozen=True)
class ShardManifest:
    """Validated shard manifest."""

    format_version: int
    tool: str
    operation: str
    tokenizer: TokenizerIdentity
    encoding: EncodingDescriptor
    splits: dict[str, SplitManifest]

    @classmethod
    def from_file(cls, path: str | Path) -> ShardManifest:
        """Read, parse, and strictly validate a manifest JSON file."""
        resolved = Path(path)
        try:
            raw = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ShardError(f"invalid shard manifest {resolved}: {error}") from error
        return cls.from_dict(raw, str(resolved))

    @classmethod
    def from_dict(cls, raw: Any, context: str = "manifest") -> ShardManifest:
        """Validate a decoded manifest object."""
        _require_exact_keys(
            raw,
            (
                "format_version",
                "tool",
                "operation",
                "tokenizer",
                "encoding",
                "splits",
            ),
            context,
        )
        format_version = _require_int(
            raw["format_version"], f"{context}.format_version"
        )
        if format_version != FORMAT_VERSION:
            raise ShardError(
                f"{context}: unsupported format_version {format_version} "
                f"(expected {FORMAT_VERSION})"
            )
        tool = _require_str(raw["tool"], f"{context}.tool")
        if not tool.strip():
            raise ShardError(f"{context}: tool must not be empty")
        operation = _require_str(raw["operation"], f"{context}.operation")
        if operation != "shard":
            raise ShardError(
                f"{context}: unsupported operation {operation!r} (expected 'shard')"
            )
        tokenizer = _validate_tokenizer(raw["tokenizer"], f"{context}.tokenizer")
        encoding = _validate_encoding(raw["encoding"], tokenizer, f"{context}.encoding")
        splits_raw = raw["splits"]
        _require_exact_keys(splits_raw, ("train", "validation"), f"{context}.splits")
        seen_files: set[str] = set()
        splits = {
            name: _validate_split(
                splits_raw[name], f"{context}.splits.{name}", seen_files
            )
            for name in ("train", "validation")
        }
        return cls(
            format_version=format_version,
            tool=tool,
            operation=operation,
            tokenizer=tokenizer,
            encoding=encoding,
            splits=splits,
        )


@dataclass
class _MappedShard:
    entry: ShardEntry
    path: Path
    mapping: mmap.mmap
    file: BinaryIO


class ShardDataset:
    """Validated read-only memory-mapped access to a processed shard directory."""

    def __init__(
        self,
        directory: Path,
        manifest: ShardManifest,
        mapped: dict[str, tuple[_MappedShard, ...]],
    ) -> None:
        self._directory = directory
        self._manifest = manifest
        self._mapped = mapped
        self._closed = False

    @classmethod
    def open(
        cls, directory: str | Path, *, verify_integrity: bool = True
    ) -> ShardDataset:
        """Open and validate a processed artifact directory."""
        root = Path(directory)
        manifest = ShardManifest.from_file(root / MANIFEST_FILE)
        vocab_size = manifest.tokenizer.vocab_size
        mapped: dict[str, tuple[_MappedShard, ...]] = {}
        opened: list[_MappedShard] = []
        try:
            for split_name in ("train", "validation"):
                split = manifest.splits[split_name]
                shards: list[_MappedShard] = []
                for entry in split.shards:
                    path = root / entry.file
                    try:
                        stat = path.stat()
                    except OSError as error:
                        raise ShardError(
                            f"cannot stat shard {path}: {error}"
                        ) from error
                    if not path.is_file():
                        raise ShardError(f"shard path is not a regular file: {path}")
                    if stat.st_size != entry.bytes:
                        raise ShardError(
                            f"shard {path} size {stat.st_size} does not match "
                            f"manifest bytes {entry.bytes}"
                        )
                    file = path.open("rb")
                    try:
                        mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
                    except Exception:
                        file.close()
                        raise
                    if len(mapping) != entry.bytes:
                        mapping.close()
                        file.close()
                        raise ShardError(
                            f"mapped shard {path} size {len(mapping)} does not match "
                            f"manifest bytes {entry.bytes}"
                        )
                    if verify_integrity:
                        try:
                            _verify_shard_integrity(mapping, path, entry, vocab_size)
                        except Exception:
                            try:
                                mapping.close()
                            finally:
                                file.close()
                            raise
                    shard = _MappedShard(
                        entry=entry, path=path, mapping=mapping, file=file
                    )
                    opened.append(shard)
                    shards.append(shard)
                mapped[split_name] = tuple(shards)
        except Exception:
            for shard in opened:
                _close_mapped_shard(shard)
            raise
        return cls(root, manifest, mapped)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close all memory mappings and file handles."""
        if self._closed:
            return
        for shards in self._mapped.values():
            for shard in shards:
                _close_mapped_shard(shard)
        self._closed = True

    @property
    def directory(self) -> Path:
        """Processed artifact directory."""
        return self._directory

    @property
    def manifest(self) -> ShardManifest:
        """Validated manifest."""
        return self._manifest

    def _ensure_open(self) -> None:
        if self._closed:
            raise ShardError("shard dataset is closed")

    def _split_shards(self, split: str) -> tuple[_MappedShard, ...]:
        self._ensure_open()
        if split not in self._mapped:
            raise ShardError(
                f"unknown split {split!r} (expected 'train' or 'validation')"
            )
        return self._mapped[split]

    def split_manifest(self, split: str) -> SplitManifest:
        """Return validated metadata for a split."""
        self._ensure_open()
        if split not in self._manifest.splits:
            raise ShardError(
                f"unknown split {split!r} (expected 'train' or 'validation')"
            )
        return self._manifest.splits[split]

    def shard_count(self, split: str) -> int:
        """Number of shards in a split."""
        return len(self._split_shards(split))

    def token_count(self, split: str) -> int:
        """Total token count in a split."""
        return self.split_manifest(split).token_count

    def shard_tokens(self, split: str, shard_index: int) -> int:
        """Token count of one shard."""
        shards = self._split_shards(split)
        index = _require_index(shard_index, len(shards), split)
        return shards[index].entry.tokens

    def read_tokens(
        self, split: str, shard_index: int, start: int, length: int
    ) -> np.ndarray:
        """Read a validated contiguous token range as little-endian uint16 values."""
        shards = self._split_shards(split)
        index = _require_index(shard_index, len(shards), split)
        start_value = _require_non_negative_int(start, "start")
        length_value = _require_non_negative_int(length, "length")
        shard = shards[index]
        if start_value + length_value > shard.entry.tokens:
            raise ShardError(
                f"token range [{start_value}, {start_value}+{length_value}) "
                f"is out of bounds for split {split} shard {index} "
                f"({shard.entry.tokens} tokens)"
            )
        if length_value == 0:
            return np.empty(0, dtype="<u2")
        offset = start_value * TOKEN_BYTES_PER_ID
        view = np.frombuffer(
            shard.mapping,
            dtype="<u2",
            count=length_value,
            offset=offset,
        )
        tokens = np.array(view, dtype="<u2", copy=True)
        del view
        vocab_size = self._manifest.tokenizer.vocab_size
        if tokens.size:
            invalid = np.flatnonzero(tokens >= vocab_size)
            if invalid.size:
                position = int(invalid[0])
                raise ShardError(
                    f"invalid token id {int(tokens[position])} at token position "
                    f"{start_value + position} in shard {shard.path} "
                    f"(vocabulary size {vocab_size})"
                )
        return tokens

    def window(
        self, split: str, shard_index: int, start: int, context_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read one `T + 1` window and return shifted `(inputs, targets)` arrays."""
        shards = self._split_shards(split)
        index = _require_index(shard_index, len(shards), split)
        context = _require_positive_int(context_length, "context_length")
        start_value = _require_non_negative_int(start, "start")
        shard = shards[index]
        if start_value + context + 1 > shard.entry.tokens:
            raise ShardError(
                f"window start {start_value} with context length {context} "
                f"is out of bounds for split {split} shard {index} "
                f"({shard.entry.tokens} tokens)"
            )
        tokens = self.read_tokens(split, index, start_value, context + 1)
        return tokens[:context].copy(), tokens[1:].copy()

    def batch(
        self,
        split: str,
        windows: Iterable[tuple[int, int]],
        context_length: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load explicit windows into row-major `(B, T)` input/target arrays."""
        context = _require_positive_int(context_length, "context_length")
        window_list = list(windows)
        if not window_list:
            raise ShardError("batch must contain at least one window")
        checked: list[tuple[int, int]] = []
        for position, window in enumerate(window_list):
            if not isinstance(window, (tuple, list)) or len(window) != 2:
                raise ShardError(
                    f"window {position} must be a (shard_index, start) pair"
                )
            shard_index = _require_non_negative_int(
                window[0], f"window {position} shard"
            )
            start = _require_non_negative_int(window[1], f"window {position} start")
            checked.append((shard_index, start))
        inputs = np.empty((len(checked), context), dtype="<u2")
        targets = np.empty((len(checked), context), dtype="<u2")
        for row, (shard_index, start) in enumerate(checked):
            x, y = self.window(split, shard_index, start, context)
            inputs[row] = x
            targets[row] = y
        return inputs, targets

    def fixed_windows(self, split: str, context_length: int) -> list[tuple[int, int]]:
        """Build the deterministic fixed evaluation windows for a split."""
        shards = self._split_shards(split)
        context = _require_positive_int(context_length, "context_length")
        windows: list[tuple[int, int]] = []
        for shard_index, shard in enumerate(shards):
            tokens = shard.entry.tokens
            if tokens > context:
                for start in range(0, tokens - context, context):
                    windows.append((shard_index, start))
        if not windows:
            raise ShardError(
                f"no eligible windows in split {split} for context length {context}"
            )
        return windows


class TrainingSampler:
    """Deterministic SplitMix64-based sampler matching the Rust implementation."""

    def __init__(
        self,
        dataset: ShardDataset,
        split: str,
        context_length: int,
        seed: int,
    ) -> None:
        self._dataset = dataset
        self._split = split
        self._context_length = _require_positive_int(context_length, "context_length")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
            or seed > MASK64
        ):
            raise ShardError(f"seed must be an unsigned 64-bit integer, got {seed!r}")
        self._seed = seed
        split_manifest = dataset.split_manifest(split)
        self._shard_tokens = [entry.tokens for entry in split_manifest.shards]
        self._window_counts = [
            max(0, tokens - self._context_length) for tokens in self._shard_tokens
        ]
        self._cumulative: list[int] = []
        total = 0
        for count in self._window_counts:
            total += count
            self._cumulative.append(total)
        if total == 0:
            raise ShardError(
                f"no eligible windows in split {split} "
                f"for context length {self._context_length}"
            )
        self._total_windows = total
        self._state = seed

    @property
    def seed(self) -> int:
        """Seed used to initialize the generator."""
        return self._seed

    @property
    def context_length(self) -> int:
        """Context length `T` for sampled windows."""
        return self._context_length

    @property
    def total_windows(self) -> int:
        """Total number of eligible training windows across the split."""
        return self._total_windows

    def _next_u64(self) -> int:
        self._state = (self._state + SPLITMIX_INCREMENT) & MASK64
        value = self._state
        value = ((value ^ (value >> 30)) * SPLITMIX_MULTIPLIER_1) & MASK64
        value = ((value ^ (value >> 27)) * SPLITMIX_MULTIPLIER_2) & MASK64
        return (value ^ (value >> 31)) & MASK64

    def _uniform_below(self, bound: int) -> int:
        if bound <= 0:
            raise ShardError("sampling bound must be positive")
        threshold = ((1 << 64) % bound) if bound > 1 else 0
        while True:
            value = self._next_u64()
            if value >= threshold:
                return value % bound

    def next_window(self) -> tuple[int, int]:
        """Draw the next deterministic `(shard_index, start)` training window."""
        target = self._uniform_below(self._total_windows)
        shard_index = bisect.bisect_right(self._cumulative, target)
        start = self._uniform_below(self._window_counts[shard_index])
        return shard_index, start

    def next_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw and load a deterministic batch of shape `(B, T)`."""
        size = _require_positive_int(batch_size, "batch_size")
        windows = [self.next_window() for _ in range(size)]
        return self._dataset.batch(self._split, windows, self._context_length)


def _require_exact_keys(value: Any, keys: Iterable[str], context: str) -> None:
    if not isinstance(value, dict):
        raise ShardError(f"{context}: expected a JSON object")
    expected = set(keys)
    actual = set(value.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ShardError(
            f"{context}: invalid keys (missing {missing}, unknown {unknown})"
        )


def _require_str(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ShardError(f"{context}: expected a string")
    return value


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise ShardError(f"{context}: expected a boolean")
    return value


def _require_int(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ShardError(f"{context}: expected an integer")
    if value < 0:
        raise ShardError(f"{context}: must be non-negative")
    if value > MASK64:
        raise ShardError(f"{context}: exceeds unsigned 64-bit range")
    return value


def _require_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ShardError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ShardError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_list(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ShardError(f"{context}: expected a JSON array")
    return value


def _require_sha256(value: Any, context: str) -> str:
    digest = _require_str(value, context)
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ShardError(
            f"{context}: expected 64 lowercase hexadecimal characters, got {digest!r}"
        )
    return digest


def _safe_shard_filename(name: str) -> bool:
    return (
        bool(name)
        and not name.startswith(".")
        and "/" not in name
        and "\\" not in name
        and all(ch.isascii() and (ch.isalnum() or ch in "-_.") for ch in name)
    )


def _validate_tokenizer(raw: Any, context: str) -> TokenizerIdentity:
    _require_exact_keys(
        raw,
        ("path", "bytes", "sha256", "vocab_size", "special_tokens", "eos_token_id"),
        context,
    )
    path = _require_str(raw["path"], f"{context}.path")
    if not path:
        raise ShardError(f"{context}.path must not be empty")
    size = _require_int(raw["bytes"], f"{context}.bytes")
    if size == 0:
        raise ShardError(f"{context}.bytes must be positive")
    sha256 = _require_sha256(raw["sha256"], f"{context}.sha256")
    vocab_size = _require_int(raw["vocab_size"], f"{context}.vocab_size")
    if vocab_size == 0 or vocab_size > 65536:
        raise ShardError(
            f"{context}.vocab_size {vocab_size} is outside uint16 range 1..=65536"
        )
    specials_raw = raw["special_tokens"]
    if not isinstance(specials_raw, dict):
        raise ShardError(f"{context}.special_tokens: expected a JSON object")
    special_tokens: dict[str, int] = {}
    for name, token_id in specials_raw.items():
        if not isinstance(name, str):
            raise ShardError(f"{context}.special_tokens keys must be strings")
        checked = _require_int(token_id, f"{context}.special_tokens.{name}")
        if checked >= vocab_size:
            raise ShardError(
                f"{context}.special_tokens.{name} id {checked} is outside "
                f"vocab_size {vocab_size}"
            )
        special_tokens[name] = checked
    for required in REQUIRED_SPECIAL_TOKENS:
        if required not in special_tokens:
            raise ShardError(f"{context}: missing required special token {required}")
    if len(set(special_tokens.values())) != len(special_tokens):
        raise ShardError(f"{context}: special token IDs must be unique")
    eos_token_id = _require_int(raw["eos_token_id"], f"{context}.eos_token_id")
    if eos_token_id != special_tokens["<eos>"]:
        raise ShardError(
            f"{context}.eos_token_id {eos_token_id} does not match "
            f"special_tokens[<eos>] {special_tokens['<eos>']}"
        )
    return TokenizerIdentity(
        path=path,
        bytes=size,
        sha256=sha256,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        eos_token_id=eos_token_id,
    )


def _validate_encoding(
    raw: Any, tokenizer: TokenizerIdentity, context: str
) -> EncodingDescriptor:
    _require_exact_keys(
        raw,
        (
            "dtype",
            "byte_order",
            "bytes_per_token",
            "story_separator",
            "story_separator_id",
            "bos_inserted",
            "cross_story_attention",
            "shard_boundary",
            "shard_target_tokens",
            "windows_within_shard",
        ),
        context,
    )
    dtype = _require_str(raw["dtype"], f"{context}.dtype")
    byte_order = _require_str(raw["byte_order"], f"{context}.byte_order")
    if dtype != TOKEN_DTYPE:
        raise ShardError(f"{context}.dtype {dtype!r} must be {TOKEN_DTYPE!r}")
    if byte_order != TOKEN_BYTE_ORDER:
        raise ShardError(
            f"{context}.byte_order {byte_order!r} must be {TOKEN_BYTE_ORDER!r}"
        )
    bytes_per_token = _require_int(raw["bytes_per_token"], f"{context}.bytes_per_token")
    if bytes_per_token != TOKEN_BYTES_PER_ID:
        raise ShardError(
            f"{context}.bytes_per_token {bytes_per_token} must equal "
            f"{TOKEN_BYTES_PER_ID}"
        )
    story_separator = _require_str(raw["story_separator"], f"{context}.story_separator")
    if story_separator != "<eos>":
        raise ShardError(
            f"{context}.story_separator {story_separator!r} must be '<eos>'"
        )
    story_separator_id = _require_int(
        raw["story_separator_id"], f"{context}.story_separator_id"
    )
    if story_separator_id != tokenizer.eos_token_id:
        raise ShardError(
            f"{context}.story_separator_id {story_separator_id} does not match "
            f"tokenizer eos_token_id {tokenizer.eos_token_id}"
        )
    bos_inserted = _require_bool(raw["bos_inserted"], f"{context}.bos_inserted")
    if bos_inserted and "<bos>" not in tokenizer.special_tokens:
        raise ShardError(f"{context}: bos_inserted is true but tokenizer lacks <bos>")
    cross_story_attention = _require_bool(
        raw["cross_story_attention"], f"{context}.cross_story_attention"
    )
    if not cross_story_attention:
        raise ShardError(
            f"{context}: format version 1 requires cross_story_attention = true"
        )
    shard_boundary = _require_str(raw["shard_boundary"], f"{context}.shard_boundary")
    if shard_boundary != SHARD_BOUNDARY_POLICY:
        raise ShardError(
            f"{context}.shard_boundary {shard_boundary!r} must be "
            f"{SHARD_BOUNDARY_POLICY!r}"
        )
    shard_target_tokens = _require_int(
        raw["shard_target_tokens"], f"{context}.shard_target_tokens"
    )
    if shard_target_tokens == 0:
        raise ShardError(f"{context}.shard_target_tokens must be positive")
    windows_within_shard = _require_bool(
        raw["windows_within_shard"], f"{context}.windows_within_shard"
    )
    if not windows_within_shard:
        raise ShardError(
            f"{context}: format version 1 requires windows_within_shard = true"
        )
    return EncodingDescriptor(
        dtype=dtype,
        byte_order=byte_order,
        bytes_per_token=bytes_per_token,
        story_separator=story_separator,
        story_separator_id=story_separator_id,
        bos_inserted=bos_inserted,
        cross_story_attention=cross_story_attention,
        shard_boundary=shard_boundary,
        shard_target_tokens=shard_target_tokens,
        windows_within_shard=windows_within_shard,
    )


def _validate_split(raw: Any, context: str, seen_files: set[str]) -> SplitManifest:
    _require_exact_keys(
        raw,
        (
            "source",
            "token_count",
            "unknown_token_count",
            "shard_count",
            "shards",
        ),
        context,
    )
    source_raw = raw["source"]
    _require_exact_keys(
        source_raw, ("path", "bytes", "sha256", "records"), f"{context}.source"
    )
    source_path = _require_str(source_raw["path"], f"{context}.source.path")
    if not source_path:
        raise ShardError(f"{context}.source.path must not be empty")
    source_bytes = _require_int(source_raw["bytes"], f"{context}.source.bytes")
    if source_bytes == 0:
        raise ShardError(f"{context}.source.bytes must be positive")
    source_sha256 = _require_sha256(source_raw["sha256"], f"{context}.source.sha256")
    source_records = _require_int(source_raw["records"], f"{context}.source.records")
    if source_records == 0:
        raise ShardError(f"{context}.source.records must be positive")
    token_count = _require_int(raw["token_count"], f"{context}.token_count")
    if token_count == 0:
        raise ShardError(f"{context}.token_count must be positive")
    unknown_token_count = _require_int(
        raw["unknown_token_count"], f"{context}.unknown_token_count"
    )
    if unknown_token_count > token_count:
        raise ShardError(
            f"{context}.unknown_token_count {unknown_token_count} exceeds "
            f"token_count {token_count}"
        )
    shard_count = _require_int(raw["shard_count"], f"{context}.shard_count")
    shards_raw = _require_list(raw["shards"], f"{context}.shards")
    if shard_count != len(shards_raw):
        raise ShardError(
            f"{context}.shard_count {shard_count} does not match "
            f"{len(shards_raw)} shard entries"
        )
    if not shards_raw:
        raise ShardError(f"{context}: split must contain at least one shard")
    shards: list[ShardEntry] = []
    total_tokens = 0
    for position, item in enumerate(shards_raw):
        item_context = f"{context}.shards[{position}]"
        _require_exact_keys(
            item, ("index", "file", "tokens", "bytes", "sha256"), item_context
        )
        index = _require_int(item["index"], f"{item_context}.index")
        if index != position:
            raise ShardError(
                f"{item_context}.index {index} does not match position {position}"
            )
        file_name = _require_str(item["file"], f"{item_context}.file")
        if not _safe_shard_filename(file_name):
            raise ShardError(f"{item_context}: unsafe shard file name {file_name!r}")
        if file_name in seen_files:
            raise ShardError(f"duplicate shard file name {file_name!r}")
        seen_files.add(file_name)
        tokens = _require_int(item["tokens"], f"{item_context}.tokens")
        if tokens == 0:
            raise ShardError(f"{item_context}.tokens must be positive")
        size = _require_int(item["bytes"], f"{item_context}.bytes")
        if size != tokens * TOKEN_BYTES_PER_ID:
            raise ShardError(
                f"{item_context}.bytes {size} does not equal tokens {tokens} * "
                f"{TOKEN_BYTES_PER_ID}"
            )
        digest = _require_sha256(item["sha256"], f"{item_context}.sha256")
        total_tokens += tokens
        shards.append(
            ShardEntry(
                index=index,
                file=file_name,
                tokens=tokens,
                bytes=size,
                sha256=digest,
            )
        )
    if total_tokens != token_count:
        raise ShardError(
            f"{context}.token_count {token_count} does not match shard sum "
            f"{total_tokens}"
        )
    return SplitManifest(
        source=SourceIdentity(
            path=source_path,
            bytes=source_bytes,
            sha256=source_sha256,
            records=source_records,
        ),
        token_count=token_count,
        unknown_token_count=unknown_token_count,
        shard_count=shard_count,
        shards=tuple(shards),
    )


def _close_mapped_shard(shard: _MappedShard) -> None:
    try:
        try:
            shard.mapping.close()
        except (BufferError, OSError, ValueError):
            pass
    finally:
        shard.file.close()


def _verify_shard_integrity(
    mapping: mmap.mmap, path: Path, entry: ShardEntry, vocab_size: int
) -> None:
    digest = hashlib.sha256(mapping).hexdigest()
    if digest != entry.sha256:
        raise ShardError(
            f"checksum mismatch for shard {path}: manifest {entry.sha256}, "
            f"actual {digest}"
        )
    if vocab_size >= 65536:
        return
    tokens = np.frombuffer(mapping, dtype="<u2")
    try:
        if tokens.size != entry.tokens:
            raise ShardError(
                f"shard {path} token count {tokens.size} does not match manifest "
                f"{entry.tokens}"
            )
        invalid = np.flatnonzero(tokens >= vocab_size)
        if invalid.size:
            position = int(invalid[0])
            raise ShardError(
                f"invalid token id {int(tokens[position])} at token position "
                f"{position} in shard {path} (vocabulary size {vocab_size})"
            )
    finally:
        del tokens


def _require_index(value: Any, count: int, split: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ShardError(f"shard index must be a non-negative integer, got {value!r}")
    if value >= count:
        raise ShardError(
            f"shard index {value} is out of range for split {split} ({count} shards)"
        )
    return value
