"""Independent PyTorch reference for decoder generation and sampling.

Generation recomputes the current full context each step and stops at the
model context limit. Greedy decoding selects the highest raw logit with ties
resolved to the lowest token ID. Seeded decoding applies temperature, then an
optional top-k filter, then an optional top-p nucleus filter, and draws with a
SplitMix64 inverse-CDF stream in ascending token-ID order.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from .gpt import GPT
from .llama import Llama

MASK64 = (1 << 64) - 1
SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15
SPLITMIX_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
SPLITMIX_MULTIPLIER_2 = 0x94D049BB133111EB
TWO_POW_53 = 9007199254740992.0


class GenerationError(ValueError):
    """Raised when generation options, prompts, or logits are invalid."""


@dataclass(frozen=True)
class GenerateOptions:
    """Options controlling greedy or seeded autoregressive decoding."""

    max_new_tokens: int = 64
    seed: int | None = None
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    eos_token: int | None = None


@dataclass(frozen=True)
class Generation:
    """Generated token IDs plus the reason decoding stopped."""

    prompt_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    stop_reason: str

    @property
    def token_ids(self) -> tuple[int, ...]:
        """Prompt followed by generated IDs, including EOS when emitted."""
        return self.prompt_token_ids + self.generated_token_ids


class SplitMix64:
    """Deterministic SplitMix64 generator matching the Rust sampler contract."""

    def __init__(self, seed: int) -> None:
        if not _is_int(seed) or seed < 0 or seed > MASK64:
            raise GenerationError(
                f"seed must be an unsigned 64-bit integer, got {seed!r}"
            )
        self._state = int(seed)

    def next_u64(self) -> int:
        """Draw the next 64-bit value."""
        self._state = (self._state + SPLITMIX_INCREMENT) & MASK64
        value = self._state
        value = ((value ^ (value >> 30)) * SPLITMIX_MULTIPLIER_1) & MASK64
        value = ((value ^ (value >> 27)) * SPLITMIX_MULTIPLIER_2) & MASK64
        return (value ^ (value >> 31)) & MASK64


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_options(options: GenerateOptions) -> None:
    if not isinstance(options, GenerateOptions):
        raise GenerationError("options must be a GenerateOptions instance")
    if not _is_int(options.max_new_tokens) or options.max_new_tokens < 1:
        raise GenerationError(
            f"max_new_tokens must be an integer >= 1, got {options.max_new_tokens!r}"
        )
    if options.seed is not None and (
        not _is_int(options.seed) or not 0 <= options.seed <= MASK64
    ):
        raise GenerationError(
            f"seed must be an unsigned 64-bit integer, got {options.seed!r}"
        )
    temperature = options.temperature
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise GenerationError(
            f"temperature must be finite and positive, got {temperature!r}"
        )
    if options.top_k is not None and (not _is_int(options.top_k) or options.top_k < 1):
        raise GenerationError(f"top_k must be an integer >= 1, got {options.top_k!r}")
    if options.top_p is not None:
        top_p = options.top_p
        if (
            isinstance(top_p, bool)
            or not isinstance(top_p, (int, float))
            or not math.isfinite(float(top_p))
            or not 0.0 < float(top_p) <= 1.0
        ):
            raise GenerationError(f"top_p must be finite and in (0, 1], got {top_p!r}")
    if options.eos_token is not None and not _is_int(options.eos_token):
        raise GenerationError(
            f"eos_token must be an integer, got {options.eos_token!r}"
        )


def _validate_prompt(
    prompt_token_ids: Sequence[int], vocab_size: int, context: int
) -> list[int]:
    if isinstance(prompt_token_ids, (str, bytes, bytearray)) or not isinstance(
        prompt_token_ids, Sequence
    ):
        raise GenerationError("prompt_token_ids must be a sequence of token IDs")
    if len(prompt_token_ids) == 0:
        raise GenerationError("prompt must contain at least one token")
    if len(prompt_token_ids) > context:
        raise GenerationError(
            f"prompt length {len(prompt_token_ids)} exceeds model context {context}"
        )
    prompt: list[int] = []
    for position, token_id in enumerate(prompt_token_ids):
        if not _is_int(token_id) or token_id < 0 or token_id >= vocab_size:
            raise GenerationError(
                f"prompt token id {token_id!r} at position {position} "
                f"is outside vocabulary size {vocab_size}"
            )
        prompt.append(int(token_id))
    return prompt


def _greedy_token(logits: Sequence[float]) -> int:
    best_index = 0
    best_value = logits[0]
    for index in range(1, len(logits)):
        if logits[index] > best_value:
            best_value = logits[index]
            best_index = index
    return best_index


def _sample_token(
    logits: Sequence[float], options: GenerateOptions, rng: SplitMix64
) -> int:
    vocab_size = len(logits)
    temperature = float(options.temperature)
    scaled: list[float] = []
    for value in logits:
        scaled_value = float(value) / temperature
        if not math.isfinite(scaled_value):
            raise GenerationError(
                f"scaled logits overflow at temperature {temperature}"
            )
        scaled.append(scaled_value)
    max_scaled = max(scaled)
    exp_values = [math.exp(value - max_scaled) for value in scaled]

    top_p = None if options.top_p is None else float(options.top_p)
    needs_order = options.top_k is not None or (top_p is not None and top_p < 1.0)
    order = (
        sorted(range(vocab_size), key=lambda index: (-scaled[index], index))
        if needs_order
        else []
    )
    allowed = [True] * vocab_size
    if options.top_k is not None and options.top_k < vocab_size:
        kept = [False] * vocab_size
        for index in order[: options.top_k]:
            kept[index] = True
        allowed = kept
    if top_p is not None and top_p < 1.0:
        allowed_total = sum(
            exp_values[index] for index in range(vocab_size) if allowed[index]
        )
        threshold = top_p * allowed_total
        cumulative = 0.0
        kept = [False] * vocab_size
        for index in order:
            if not allowed[index]:
                continue
            kept[index] = True
            cumulative += exp_values[index]
            if cumulative >= threshold:
                break
        allowed = kept

    total = sum(exp_values[index] for index in range(vocab_size) if allowed[index])
    if not math.isfinite(total) or total <= 0.0:
        raise GenerationError("invalid sampling distribution")
    unit = (rng.next_u64() >> 11) * (1.0 / TWO_POW_53)
    target = unit * total
    cumulative = 0.0
    last_allowed: int | None = None
    for index in range(vocab_size):
        if not allowed[index]:
            continue
        last_allowed = index
        cumulative += exp_values[index]
        if cumulative > target:
            return index
    if last_allowed is None:
        raise GenerationError("sampling distribution has no selectable token")
    return last_allowed


@torch.no_grad()
def generate(
    model: GPT | Llama,
    prompt_token_ids: Sequence[int],
    options: GenerateOptions | None = None,
    *,
    on_token: Callable[[int], None] | None = None,
) -> Generation:
    """Autoregressively generate tokens with greedy or seeded sampling."""
    if options is None:
        options = GenerateOptions()
    _validate_options(options)
    cfg = model.cfg
    prompt = _validate_prompt(prompt_token_ids, cfg.vocab_size, cfg.context)
    if options.eos_token is not None and not (0 <= options.eos_token < cfg.vocab_size):
        raise GenerationError(
            f"eos token id {options.eos_token} is outside vocabulary size {cfg.vocab_size}"
        )

    rng = SplitMix64(options.seed) if options.seed is not None else None
    ids = list(prompt)
    target = min(options.max_new_tokens, cfg.context - len(prompt))
    generated: list[int] = []
    stop_reason = "context_limit"
    device = next(model.parameters()).device
    for _ in range(target):
        tensor = torch.tensor([ids], dtype=torch.long, device=device)
        logits = (
            model(tensor)[0, -1].detach().to(device="cpu", dtype=torch.float32).tolist()
        )
        if len(logits) != cfg.vocab_size or not all(
            math.isfinite(float(value)) for value in logits
        ):
            raise GenerationError("nonfinite model logits")
        next_id = (
            _greedy_token(logits)
            if rng is None
            else _sample_token(logits, options, rng)
        )
        ids.append(next_id)
        generated.append(next_id)
        if on_token is not None:
            on_token(next_id)
        if options.eos_token is not None and next_id == options.eos_token:
            stop_reason = "eos"
            break
        if len(generated) == options.max_new_tokens:
            stop_reason = "max_new_tokens"
    return Generation(
        prompt_token_ids=tuple(prompt),
        generated_token_ids=tuple(generated),
        stop_reason=stop_reason,
    )
