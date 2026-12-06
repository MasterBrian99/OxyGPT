"""Load, validate, encode, and decode the shared tokenizer.json artifact in Python."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer

REQUIRED_SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")


class TokenizerArtifact:
    """Validated wrapper around a saved Hugging Face tokenizer artifact."""

    def __init__(self, tokenizer: Tokenizer, path: Path) -> None:
        self._tokenizer = tokenizer
        self.path = path
        special_tokens: dict[str, int] = {}
        for token in REQUIRED_SPECIAL_TOKENS:
            token_id = tokenizer.token_to_id(token)
            if token_id is None:
                raise ValueError(
                    f"tokenizer artifact {path} is missing required special token {token}"
                )
            special_tokens[token] = int(token_id)
        self._special_tokens = special_tokens
        self._vocab_size = int(tokenizer.get_vocab_size(with_added_tokens=True))

    @classmethod
    def from_file(cls, path: str | Path) -> TokenizerArtifact:
        """Load tokenizer.json and validate the project special-token contract."""
        resolved = Path(path)
        tokenizer = Tokenizer.from_file(str(resolved))
        return cls(tokenizer, resolved)

    @property
    def special_tokens(self) -> dict[str, int]:
        """Actual special-token name to ID mapping from the loaded artifact."""
        return dict(self._special_tokens)

    @property
    def unk_token_id(self) -> int:
        """Actual <unk> token ID from the loaded artifact."""
        return self._special_tokens["<unk>"]

    @property
    def vocabulary(self) -> dict[str, int]:
        """Complete token-string to ID mapping from the loaded artifact."""
        return {
            str(token): int(token_id)
            for token, token_id in self._tokenizer.get_vocab(
                with_added_tokens=True
            ).items()
        }

    @property
    def vocab_size(self) -> int:
        """Vocabulary size including added special tokens."""
        return self._vocab_size

    def token_to_id(self, token: str) -> int | None:
        """Look up a token ID by token string."""
        token_id = self._tokenizer.token_to_id(token)
        return None if token_id is None else int(token_id)

    def id_to_token(self, token_id: int) -> str | None:
        """Look up a token string by ID."""
        return self._tokenizer.id_to_token(int(token_id))

    def encode(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        """Encode text, optionally inserting the artifact's BOS/EOS IDs."""
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        ids = [int(token_id) for token_id in encoding.ids]
        if add_bos:
            ids.insert(0, self._special_tokens["<bos>"])
        if add_eos:
            ids.append(self._special_tokens["<eos>"])
        return ids

    def encode_detailed(
        self, text: str, *, add_bos: bool = False, add_eos: bool = False
    ) -> tuple[list[int], list[str]]:
        """Encode text and return both token IDs and token strings."""
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        ids = [int(token_id) for token_id in encoding.ids]
        tokens = [str(token) for token in encoding.tokens]
        if add_bos:
            ids.insert(0, self._special_tokens["<bos>"])
            tokens.insert(0, "<bos>")
        if add_eos:
            ids.append(self._special_tokens["<eos>"])
            tokens.append("<eos>")
        return ids, tokens

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        """Validate token IDs and decode them back to text."""
        checked_ids: list[int] = []
        for position, token_id in enumerate(ids):
            if (
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                or token_id > 0xFFFFFFFF
                or self._tokenizer.id_to_token(token_id) is None
            ):
                raise ValueError(
                    f"invalid token id {token_id} at position {position} "
                    f"(vocabulary size {self._vocab_size})"
                )
            checked_ids.append(token_id)
        return str(
            self._tokenizer.decode(
                checked_ids,
                skip_special_tokens=skip_special_tokens,
            )
        )
