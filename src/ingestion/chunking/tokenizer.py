"""Tokenizer abstractions and wrappers for token-accurate chunking."""

from importlib.metadata import version
from typing import Protocol

import tiktoken

from src.ingestion.exceptions import TokenizerLoadError


class TokenCounter(Protocol):
    """Protocol for token counters used in recursive chunking."""

    @property
    def name(self) -> str:
        """Name or identifier of the tokenizer."""
        ...

    @property
    def revision(self) -> str | None:
        """Model commit revision hash, or None for heuristic tokenizers."""
        ...

    def count_tokens(self, text: str, add_special_tokens: bool = False) -> int:
        """Count the number of tokens in the given text."""
        ...

    def encode_ids(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode text to token ID sequence."""
        ...


class WhitespaceTokenCounter:
    """Fast whitespace-based token counter for offline testing and experiments."""

    @property
    def name(self) -> str:
        return "whitespace"

    @property
    def revision(self) -> str | None:
        return None

    def count_tokens(self, text: str, add_special_tokens: bool = False) -> int:
        words = text.split()
        count = len(words)
        return count + 2 if (add_special_tokens and count > 0) else count

    def encode_ids(self, text: str, add_special_tokens: bool = False) -> list[int]:
        words = text.split()
        count = len(words)
        if add_special_tokens and count > 0:
            return list(range(count + 2))
        return list(range(count))


class TiktokenTokenCounter:
    """Count all cl100k_base tokens, treating special-looking strings as text."""

    name = "cl100k_base"

    def __init__(self) -> None:
        try:
            self._encoding = tiktoken.get_encoding(self.name)
            self._revision = version("tiktoken")
        except Exception as exc:
            raise TokenizerLoadError("Failed to load cl100k_base tokenizer") from exc

    @property
    def revision(self) -> str:
        return self._revision

    def count_tokens(self, text: str, add_special_tokens: bool = False) -> int:
        return len(self.encode_ids(text, add_special_tokens=add_special_tokens))

    def encode_ids(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # cl100k_base adds no BOS/EOS tokens, including for legacy callers asking so.
        return self._encoding.encode_ordinary(text)
