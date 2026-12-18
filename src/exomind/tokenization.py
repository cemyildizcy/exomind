"""Deterministic token counting utilities (tiktoken cl100k_base + optional HF wrapper)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol, runtime_checkable

import tiktoken


@runtime_checkable
class TokenizerProtocol(Protocol):
    def count_tokens(self, text: str) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...

    def truncate(self, text: str, max_tokens: int) -> str: ...


@lru_cache(maxsize=8)
def _get_tiktoken_encoding(encoding_name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


class TiktokenCounter:
    """Exact deterministic token counter backed by tiktoken (default: cl100k_base)."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._enc = _get_tiktoken_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._enc.encode(text, disallowed_special=())

    def decode(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return self._enc.decode(token_ids)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encode(text))

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        ids = self.encode(text)
        if len(ids) <= max_tokens:
            return text
        return self.decode(ids[:max_tokens])


class HFTokenizerWrapper:
    """Optional HuggingFace AutoTokenizer wrapper conforming to TokenizerProtocol."""

    def __init__(self, model_name_or_tokenizer: str | Any) -> None:
        if isinstance(model_name_or_tokenizer, str):
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(model_name_or_tokenizer)
        else:
            self._tokenizer = model_name_or_tokenizer

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return str(self._tokenizer.decode(token_ids, skip_special_tokens=True))

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encode(text))

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        ids = self.encode(text)
        if len(ids) <= max_tokens:
            return text
        return self.decode(ids[:max_tokens])


def get_default_tokenizer(encoding_name: str = "cl100k_base") -> TiktokenCounter:
    return TiktokenCounter(encoding_name=encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    return TiktokenCounter(encoding_name=encoding_name).count_tokens(text)
