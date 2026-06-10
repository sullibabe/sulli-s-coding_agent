from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol


class Tokenizer(Protocol):
    """Minimal tokenizer protocol used by context budgeting."""

    def count_text(self, text: str) -> int:
        ...

    def count_message(self, message: dict[str, Any]) -> int:
        ...

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        ...


@dataclass(slots=True)
class RegexTokenizer:
    """Tokenizer fallback that does not require external packages.

    It is not model-perfect, but it is a real tokenization pass instead of raw
    character division: contiguous English words, numbers, punctuation, and CJK
    characters are counted as separate units. This keeps context control stable
    even when optional model-specific tokenizers are unavailable.
    """

    message_overhead_tokens: int = 8

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        tokens = re.findall(r"[\u4e00-\u9fff]|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[^\s]", text)
        return max(1, len(tokens))

    def count_message(self, message: dict[str, Any]) -> int:
        total = self.message_overhead_tokens
        for value in message.values():
            if value is None:
                continue
            if isinstance(value, str):
                total += self.count_text(value)
            else:
                total += self.count_text(json.dumps(value, ensure_ascii=False, default=str))
        return total

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        return sum(self.count_message(message) for message in messages)


class TiktokenTokenizer:
    """Optional tiktoken-backed tokenizer.

    Qwen does not use OpenAI's tokenizer exactly, so this class is only used
    when users explicitly install tiktoken and want a package-backed tokenizer.
    The RegexTokenizer remains the default portable option for this project.
    """

    def __init__(self, *, encoding_name: str = "cl100k_base", message_overhead_tokens: int = 8) -> None:
        import tiktoken  # type: ignore[import-not-found]

        self.encoding = tiktoken.get_encoding(encoding_name)
        self.message_overhead_tokens = message_overhead_tokens

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(self.encoding.encode(text)))

    def count_message(self, message: dict[str, Any]) -> int:
        total = self.message_overhead_tokens
        for value in message.values():
            if value is None:
                continue
            if isinstance(value, str):
                total += self.count_text(value)
            else:
                total += self.count_text(json.dumps(value, ensure_ascii=False, default=str))
        return total

    def count_messages(self, messages: list[dict[str, Any]]) -> int:
        return sum(self.count_message(message) for message in messages)


def default_tokenizer() -> Tokenizer:
    """Return the best available tokenizer without adding a hard dependency."""

    try:
        return TiktokenTokenizer()
    except Exception:
        return RegexTokenizer()
