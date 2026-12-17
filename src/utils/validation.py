"""Input validation for user queries and ticker symbols."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DEFAULT_MAX_CHARS = 1000
_TICKER_RE = re.compile(r"^[A-Z]{1,5}([.\-][A-Z]{1,2})?$")


class ValidationError(ValueError):
    """Raised when user input is not acceptable. The message is user-safe."""


@dataclass(frozen=True)
class CleanQuery:
    text: str


def clean_query(raw: object, max_chars: int = DEFAULT_MAX_CHARS) -> CleanQuery:
    """Normalize and validate a chat message.

    Strips control characters and extra whitespace, then rejects empty or
    oversized input.
    """
    if not isinstance(raw, str):
        raise ValidationError("Please type your question as text.")
    text = unicodedata.normalize("NFKC", raw)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        raise ValidationError("Please enter a question.")
    if len(text) > max_chars:
        raise ValidationError(
            f"That message is too long. Please keep it under {max_chars} characters."
        )
    return CleanQuery(text)


def clean_ticker(raw: object) -> str:
    """Return an upper-case ticker symbol or raise ValidationError."""
    if not isinstance(raw, str):
        raise ValidationError("Enter a ticker symbol such as AAPL.")
    symbol = raw.strip().upper()
    if not _TICKER_RE.match(symbol):
        raise ValidationError("That doesn't look like a ticker symbol (for example AAPL or BRK.B).")
    return symbol
