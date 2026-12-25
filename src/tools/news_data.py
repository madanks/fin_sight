"""Recent news headlines for a stock or ETF, from Yahoo Finance (through yfinance).

Headlines are text written by other people, so they are treated as untrusted data:

- every field is cleaned (HTML removed, control characters dropped, length capped) and only
  an ``https`` link is kept;
- a headline whose text reads like an instruction to an AI ("ignore previous instructions...")
  is dropped before the model can see it (the same input rules the app applies to questions);
- nothing is cached. News changes through the day and the lookup has no daily limit, so every
  question reads the feed again.

Logs hold the ticker, counts and timings, never a headline.
"""

from __future__ import annotations

import html
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from src.core.config import Settings
from src.core.guardrails import check_input
from src.utils.logging import get_logger
from src.utils.validation import clean_ticker

log = get_logger(__name__)

SOURCE_NAME = "Yahoo Finance news"
MAX_TITLE_CHARS = 200
MAX_SUMMARY_CHARS = 300
MAX_PUBLISHER_CHARS = 60
MAX_URL_CHARS = 500
_TAG = re.compile(r"<[^>]*>")


class NewsError(Exception):
    """The news source could not be read (network, a change on their side...)."""


@dataclass(frozen=True)
class Headline:
    title: str
    publisher: str
    published: str  # "2026-12-24 18:24 UTC", or "" when the source gave no usable time
    summary: str
    url: str  # "" when the source gave no https link


def _clean(value: Any, limit: int) -> str:
    """Plain, single-line, length-capped text from whatever the source sent."""
    if not isinstance(value, str):
        return ""
    text = html.unescape(_TAG.sub(" ", value))
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch if unicodedata.category(ch)[0] != "C" else " " for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _link(content: dict) -> str:
    for key in ("canonicalUrl", "clickThroughUrl"):
        node = content.get(key)
        url = node.get("url") if isinstance(node, dict) else None
        if isinstance(url, str) and url.startswith("https://") and len(url) <= MAX_URL_CHARS:
            if not any(ch.isspace() or unicodedata.category(ch)[0] == "C" for ch in url):
                return url
    return ""


def _when(content: dict) -> tuple[datetime | None, str]:
    raw = content.get("pubDate") or content.get("displayTime")
    try:
        moment = datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None, ""
    return moment, moment.strftime("%Y-%m-%d %H:%M UTC")


class YFinanceNews:
    """The raw feed. ``ticker_factory`` lets tests pass a fake in place of yfinance."""

    def __init__(self, ticker_factory: Callable[[str], Any] | None = None):
        self._factory = ticker_factory

    def fetch(self, symbol: str) -> list[dict]:
        try:
            if self._factory is not None:
                ticker = self._factory(symbol)
            else:
                import yfinance  # imported here so the app starts even if it is missing

                ticker = yfinance.Ticker(symbol)
            items = ticker.news
        except Exception as exc:  # yfinance raises many kinds of errors
            raise NewsError(f"news lookup failed: {type(exc).__name__}") from None
        if not isinstance(items, list):
            raise NewsError("news lookup returned an unexpected shape")
        return items


class NewsFeed:
    """Cleaned, screened, newest-first headlines for one ticker."""

    def __init__(self, settings: Settings, provider: YFinanceNews | None = None):
        self._max_items = settings.news.max_items
        self._provider = provider or YFinanceNews()

    def headlines(self, symbol: object) -> list[Headline]:
        """Up to ``news.max_items`` headlines, newest first. Raises ``ValidationError`` for a bad
        ticker and ``NewsError`` if the source cannot be read; an unknown ticker gives []."""
        ticker = clean_ticker(symbol)
        start = time.perf_counter()
        raw = self._provider.fetch(ticker)
        kept: list[tuple[datetime, Headline]] = []
        dropped_injection = skipped = 0
        for item in raw:
            content = item.get("content") if isinstance(item, dict) else None
            if not isinstance(content, dict):
                skipped += 1
                continue
            title = _clean(content.get("title"), MAX_TITLE_CHARS)
            if not title:
                skipped += 1
                continue
            summary = _clean(content.get("summary") or content.get("description"),
                             MAX_SUMMARY_CHARS)
            verdict = check_input(f"{title} {summary}")
            if verdict is not None and verdict.rule == "injection":
                dropped_injection += 1
                continue
            provider = content.get("provider")
            publisher = _clean(
                provider.get("displayName") if isinstance(provider, dict) else None,
                MAX_PUBLISHER_CHARS,
            ) or "Unknown publisher"
            moment, published = _when(content)
            kept.append((
                moment or datetime.min.replace(tzinfo=UTC),
                Headline(title, publisher, published, summary, _link(content)),
            ))
        kept.sort(key=lambda pair: pair[0], reverse=True)
        result = [h for _, h in kept[: self._max_items]]
        log.info(
            "news fetched symbol=%s raw=%d kept=%d skipped=%d dropped_injection=%d "
            "duration_ms=%d", ticker, len(raw), len(result), skipped, dropped_injection,
            int((time.perf_counter() - start) * 1000),
        )
        if dropped_injection:
            log.warning("news headlines dropped as instructions count=%d", dropped_injection)
        return result
