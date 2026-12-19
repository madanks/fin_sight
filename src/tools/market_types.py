"""Data returned by the market tools: quotes and price history.

Each result says where the data came from and how old it is, so the UI can
show "as of 14:02 UTC · cached" and never pass old prices off as live ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

PERIODS = ("1M", "6M", "1Y", "5Y")

SOURCE_NAMES = {"yfinance": "Yahoo Finance", "alpha_vantage": "Alpha Vantage"}


class MarketDataError(Exception):
    """No market data could be produced. The message is safe to show the user."""


def source_name(source: str) -> str:
    return SOURCE_NAMES.get(source, source)


def _age_text(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} min old"
    hours = minutes // 60
    if hours < 48:
        return f"{hours} h old"
    return f"{hours // 24} days old"


def data_label(fetched_at: float, age_seconds: float, cached: bool, stale: bool) -> str:
    """A short freshness note such as ``as of 14:02 UTC · cached``."""
    when = datetime.fromtimestamp(fetched_at, UTC).strftime("%H:%M UTC")
    if stale:
        return f"as of {when} · out of date ({_age_text(age_seconds)})"
    return f"as of {when} · {'cached' if cached else 'live'}"


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: float
    previous_close: float | None
    currency: str | None
    source: str
    # Filled in by MarketData, not by the providers:
    fetched_at: float = 0.0
    age_seconds: float = 0.0
    cached: bool = False
    stale: bool = False
    notice: str | None = None  # e.g. "Yahoo Finance was unavailable; used Alpha Vantage."

    @property
    def change(self) -> float | None:
        return None if self.previous_close is None else self.price - self.previous_close

    @property
    def change_percent(self) -> float | None:
        if self.previous_close in (None, 0):
            return None
        return (self.price - self.previous_close) / self.previous_close * 100

    @property
    def label(self) -> str:
        return data_label(self.fetched_at, self.age_seconds, self.cached, self.stale)

    def core(self) -> dict:
        """The part worth caching (JSON-friendly)."""
        return {
            "symbol": self.symbol,
            "price": self.price,
            "previous_close": self.previous_close,
            "currency": self.currency,
            "source": self.source,
        }


@dataclass(frozen=True)
class Bar:
    date: str  # YYYY-MM-DD
    close: float


@dataclass(frozen=True)
class History:
    symbol: str
    period: str
    bars: list[Bar] = field(default_factory=list)
    source: str = ""
    limited: bool = False  # True when the provider could not cover the whole period
    fetched_at: float = 0.0
    age_seconds: float = 0.0
    cached: bool = False
    stale: bool = False
    notice: str | None = None

    @property
    def change_percent(self) -> float | None:
        """Change from the first to the last close in the period."""
        if len(self.bars) < 2 or not self.bars[0].close:
            return None
        return (self.bars[-1].close - self.bars[0].close) / self.bars[0].close * 100

    @property
    def label(self) -> str:
        return data_label(self.fetched_at, self.age_seconds, self.cached, self.stale)

    def core(self) -> dict:
        return {
            "symbol": self.symbol,
            "period": self.period,
            "bars": [{"date": b.date, "close": b.close} for b in self.bars],
            "source": self.source,
            "limited": self.limited,
        }

    @classmethod
    def from_core(cls, core: dict, **meta) -> History:
        bars = [Bar(b["date"], b["close"]) for b in core["bars"]]
        return cls(**{**core, "bars": bars}, **meta)
