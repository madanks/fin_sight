"""Market data providers: Yahoo Finance (yfinance) and Alpha Vantage.

Both return the same ``Quote`` and ``History`` types. They do no caching and
no rate limiting; ``MarketData`` does that around them.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any, Protocol

from src.core.config import Settings
from src.tools.market_types import Bar, History, Quote

_ALPHA_URL = "https://www.alphavantage.co/query"
_PERIOD_DAYS = {"1M": 31, "6M": 186, "1Y": 366, "5Y": 1830}


class ProviderError(Exception):
    """A provider could not give usable data (network, unknown symbol, rate limit...)."""


class SymbolNotFound(ProviderError):
    """The provider answered, but has no data for this symbol (a typo or a delisted ticker)."""


class Provider(Protocol):
    name: str
    uses_budget: bool  # True if each call counts against a daily limit

    @property
    def available(self) -> bool: ...

    def quote(self, symbol: str) -> Quote: ...

    def history(self, symbol: str, period: str) -> History: ...


def _number(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ProviderError(f"No {what} in the response.") from None
    if not math.isfinite(number) or number <= 0:
        raise ProviderError(f"No valid {what} in the response.")
    return number


def _optional_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


class YFinanceProvider:
    name = "yfinance"
    uses_budget = False
    available = True
    # period -> (yfinance period, interval). Five years of daily bars is a lot, so use weekly.
    _PERIODS = {
        "1M": ("1mo", "1d"),
        "6M": ("6mo", "1d"),
        "1Y": ("1y", "1d"),
        "5Y": ("5y", "1wk"),
    }

    def __init__(self, ticker_factory: Callable[[str], Any] | None = None):
        self._factory = ticker_factory

    def _ticker(self, symbol: str) -> Any:
        if self._factory is not None:
            return self._factory(symbol)
        import yfinance  # imported here so the app starts even if it is missing

        return yfinance.Ticker(symbol)

    def quote(self, symbol: str) -> Quote:
        try:
            info = self._ticker(symbol).fast_info
            price = _number(info["last_price"], "price")
            previous = _optional_number(info["previous_close"])
            currency = info["currency"] or None
        except SymbolNotFound:
            raise
        except (KeyError, ProviderError):
            # For an unknown symbol yfinance either has no price or fails to build its
            # trading-period info (a KeyError). Both mean "no such symbol".
            raise SymbolNotFound("yfinance has no data for this symbol.") from None
        except Exception as exc:  # yfinance raises many kinds of errors
            raise ProviderError(f"yfinance failed: {type(exc).__name__}") from None
        return Quote(symbol, price, previous, currency, self.name)

    def history(self, symbol: str, period: str) -> History:
        yf_period, interval = self._PERIODS[period]
        try:
            frame = self._ticker(symbol).history(period=yf_period, interval=interval)
            closes = frame["Close"].dropna()
        except Exception as exc:
            raise ProviderError(f"yfinance failed: {type(exc).__name__}") from None
        if closes.empty:
            raise SymbolNotFound("No price history returned.")
        bars = [Bar(ts.strftime("%Y-%m-%d"), float(c)) for ts, c in closes.items()]
        return History(symbol, period, bars, self.name)


def _fetch_json(url: str, timeout: float = 10.0) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (https)
            return json.load(response)
    except Exception:
        # The URL contains the API key, so never include it in an error message.
        raise ProviderError("Alpha Vantage request failed.") from None


class AlphaVantageProvider:
    """Backup provider. The free tier allows 25 calls a day and 100 daily bars."""

    name = "alpha_vantage"
    uses_budget = True

    def __init__(
        self,
        api_key: str | None,
        fetch_json: Callable[[str], dict] = _fetch_json,
        today: Callable[[], date] = date.today,
    ):
        self._key = api_key
        self._fetch = fetch_json
        self._today = today

    @classmethod
    def from_settings(cls, settings: Settings) -> AlphaVantageProvider:
        return cls(settings.secrets.alpha_vantage_api_key)

    @property
    def available(self) -> bool:
        return bool(self._key)

    def _call(self, **params: str) -> dict:
        url = f"{_ALPHA_URL}?{urllib.parse.urlencode({**params, 'apikey': self._key})}"
        data = self._fetch(url)
        if not isinstance(data, dict):
            raise ProviderError("Unexpected Alpha Vantage response.")
        if "Error Message" in data:
            raise SymbolNotFound("Alpha Vantage does not know this symbol.")
        if any(k in data for k in ("Note", "Information")):
            raise ProviderError("Alpha Vantage refused the request (rate limit).")
        return data

    def quote(self, symbol: str) -> Quote:
        raw = self._call(function="GLOBAL_QUOTE", symbol=symbol).get("Global Quote") or {}
        if not raw:  # an unknown symbol comes back as an empty quote
            raise SymbolNotFound("Alpha Vantage has no quote for this symbol.")
        price = _number(raw.get("05. price"), "price")
        previous = _optional_number(raw.get("08. previous close"))
        return Quote(symbol, price, previous, None, self.name)  # no currency in this response

    def history(self, symbol: str, period: str) -> History:
        data = self._call(function="TIME_SERIES_DAILY", symbol=symbol, outputsize="compact")
        series = data.get("Time Series (Daily)") or {}
        start = self._today() - timedelta(days=_PERIOD_DAYS[period])
        bars = [
            Bar(day, _number(values.get("4. close"), "close"))
            for day, values in sorted(series.items())
            if day >= start.isoformat()
        ]
        if not series:
            raise SymbolNotFound("Alpha Vantage has no history for this symbol.")
        if not bars:
            raise ProviderError("No price history returned for this period.")
        # "compact" holds only about 100 days, so longer periods may be cut short.
        earliest = date.fromisoformat(bars[0].date)
        limited = earliest > start + timedelta(days=10)
        return History(symbol, period, bars, self.name, limited=limited)
