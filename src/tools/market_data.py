"""Quotes and price history that survive rate limits and outages.

Order of attempts for every request:
1. a fresh cache entry (no provider is called);
2. each provider in turn (Alpha Vantage only while its daily budget lasts);
3. an old cache entry, clearly marked as out of date;
4. otherwise a clear, user-safe error.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from src.core.config import ConfigError, Settings, get_settings
from src.tools.budget import BudgetStatus, CallBudget
from src.tools.cache import Cache, CacheEntry
from src.tools.market_providers import (
    AlphaVantageProvider,
    Provider,
    SymbolNotFound,
    YFinanceProvider,
)
from src.tools.market_types import PERIODS, History, MarketDataError, Quote, source_name
from src.utils.logging import call_context, get_logger
from src.utils.validation import clean_ticker

log = get_logger(__name__)

HISTORY_TTL_SECONDS = 6 * 3600  # daily bars only change once a day
# A saved answer that came from the backup (short history, a daily call spent) is checked
# against the free primary again after this long, so one outage does not pin the short data.
BACKUP_RECHECK_SECONDS = 600
_NOT_FOUND_MESSAGE = "No market data found for {symbol}. Check that the symbol is correct."
_GIVE_UP_MESSAGE = (
    "Couldn't get market data for {symbol} right now. Check the symbol, or try again in a bit."
)


class MarketData:
    def __init__(
        self,
        providers: Sequence[Provider],
        cache: Cache,
        budget: CallBudget | None = None,
        history_ttl_seconds: float = HISTORY_TTL_SECONDS,
    ):
        self._providers = list(providers)
        self._cache = cache
        self._budget = budget
        self._history_ttl = history_ttl_seconds

    def budget_status(self) -> BudgetStatus | None:
        return self._budget.status() if self._budget else None

    def get_quote(self, symbol: object, allow_backup: bool = True) -> Quote:
        """Latest price for a ticker. Raises ValidationError or MarketDataError.

        ``allow_backup=False`` never calls a provider that spends the daily budget: used when
        many prices are needed at once (a whole portfolio), so one outage cannot use the day's
        calls. Cached data (even old) is still served.
        """
        sym = clean_ticker(symbol)
        return self._get(
            sym,
            kind="quote",
            key=f"quote:{sym}",
            ttl=None,
            fetch=lambda p: p.quote(sym),
            restore=lambda core, meta: Quote(**core, **meta),
            allow_backup=allow_backup,
        )

    def get_history(self, symbol: object, period: str = "1Y") -> History:
        """Daily closing prices for 1M, 6M, 1Y or 5Y (5Y is weekly)."""
        sym = clean_ticker(symbol)
        period = str(period).upper()
        if period not in PERIODS:
            raise MarketDataError(f"Choose a period: {', '.join(PERIODS)}.")
        return self._get(
            sym,
            kind=f"history/{period}",
            key=f"history:{sym}:{period}",
            ttl=self._history_ttl,
            fetch=lambda p: p.history(sym, period),
            restore=lambda core, meta: History.from_core(core, **meta),
        )

    def _get(
        self,
        symbol: str,
        kind: str,
        key: str,
        ttl: float | None,
        fetch: Callable[[Provider], Any],
        restore: Callable[..., Any],
        allow_backup: bool = True,
    ) -> Any:
        with call_context():
            start = time.perf_counter()
            log.debug("market request kind=%s symbol=%s", kind, symbol)
            fresh = self._cache.get_fresh(key, ttl)
            if fresh:
                source = fresh.value["source"]
                if self._should_recheck_primary(source, fresh.age_seconds):
                    renewed = self._recheck_primary(symbol, kind, key, fetch, start)
                    if renewed is not None:
                        return renewed
                self._log_served(kind, symbol, source, "cache", fresh.age_seconds, start)
                return restore(fresh.value, _meta(fresh, cached=True, stale=False, notice=None))

            problems: list[str] = []
            not_found = False  # a provider said the symbol does not exist
            for provider in self._providers:
                name = source_name(provider.name)
                if not provider.available:
                    log.debug("provider skipped name=%s reason=not_configured", provider.name)
                    continue  # e.g. no API key configured
                if provider.uses_budget and not allow_backup:
                    log.info(
                        "provider skipped name=%s reason=backup_not_allowed symbol=%s",
                        provider.name, symbol,
                    )
                    continue
                if not_found and provider.uses_budget:
                    # Don't spend a scarce daily call on a symbol that looks mistyped.
                    log.info(
                        "provider skipped name=%s reason=symbol_not_found symbol=%s",
                        provider.name, symbol,
                    )
                    continue
                if provider.uses_budget and self._budget and not self._budget.try_reserve():
                    log.warning(
                        "provider skipped name=%s reason=daily_limit symbol=%s",
                        provider.name, symbol,
                    )
                    problems.append(f"{name}'s daily limit is used up.")
                    continue
                call_start = time.perf_counter()
                try:
                    result = fetch(provider)
                except Exception as exc:
                    not_found = not_found or isinstance(exc, SymbolNotFound)
                    log.warning(
                        "provider failed name=%s kind=%s symbol=%s duration_ms=%d error=%s",
                        provider.name, kind, symbol, _ms(call_start), _describe(exc),
                    )
                    problems.append(f"{name} was unavailable.")
                    continue
                log.debug(
                    "provider ok name=%s kind=%s symbol=%s duration_ms=%d",
                    provider.name, kind, symbol, _ms(call_start),
                )
                entry = self._cache.set(key, result.core())
                note = " ".join(problems + ([f"Used {name} instead."] if problems else []))
                self._log_served(
                    kind, symbol, provider.name, "live", 0, start, fallback=bool(problems)
                )
                return replace(result, fetched_at=entry.fetched_at, notice=note or None)

            stale = self._cache.get_stale(key)
            if stale:
                note = " ".join(problems + ["Showing the last saved data."])
                log.warning(
                    "serving stale data kind=%s symbol=%s age_s=%d problems=%d",
                    kind, symbol, stale.age_seconds, len(problems),
                )
                return restore(stale.value, _meta(stale, cached=True, stale=True, notice=note))
            log.error(
                "market data unavailable kind=%s symbol=%s problems=%d not_found=%s "
                "duration_ms=%d",
                kind, symbol, len(problems), not_found, _ms(start),
            )
            message = _NOT_FOUND_MESSAGE if not_found else _GIVE_UP_MESSAGE
            raise MarketDataError(message.format(symbol=symbol))

    def _should_recheck_primary(self, source: str, age_seconds: float) -> bool:
        primary = self._providers[0] if self._providers else None
        return (
            primary is not None
            and primary.available
            and not primary.uses_budget  # only the free provider: never spend a daily call here
            and source != primary.name
            and age_seconds >= BACKUP_RECHECK_SECONDS
        )

    def _recheck_primary(self, symbol, kind, key, fetch, start):
        """Try the free primary again; return the fresh result, or None to keep the cache."""
        primary = self._providers[0]
        try:
            result = fetch(primary)
        except Exception as exc:
            log.info(
                "primary still failing name=%s kind=%s symbol=%s error=%s; keeping saved data",
                primary.name, kind, symbol, _describe(exc),
            )
            return None
        entry = self._cache.set(key, result.core())
        self._log_served(kind, symbol, primary.name, "live", 0, start)
        return replace(result, fetched_at=entry.fetched_at, notice=None)

    @staticmethod
    def _log_served(
        kind: str, symbol: str, source: str, origin: str, age_s: float, start: float,
        fallback: bool = False,
    ) -> None:
        log.info(
            "market served kind=%s symbol=%s source=%s origin=%s age_s=%d fallback=%s "
            "duration_ms=%d",
            kind, symbol, source, origin, age_s, fallback, _ms(start),
        )


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _meta(entry: CacheEntry, cached: bool, stale: bool, notice: str | None) -> dict:
    return {
        "fetched_at": entry.fetched_at,
        "age_seconds": entry.age_seconds,
        "cached": cached,
        "stale": stale,
        "notice": notice,
    }


def _describe(exc: Exception) -> str:
    """A log-safe description (provider errors can carry URLs with API keys)."""
    return str(exc) if exc.__class__.__name__ == "ProviderError" else type(exc).__name__


def build_market_data(
    settings: Settings | None = None, clock: Callable[[], float] = time.time
) -> MarketData:
    """The real thing: configured providers, on-disk cache and Alpha Vantage budget."""
    settings = settings or get_settings()
    makers: dict[str, Callable[[], Provider]] = {
        "yfinance": YFinanceProvider,
        "alpha_vantage": lambda: AlphaVantageProvider.from_settings(settings),
    }
    names = [settings.market.primary_provider, settings.market.backup_provider]
    providers = []
    for name in filter(None, names):
        if name not in makers:
            raise ConfigError(f"Unknown market data provider: {name}")
        providers.append(makers[name]())
    return MarketData(
        providers, Cache.from_settings(settings), CallBudget.alpha_vantage(settings)
    )
