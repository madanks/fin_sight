"""A daily call budget for rate-limited data providers.

Alpha Vantage's free tier allows 25 calls a day. ``CallBudget`` counts the
calls made today (kept in SQLite, so a restart does not reset it) and refuses
once the limit is reached, so the app can fall back to cached data instead of
hitting the provider's limit and breaking.

A call is counted when it is *reserved*, before it is made, and it is not
refunded if the call then fails. That is the safe direction: the provider may
count failed calls too.

"Today" is the UTC date; the provider's own reset time is not documented
precisely, so treat the limit as a close guide rather than an exact meter.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from src.core.config import Settings, get_settings
from src.utils.logging import get_logger

log = get_logger(__name__)


def _utc_today() -> date:
    return datetime.now(UTC).date()


@dataclass(frozen=True)
class BudgetStatus:
    provider: str
    used: int
    limit: int

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def exhausted(self) -> bool:
        return self.remaining == 0


class CallBudget:
    def __init__(
        self,
        db_path: Path | str,
        provider: str,
        daily_limit: int,
        today: Callable[[], date] = _utc_today,
        keep_days: int = 30,
    ):
        if daily_limit < 0:
            raise ValueError("daily_limit cannot be negative.")
        self._path = str(db_path)
        self.provider = provider
        self.daily_limit = daily_limit
        self._today = today
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS api_usage (
                    provider TEXT NOT NULL,
                    day TEXT NOT NULL,
                    calls INTEGER NOT NULL,
                    PRIMARY KEY (provider, day)
                )"""
            )
            old = (self._today() - timedelta(days=keep_days)).isoformat()
            pruned = conn.execute("DELETE FROM api_usage WHERE day < ?", (old,)).rowcount
        if pruned:
            log.debug("budget pruned old days rows=%d", pruned)

    @classmethod
    def alpha_vantage(cls, settings: Settings | None = None) -> CallBudget:
        """The Alpha Vantage budget: ``<data_dir>/api_usage.db`` and the configured limit."""
        settings = settings or get_settings()
        return cls(
            settings.storage.data_dir / "api_usage.db",
            "alpha_vantage",
            settings.market.alpha_vantage_daily_limit,
        )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success (roll back on error), then close."""
        conn = sqlite3.connect(self._path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def try_reserve(self) -> bool:
        """Count one call if today's budget allows it. False means: do not call the provider."""
        if self.daily_limit <= 0:
            log.warning("budget refused provider=%s reason=limit_is_zero", self.provider)
            return False
        # One atomic statement, so two threads or processes can never pass the limit together.
        with self._connect() as conn:
            row = conn.execute(
                "INSERT INTO api_usage (provider, day, calls) VALUES (?, ?, 1) "
                "ON CONFLICT(provider, day) DO UPDATE SET calls = calls + 1 WHERE calls < ? "
                "RETURNING calls",
                (self.provider, self._today().isoformat(), self.daily_limit),
            ).fetchone()
        if row is None:
            log.warning(
                "budget refused provider=%s used=%d limit=%d",
                self.provider, self.daily_limit, self.daily_limit,
            )
            return False
        log.info(
            "budget reserved provider=%s used=%d limit=%d", self.provider, row[0], self.daily_limit
        )
        return True

    def status(self) -> BudgetStatus:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT calls FROM api_usage WHERE provider = ? AND day = ?",
                (self.provider, self._today().isoformat()),
            ).fetchone()
        return BudgetStatus(self.provider, row[0] if row else 0, self.daily_limit)
