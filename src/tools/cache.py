"""A small on-disk cache for market data.

Quotes are cached so that repeated questions do not use up the free API
limits (Alpha Vantage allows only 25 calls a day) and so the app survives a
restart or a provider outage. Each entry remembers when it was saved:

- ``get_fresh`` returns an entry only while it is younger than the TTL;
- ``get_stale`` returns it whatever its age, as a last resort when every
  provider fails (the caller shows the data age so the user is not misled).

Values must be JSON-serializable (numbers, strings, lists, dicts).
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.config import Settings, get_settings
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class CacheEntry:
    key: str
    value: Any
    fetched_at: float  # Unix time (seconds) when the value was saved
    age_seconds: float  # how old it was when it was read

    @property
    def age_minutes(self) -> int:
        return int(self.age_seconds // 60)


class Cache:
    def __init__(
        self,
        db_path: Path | str,
        ttl_seconds: float,
        clock: Callable[[], float] = time.time,
    ):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        self._path = str(db_path)
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    fetched_at REAL NOT NULL
                )"""
            )

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> Cache:
        """The market cache: ``<data_dir>/market_cache.db`` with the configured TTL."""
        settings = settings or get_settings()
        return cls(
            settings.storage.data_dir / "market_cache.db",
            settings.market.cache_ttl_minutes * 60,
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

    def _read(self, key: str) -> CacheEntry | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value, fetched_at FROM cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        value, fetched_at = json.loads(row[0]), row[1]
        return CacheEntry(key, value, fetched_at, max(0.0, self._clock() - fetched_at))

    def get_fresh(self, key: str, ttl_seconds: float | None = None) -> CacheEntry | None:
        """The entry if it is younger than the TTL (or ``ttl_seconds``), else None."""
        entry = self._read(key)
        limit = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        if entry and entry.age_seconds < limit:
            log.debug("cache hit key=%s age_s=%d", key, entry.age_seconds)
            return entry
        reason = "expired" if entry else "missing"
        log.debug("cache miss key=%s reason=%s", key, reason)
        return None

    def get_stale(self, key: str) -> CacheEntry | None:
        """The entry whatever its age. Use only when fresh data cannot be fetched."""
        entry = self._read(key)
        log.debug(
            "cache stale-read key=%s found=%s age_s=%s",
            key, entry is not None, int(entry.age_seconds) if entry else "-",
        )
        return entry

    def set(self, key: str, value: Any) -> CacheEntry:
        """Save a value (replacing any older one) and return the new entry."""
        now = self._clock()
        payload = json.dumps(value)  # raises TypeError for values that are not JSON-friendly
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO cache (key, value, fetched_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "fetched_at = excluded.fetched_at",
                (key, payload, now),
            )
        log.debug("cache set key=%s bytes=%d", key, len(payload))
        return CacheEntry(key, value, now, 0.0)

    def delete(self, key: str) -> bool:
        with self._connect() as conn:
            removed = conn.execute("DELETE FROM cache WHERE key = ?", (key,)).rowcount > 0
        log.debug("cache delete key=%s removed=%s", key, removed)
        return removed

    def prune(self, max_age_seconds: float) -> int:
        """Remove entries older than ``max_age_seconds``. Returns how many were removed."""
        cutoff = self._clock() - max_age_seconds
        with self._connect() as conn:
            removed = conn.execute("DELETE FROM cache WHERE fetched_at < ?", (cutoff,)).rowcount
        if removed:
            log.info("cache prune removed=%d older_than_s=%d", removed, max_age_seconds)
        return removed
