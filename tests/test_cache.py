import sqlite3

import pytest

import yaml

from src.core.config import CONFIG_PATH, build_settings
from src.tools.cache import Cache


class Clock:
    """A clock the test can move forward."""

    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache(tmp_path, clock):
    return Cache(tmp_path / "cache.db", ttl_seconds=30 * 60, clock=clock)


def test_miss_returns_none(cache):
    assert cache.get_fresh("quote:AAPL") is None
    assert cache.get_stale("quote:AAPL") is None


def test_set_then_get_fresh_round_trips_json_values(cache):
    value = {"price": 189.5, "currency": "USD", "tags": ["a", "b"], "none": None}
    cache.set("quote:AAPL", value)
    entry = cache.get_fresh("quote:AAPL")
    assert entry.value == value and entry.key == "quote:AAPL"
    assert entry.age_seconds == 0 and entry.fetched_at == 1_000_000.0


def test_entry_is_fresh_only_until_the_ttl(cache, clock):
    cache.set("k", 1)
    clock.advance(29 * 60)
    assert cache.get_fresh("k").age_minutes == 29
    clock.advance(60)  # now exactly 30 minutes old
    assert cache.get_fresh("k") is None


def test_stale_entry_is_still_available_with_its_age(cache, clock):
    cache.set("k", {"price": 10})
    clock.advance(5 * 3600)
    assert cache.get_fresh("k") is None
    stale = cache.get_stale("k")
    assert stale.value == {"price": 10} and stale.age_seconds == 5 * 3600
    assert stale.age_minutes == 300


def test_per_call_ttl_overrides_the_default(cache, clock):
    cache.set("history:AAPL:1y", [1, 2, 3])
    clock.advance(3 * 3600)
    assert cache.get_fresh("history:AAPL:1y") is None  # default 30 minutes
    assert cache.get_fresh("history:AAPL:1y", ttl_seconds=24 * 3600).value == [1, 2, 3]


def test_set_replaces_value_and_restarts_the_clock(cache, clock):
    cache.set("k", "old")
    clock.advance(3600)
    cache.set("k", "new")
    entry = cache.get_fresh("k")
    assert entry.value == "new" and entry.age_seconds == 0


def test_keys_are_independent(cache):
    cache.set("quote:AAPL", 1)
    cache.set("quote:MSFT", 2)
    assert cache.get_fresh("quote:AAPL").value == 1
    assert cache.get_fresh("quote:MSFT").value == 2


def test_delete(cache):
    cache.set("k", 1)
    assert cache.delete("k") is True and cache.get_stale("k") is None
    assert cache.delete("k") is False


def test_prune_removes_only_old_entries(cache, clock):
    cache.set("old", 1)
    clock.advance(10 * 86400)
    cache.set("new", 2)
    assert cache.prune(max_age_seconds=7 * 86400) == 1
    assert cache.get_stale("old") is None and cache.get_stale("new").value == 2


def test_data_survives_restart_and_creates_its_folder(tmp_path, clock):
    path = tmp_path / "nested" / "cache.db"
    Cache(path, 60, clock).set("k", [1.5])
    assert Cache(path, 60, clock).get_fresh("k").value == [1.5]


def test_values_that_are_not_json_are_rejected_and_nothing_is_saved(cache):
    with pytest.raises(TypeError):
        cache.set("k", {1, 2, 3})  # a set cannot be stored as JSON
    assert cache.get_stale("k") is None


def test_clock_going_backwards_never_gives_a_negative_age(cache, clock):
    cache.set("k", 1)
    clock.advance(-120)
    assert cache.get_fresh("k").age_seconds == 0


def test_ttl_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        Cache(tmp_path / "c.db", ttl_seconds=0)


def test_from_settings_uses_the_configured_ttl_and_data_folder(tmp_path):
    s = build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})
    object.__setattr__(s.storage, "data_dir", tmp_path)  # a private copy, not the shared one
    c = Cache.from_settings(s)
    assert c.ttl_seconds == s.market.cache_ttl_minutes * 60
    c.set("k", 1)
    assert (tmp_path / "market_cache.db").exists()


def test_uses_a_real_sqlite_file(cache, tmp_path):
    cache.set("k", 1)
    with sqlite3.connect(tmp_path / "cache.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0] == 1
