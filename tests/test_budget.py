import threading
from datetime import date, timedelta

import pytest
import yaml

from src.core.config import CONFIG_PATH, build_settings
from src.tools.budget import BudgetStatus, CallBudget


class Today:
    def __init__(self, day=date(2026, 12, 18)):
        self.day = day

    def __call__(self):
        return self.day


@pytest.fixture
def today():
    return Today()


def make(tmp_path, today, limit=3, provider="alpha_vantage"):
    return CallBudget(tmp_path / "usage.db", provider, limit, today)


def test_allows_calls_up_to_the_limit_then_refuses(tmp_path, today):
    b = make(tmp_path, today, limit=3)
    assert [b.try_reserve() for _ in range(5)] == [True, True, True, False, False]
    assert b.status() == BudgetStatus("alpha_vantage", used=3, limit=3)


def test_refused_calls_are_not_counted(tmp_path, today):
    b = make(tmp_path, today, limit=1)
    b.try_reserve()
    b.try_reserve()
    b.try_reserve()
    assert b.status().used == 1


def test_status_before_any_call(tmp_path, today):
    s = make(tmp_path, today, limit=25).status()
    assert (s.used, s.remaining, s.exhausted) == (0, 25, False)


def test_status_reports_remaining_and_exhausted(tmp_path, today):
    b = make(tmp_path, today, limit=2)
    b.try_reserve()
    assert b.status().remaining == 1 and not b.status().exhausted
    b.try_reserve()
    assert b.status().remaining == 0 and b.status().exhausted


def test_budget_resets_on_a_new_day(tmp_path, today):
    b = make(tmp_path, today, limit=2)
    b.try_reserve()
    b.try_reserve()
    assert b.try_reserve() is False
    today.day += timedelta(days=1)
    assert b.status().used == 0
    assert b.try_reserve() is True


def test_count_survives_a_restart(tmp_path, today):
    make(tmp_path, today, limit=2).try_reserve()
    again = make(tmp_path, today, limit=2)
    assert again.status().used == 1
    assert again.try_reserve() is True and again.try_reserve() is False


def test_providers_are_counted_separately(tmp_path, today):
    a = make(tmp_path, today, limit=1, provider="alpha_vantage")
    other = make(tmp_path, today, limit=1, provider="other")
    assert a.try_reserve() and other.try_reserve()
    assert not a.try_reserve() and not other.try_reserve()


def test_a_limit_of_zero_always_refuses(tmp_path, today):
    b = make(tmp_path, today, limit=0)
    assert b.try_reserve() is False and b.status().used == 0


def test_negative_limit_is_rejected(tmp_path, today):
    with pytest.raises(ValueError):
        make(tmp_path, today, limit=-1)


def test_old_days_are_removed_but_recent_ones_kept(tmp_path, today):
    b = make(tmp_path, today, limit=5)
    b.try_reserve()
    today.day += timedelta(days=40)
    later = make(tmp_path, today, limit=5)  # opening the file clears rows older than 30 days
    assert later.status().used == 0
    today.day -= timedelta(days=40)
    assert make(tmp_path, today, limit=5).status().used == 0  # the old day's row is gone


def test_concurrent_callers_never_exceed_the_limit(tmp_path, today):
    b = make(tmp_path, today, limit=10)
    results = []

    def worker():
        mine = CallBudget(tmp_path / "usage.db", "alpha_vantage", 10, today)
        results.extend(mine.try_reserve() for _ in range(5))

    threads = [threading.Thread(target=worker) for _ in range(8)]  # 40 attempts, 10 allowed
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 10 and b.status().used == 10


def test_alpha_vantage_budget_uses_the_configured_limit_and_folder(tmp_path):
    s = build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})
    object.__setattr__(s.storage, "data_dir", tmp_path)  # a private copy, not the shared one
    b = CallBudget.alpha_vantage(s)
    assert b.daily_limit == s.market.alpha_vantage_daily_limit == 25
    assert b.try_reserve() and (tmp_path / "api_usage.db").exists()
