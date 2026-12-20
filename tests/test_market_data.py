from datetime import date, timedelta

import pandas as pd
import pytest
import yaml

from src.core.config import CONFIG_PATH, ConfigError, build_settings
from src.tools.budget import CallBudget
from src.tools.cache import Cache
from src.tools.market_data import MarketData, build_market_data
from src.tools.market_providers import (
    AlphaVantageProvider,
    ProviderError,
    SymbolNotFound,
    YFinanceProvider,
)
from src.tools.market_types import Bar, History, MarketDataError, Quote
from src.utils.validation import ValidationError


class Clock:
    def __init__(self, now=1_800_000_000.0):  # a Friday afternoon, UTC
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeProvider:
    """A provider that returns canned data or raises, and counts its calls."""

    def __init__(
        self, name, price=100.0, fail=False, uses_budget=False, available=True, missing=False
    ):
        self.name, self.uses_budget, self.available = name, uses_budget, available
        self.price, self.fail, self.calls, self.missing = price, fail, 0, missing

    def quote(self, symbol):
        self.calls += 1
        if self.missing:
            raise SymbolNotFound("no such symbol")
        if self.fail:
            raise ProviderError("down")
        return Quote(symbol, self.price, 90.0, "USD", self.name)

    def history(self, symbol, period):
        self.calls += 1
        if self.missing:
            raise SymbolNotFound("no such symbol")
        if self.fail:
            raise ProviderError("down")
        return History(symbol, period, [Bar("2026-12-17", 1.0), Bar("2026-12-18", 1.1)], self.name)


@pytest.fixture
def clock():
    return Clock()


def service(tmp_path, clock, providers, limit=25):
    cache = Cache(tmp_path / "c.db", ttl_seconds=1800, clock=clock)
    budget = CallBudget(
        tmp_path / "u.db", "alpha_vantage", limit, today=lambda: date(2026, 12, 18)
    )
    return MarketData(providers, cache, budget), cache


# ---------- service: quotes ----------


def test_quote_comes_from_the_primary_provider_and_is_cached(tmp_path, clock):
    yf, av = FakeProvider("yfinance"), FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av])
    q = md.get_quote("aapl")  # lower case is accepted
    assert (q.symbol, q.price, q.source) == ("AAPL", 100.0, "yfinance")
    assert not q.cached and not q.stale
    assert q.notice is None and q.change == 10.0 and round(q.change_percent, 2) == 11.11
    q2 = md.get_quote("AAPL")
    assert q2.cached and q2.source == "yfinance" and q2.price == 100.0
    assert yf.calls == 1 and av.calls == 0  # the second request never reached a provider


def test_cache_entry_expires_and_provider_is_called_again(tmp_path, clock):
    yf = FakeProvider("yfinance")
    md, _ = service(tmp_path, clock, [yf])
    md.get_quote("AAPL")
    clock.advance(31 * 60)
    md.get_quote("AAPL")
    assert yf.calls == 2


def test_falls_back_to_the_backup_and_tells_the_user(tmp_path, clock):
    yf = FakeProvider("yfinance", fail=True)
    av = FakeProvider("alpha_vantage", price=55.0, uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av])
    q = md.get_quote("MSFT")
    assert q.source == "alpha_vantage" and q.price == 55.0 and not q.cached
    assert q.notice == "Yahoo Finance was unavailable. Used Alpha Vantage instead."
    assert md.budget_status().used == 1


def test_backup_is_skipped_when_the_daily_budget_is_used_up(tmp_path, clock):
    yf = FakeProvider("yfinance", fail=True)
    av = FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av], limit=0)
    with pytest.raises(MarketDataError):
        md.get_quote("MSFT")
    assert av.calls == 0


def test_stale_cache_is_the_last_resort_and_is_marked(tmp_path, clock):
    yf = FakeProvider("yfinance")
    md, _ = service(tmp_path, clock, [yf])
    md.get_quote("AAPL")
    clock.advance(3 * 3600)
    yf.fail = True
    q = md.get_quote("AAPL")
    assert q.stale and q.cached and q.price == 100.0
    assert q.age_seconds == 3 * 3600 and "3 h old" in q.label
    assert "Yahoo Finance was unavailable." in q.notice and "last saved data" in q.notice


def test_budget_exhausted_message_appears_with_stale_data(tmp_path, clock):
    yf = FakeProvider("yfinance", fail=True)
    av = FakeProvider("alpha_vantage", uses_budget=True)
    md, cache = service(tmp_path, clock, [yf, av], limit=0)
    cache.set("quote:AAPL", Quote("AAPL", 1.0, None, None, "yfinance").core())
    clock.advance(7200)
    q = md.get_quote("AAPL")
    assert q.stale and "Alpha Vantage's daily limit is used up." in q.notice


def test_unavailable_provider_is_skipped_without_using_budget(tmp_path, clock):
    av = FakeProvider("alpha_vantage", uses_budget=True, available=False)  # no API key
    md, _ = service(tmp_path, clock, [av])
    with pytest.raises(MarketDataError):
        md.get_quote("AAPL")
    assert av.calls == 0 and md.budget_status().used == 0


def test_everything_failing_with_no_cache_gives_a_friendly_error(tmp_path, clock):
    md, _ = service(tmp_path, clock, [FakeProvider("yfinance", fail=True)])
    with pytest.raises(MarketDataError, match="Couldn't get market data for ZZZ"):
        md.get_quote("ZZZ")


def test_invalid_ticker_is_rejected_before_anything_else(tmp_path, clock):
    yf = FakeProvider("yfinance")
    md, _ = service(tmp_path, clock, [yf])
    for bad in ("", "AAPL; DROP", "toolongsymbol", None, 5):
        with pytest.raises(ValidationError):
            md.get_quote(bad)
    assert yf.calls == 0


def test_unexpected_provider_exceptions_are_also_survived(tmp_path, clock):
    class Boom(FakeProvider):
        def quote(self, symbol):
            raise RuntimeError("secret apikey=XYZ in this message")

    backup = FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [Boom("yfinance"), backup])
    q = md.get_quote("AAPL")
    assert q.source == "alpha_vantage" and "XYZ" not in (q.notice or "")


# ---------- service: history ----------


def test_history_is_cached_for_hours_and_round_trips(tmp_path, clock):
    yf = FakeProvider("yfinance")
    md, _ = service(tmp_path, clock, [yf])
    first = md.get_history("aapl", "1m")
    clock.advance(3 * 3600)  # past the 30-minute quote TTL, inside the 6-hour history TTL
    again = md.get_history("AAPL", "1M")
    assert yf.calls == 1 and again.cached
    assert again.bars == first.bars == [Bar("2026-12-17", 1.0), Bar("2026-12-18", 1.1)]
    assert round(again.change_percent, 2) == 10.0
    clock.advance(4 * 3600)
    md.get_history("AAPL", "1M")
    assert yf.calls == 2


def test_each_period_is_cached_separately(tmp_path, clock):
    yf = FakeProvider("yfinance")
    md, _ = service(tmp_path, clock, [yf])
    md.get_history("AAPL", "1M")
    md.get_history("AAPL", "1Y")
    assert yf.calls == 2


def test_unknown_period_is_rejected(tmp_path, clock):
    md, _ = service(tmp_path, clock, [FakeProvider("yfinance")])
    with pytest.raises(MarketDataError, match="Choose a period"):
        md.get_history("AAPL", "10Y")


def test_history_falls_back_to_stale_cache(tmp_path, clock):
    yf = FakeProvider("yfinance")
    md, _ = service(tmp_path, clock, [yf])
    md.get_history("AAPL", "1M")
    clock.advance(30 * 3600)
    yf.fail = True
    h = md.get_history("AAPL", "1M")
    assert h.stale and len(h.bars) == 2 and "out of date" in h.label


# ---------- labels ----------


def test_labels_say_live_cached_or_out_of_date(tmp_path, clock):
    md, _ = service(tmp_path, clock, [FakeProvider("yfinance")])
    live = md.get_quote("AAPL")
    assert live.label.endswith("· live") and "UTC" in live.label
    assert md.get_quote("AAPL").label.endswith("· cached")


# ---------- yfinance provider (fake ticker) ----------


class FakeTicker:
    def __init__(self, info=None, frame=None, boom=False):
        self._info, self._frame, self._boom = info, frame, boom

    @property
    def fast_info(self):
        if self._boom:
            raise KeyError("currentTradingPeriod")
        return self._info

    def history(self, period, interval):
        self.asked = (period, interval)
        if self._boom:
            raise RuntimeError("network")
        return self._frame


def test_yfinance_quote_and_history_are_converted():
    idx = pd.to_datetime(["2026-12-17", "2026-12-18", "2026-12-19"])
    frame = pd.DataFrame({"Close": [1.0, float("nan"), 3.0]}, index=idx)
    ticker = FakeTicker({"last_price": 337.76, "previous_close": 329.86, "currency": "USD"}, frame)
    yf = YFinanceProvider(lambda s: ticker)
    q = yf.quote("AAPL")
    assert (q.price, q.previous_close, q.currency, q.source) == (337.76, 329.86, "USD", "yfinance")
    h = yf.history("AAPL", "5Y")
    assert ticker.asked == ("5y", "1wk")  # five years uses weekly bars
    assert h.bars == [Bar("2026-12-17", 1.0), Bar("2026-12-19", 3.0)]  # the NaN day is dropped


def test_yfinance_errors_become_provider_errors():
    yf = YFinanceProvider(lambda s: FakeTicker(boom=True))
    with pytest.raises(ProviderError):
        yf.quote("ZZZZQ")
    with pytest.raises(ProviderError):
        yf.history("ZZZZQ", "1M")


def test_yfinance_empty_history_and_bad_price_are_errors():
    empty = pd.DataFrame({"Close": []}, index=pd.to_datetime([]))
    info = {"last_price": None, "previous_close": 1, "currency": "USD"}
    yf = YFinanceProvider(lambda s: FakeTicker(info, empty))
    with pytest.raises(ProviderError):
        yf.history("AAPL", "1M")
    with pytest.raises(ProviderError):
        yf.quote("AAPL")


# ---------- Alpha Vantage provider (fake HTTP) ----------


def av(responses, key="KEY"):
    urls = []

    def fetch(url):
        urls.append(url)
        return responses

    return AlphaVantageProvider(key, fetch_json=fetch, today=lambda: date(2026, 12, 18)), urls


def test_alpha_quote_is_parsed_and_asks_for_the_right_function():
    provider, urls = av({"Global Quote": {"05. price": "189.50", "08. previous close": "188.00"}})
    q = provider.quote("AAPL")
    assert (q.price, q.previous_close, q.currency) == (189.5, 188.0, None)
    assert q.source == "alpha_vantage"
    assert "function=GLOBAL_QUOTE" in urls[0] and "symbol=AAPL" in urls[0]


def test_alpha_limit_and_error_responses_are_provider_errors():
    bodies = ({"Note": "x"}, {"Information": "x"}, {"Error Message": "x"}, {}, {"Global Quote": {}})
    for body in bodies:
        provider, _ = av(body)
        with pytest.raises(ProviderError):
            provider.quote("AAPL")


def test_alpha_history_is_sorted_trimmed_and_flags_short_coverage():
    day = date(2026, 11, 10)
    series = {}
    while day <= date(2026, 12, 18):  # about 5 weeks of daily bars
        series[day.isoformat()] = {"4. close": str(100 + day.day)}
        day += timedelta(days=1)
    series["2026-01-05"] = {"4. close": "50"}  # far older than one month
    provider, urls = av({"Time Series (Daily)": series})
    h = provider.history("AAPL", "1M")
    dates = [b.date for b in h.bars]
    assert dates == sorted(dates) and dates[0] >= "2026-11-17" and dates[-1] == "2026-12-18"
    assert "2026-01-05" not in dates and h.limited is False
    assert "outputsize=compact" in urls[0]
    # for one year the data starts in January or November, well after Dec 2025: cut short
    assert provider.history("AAPL", "1Y").limited is True


def test_alpha_history_with_only_a_few_days_is_flagged_as_limited():
    series = {f"2026-12-{d:02d}": {"4. close": str(100 + d)} for d in (16, 17, 18)}
    provider, _ = av({"Time Series (Daily)": series})
    assert provider.history("AAPL", "1M").limited is True


def test_alpha_without_a_key_is_unavailable():
    assert AlphaVantageProvider(None).available is False
    assert AlphaVantageProvider("k").available is True


def test_alpha_http_failure_never_leaks_the_key():
    def fetch(url):
        raise ProviderError("Alpha Vantage request failed.")

    provider = AlphaVantageProvider("SECRETKEY", fetch_json=fetch)
    with pytest.raises(ProviderError) as err:
        provider.quote("AAPL")
    assert "SECRETKEY" not in str(err.value)


# ---------- factory ----------


def test_build_market_data_wires_providers_in_configured_order(tmp_path):
    s = build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})
    object.__setattr__(s.storage, "data_dir", tmp_path)
    md = build_market_data(s)
    assert [p.name for p in md._providers] == ["yfinance", "alpha_vantage"]
    assert md._providers[1].available is False  # no key in this environment


def test_build_market_data_rejects_unknown_provider(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["market"]["primary_provider"] = "bloomberg"
    s = build_settings(raw, env={})
    object.__setattr__(s.storage, "data_dir", tmp_path)
    with pytest.raises(ConfigError, match="bloomberg"):
        build_market_data(s)


# ---------- unknown symbols do not spend the scarce backup ----------


def test_unknown_symbol_does_not_use_the_daily_budget(tmp_path, clock):
    yf = FakeProvider("yfinance", missing=True)
    av = FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av])
    with pytest.raises(MarketDataError, match="Check that the symbol is correct"):
        md.get_quote("ZZZZQ")
    assert av.calls == 0 and md.budget_status().used == 0


def test_a_provider_outage_still_falls_back_to_the_budgeted_one(tmp_path, clock):
    yf, av = FakeProvider("yfinance", fail=True), FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av])
    assert md.get_quote("AAPL").source == "alpha_vantage" and md.budget_status().used == 1


def test_not_found_still_tries_other_free_providers(tmp_path, clock):
    first, second = FakeProvider("one", missing=True), FakeProvider("two", price=5.0)
    md, _ = service(tmp_path, clock, [first, second])
    assert md.get_quote("AAPL").price == 5.0 and second.calls == 1


def test_not_found_gives_a_different_message_from_an_outage(tmp_path, clock):
    md, _ = service(tmp_path, clock, [FakeProvider("yfinance", fail=True)])
    with pytest.raises(MarketDataError) as exc:
        md.get_quote("AAPL")
    assert "Check the symbol, or try again" in str(exc.value)


def test_stale_data_beats_not_found(tmp_path, clock):
    yf = FakeProvider("yfinance")
    md, _ = service(tmp_path, clock, [yf])
    md.get_quote("AAPL")
    clock.advance(7200)
    yf.missing = True
    assert md.get_quote("AAPL").stale


# ---------- providers tell "no such symbol" apart from "unavailable" ----------


def _ticker_raising(exc):
    class T:
        @property
        def fast_info(self):
            raise exc

    return lambda symbol: T()


def test_yfinance_keyerror_means_unknown_symbol():
    with pytest.raises(SymbolNotFound):
        YFinanceProvider(_ticker_raising(KeyError("currentTradingPeriod"))).quote("ZZZZQ")


def test_yfinance_network_error_is_not_unknown_symbol():
    with pytest.raises(ProviderError) as exc:
        YFinanceProvider(_ticker_raising(ConnectionError("boom"))).quote("AAPL")
    assert not isinstance(exc.value, SymbolNotFound)


def test_yfinance_empty_history_means_unknown_symbol():
    class T:
        def history(self, period, interval):
            return pd.DataFrame({"Close": []})

    with pytest.raises(SymbolNotFound):
        YFinanceProvider(lambda s: T()).history("ZZZZQ", "1M")


def test_alpha_vantage_empty_quote_and_error_message_mean_unknown_symbol():
    empty = AlphaVantageProvider("k", fetch_json=lambda url: {"Global Quote": {}})
    with pytest.raises(SymbolNotFound):
        empty.quote("ZZZZQ")
    bad = {"Error Message": "Invalid API call"}
    errored = AlphaVantageProvider("k", fetch_json=lambda url: bad)
    with pytest.raises(SymbolNotFound):
        errored.history("ZZZZQ", "1M")


def test_alpha_vantage_rate_limit_is_an_outage_not_unknown_symbol():
    limited = AlphaVantageProvider("k", fetch_json=lambda url: {"Information": "limit reached"})
    with pytest.raises(ProviderError) as exc:
        limited.quote("AAPL")
    assert not isinstance(exc.value, SymbolNotFound)


# ---------- a saved backup answer is re-checked against the free primary ----------


def test_a_saved_backup_answer_is_rechecked_with_the_primary_after_a_few_minutes(
    tmp_path, clock
):
    yf, av = FakeProvider("yfinance", fail=True), FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av])
    assert md.get_history("VTI", "1Y").source == "alpha_vantage"
    assert (yf.calls, av.calls) == (1, 1)

    clock.advance(300)  # too soon: served from the cache, nobody is asked
    assert md.get_history("VTI", "1Y").cached and (yf.calls, av.calls) == (1, 1)

    yf.fail = False  # the primary is back
    clock.advance(400)
    again = md.get_history("VTI", "1Y")
    assert again.source == "yfinance" and not again.cached and again.notice is None
    assert (yf.calls, av.calls) == (2, 1)  # the backup was not called again
    assert md.get_history("VTI", "1Y").source == "yfinance"  # and the saved answer is now primary


def test_while_the_primary_is_still_down_the_saved_backup_answer_is_kept_and_no_call_is_spent(
    tmp_path, clock
):
    yf, av = FakeProvider("yfinance", fail=True), FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av])
    md.get_quote("VTI")
    clock.advance(700)
    result = md.get_quote("VTI")
    assert result.source == "alpha_vantage" and result.cached and not result.stale
    assert (yf.calls, av.calls) == (2, 1)  # the primary was tried; the budgeted one was not


def test_an_answer_from_the_primary_is_never_rechecked(tmp_path, clock):
    yf, av = FakeProvider("yfinance"), FakeProvider("alpha_vantage", uses_budget=True)
    md, _ = service(tmp_path, clock, [yf, av])
    md.get_quote("VTI")
    clock.advance(1700)  # inside the cache lifetime
    assert md.get_quote("VTI").cached and yf.calls == 1
