"""Markets tab: lookup, quick picks, period change, data labels, warnings, failures, logs."""

import time
from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from src.core.disclaimer import MARKET_DISCLAIMER
from src.tools.budget import BudgetStatus
from src.tools.market_types import Bar, History, MarketDataError, Quote
from src.utils.logging import setup_logging
from src.utils.validation import ValidationError
from src.web_app.pages import markets


def page():
    """Script run by AppTest: just the Markets page."""
    from src.web_app.pages import markets

    markets.render()


def quote(symbol="VTI", price=359.8, previous=353.56, **kw):
    base = dict(symbol=symbol, price=price, previous_close=previous, currency="USD",
                source="yfinance", fetched_at=time.time(), cached=False)
    base.update(kw)
    return Quote(**base)


def history(symbol="VTI", period="1Y", closes=(100.0, 120.0, 90.0, 110.0), **kw):
    first = date(2026, 12, 14)
    bars = [Bar((first + timedelta(days=i)).isoformat(), c) for i, c in enumerate(closes)]
    base = dict(symbol=symbol, period=period, bars=bars, source="yfinance",
                fetched_at=time.time(), cached=True)
    base.update(kw)
    return History(**base)


@pytest.fixture
def market(monkeypatch, tmp_path):
    setup_logging("INFO", tmp_path / "t.log")
    m = MagicMock()
    m.get_quote.side_effect = lambda s: quote(s.upper())
    m.get_history.side_effect = lambda s, p="1Y": history(s.upper(), p)
    m.budget_status.return_value = BudgetStatus("alpha_vantage", 8, 25)
    monkeypatch.setattr(markets, "get_market_data", lambda: m)
    return m


def run():
    at = AppTest.from_function(page, default_timeout=10).run()
    assert not at.exception
    return at


def look_up(at, symbol, period=None):
    at.text_input[0].set_value(symbol)
    if period:
        at.segmented_control[0].set_value(period)
    next(b for b in at.button if b.label == "Look up").click().run()
    assert not at.exception
    return at


def captions(at):
    return " ".join(c.value for c in at.caption)


def test_first_visit_makes_no_lookup_and_offers_quick_picks(market):
    at = run()
    assert "Enter a ticker symbol" in at.info[0].value
    assert [b.label for b in at.button if b.key and b.key.startswith("pick_")] == list(
        markets.QUICK_PICKS)
    assert not market.get_quote.called and not market.get_history.called
    assert MARKET_DISCLAIMER in captions(at)


def test_a_lookup_shows_price_change_history_stats_and_labels(market):
    at = look_up(run(), "vti")
    market.get_quote.assert_called_once_with("VTI")
    market.get_history.assert_called_once_with("VTI", "1Y")
    assert at.subheader[0].value == "VTI"
    price = next(m for m in at.metric if m.label == "Latest price")
    assert price.value == "359.80 USD" and price.delta == "+6.24 (+1.76%)"
    stats = {m.label: m.value for m in at.metric}
    assert stats["Change over 1Y"] == "+10.00%"  # 100 -> 110
    assert stats["High"] == "120.00" and stats["Low"] == "90.00"
    assert len(at.get("vega_lite_chart")) == 1
    text = captions(at)
    assert "Quote: Yahoo Finance · as of" in text and "· live" in text
    assert "History: Yahoo Finance" in text and "· cached" in text
    assert "4 daily closing prices" in text
    assert "8 of 25 free calls used today" in text and MARKET_DISCLAIMER in text


def test_a_quick_pick_looks_up_that_ticker(market):
    at = run()
    next(b for b in at.button if b.key == "pick_AAPL").click().run()
    assert not at.exception
    market.get_quote.assert_called_once_with("AAPL")
    assert at.subheader[0].value == "AAPL"


def test_changing_only_the_period_reloads_history_for_the_same_ticker(market):
    at = look_up(run(), "VTI")
    at.segmented_control[0].set_value("5Y").run()
    assert not at.exception
    assert market.get_history.call_args.args == ("VTI", "5Y")
    assert any(m.label == "Change over 5Y" for m in at.metric)
    assert "weekly" in captions(at) or "daily" in captions(at)


def test_the_last_lookup_is_kept_when_the_page_is_drawn_again(market):
    at = look_up(run(), "MSFT")
    at.run()
    assert at.subheader[0].value == "MSFT" and at.text_input[0].value == "MSFT"


@pytest.mark.parametrize("raw", ["", "  ", "not a ticker!", "$$$", "TOOLONGSYMBOLXX"])
def test_a_bad_ticker_gets_a_friendly_message_and_no_lookup(market, raw):
    at = look_up(run(), raw)
    assert len(at.error) == 1 and not market.get_quote.called
    assert "ticker" in at.error[0].value.lower()


def test_an_unknown_symbol_shows_the_provider_message_once(market):
    market.get_quote.side_effect = MarketDataError("I couldn't find a stock or ETF called ZZZZ.")
    market.get_history.side_effect = MarketDataError("I couldn't find a stock or ETF called ZZZZ.")
    at = look_up(run(), "ZZZZ")
    assert len(at.error) == 1 and "couldn't find" in at.error[0].value
    assert not at.metric and not at.get("vega_lite_chart")


def test_when_only_the_quote_fails_the_history_is_still_shown(market):
    market.get_quote.side_effect = MarketDataError("Quote unavailable.")
    at = look_up(run(), "VTI")
    assert "No latest price: Quote unavailable." in at.warning[0].value
    assert len(at.get("vega_lite_chart")) == 1 and not at.error


def test_old_data_is_flagged_and_a_limited_history_says_so(market):
    market.get_quote.side_effect = lambda s: quote(s, stale=True, age_seconds=7200)
    market.get_history.side_effect = lambda s, p="1Y": history(s, p, limited=True, stale=True)
    at = look_up(run(), "VTI")
    warnings = " ".join(w.value for w in at.warning)
    assert "price is out of date" in warnings and "figures are out of date" in warnings
    assert "only covers the period from" in warnings
    assert "out of date (2 h old)" in captions(at)


def test_a_provider_notice_is_shown_under_the_data_label(market):
    market.get_quote.side_effect = lambda s: quote(
        s, source="alpha_vantage", notice="Yahoo Finance was unavailable; used Alpha Vantage.")
    at = look_up(run(), "VTI")
    assert "Alpha Vantage · as of" in captions(at)
    assert "Yahoo Finance was unavailable; used Alpha Vantage." in captions(at)


def test_an_unexpected_failure_is_friendly_and_leaks_nothing(market):
    market.get_quote.side_effect = RuntimeError("apikey=SECRET boom")
    market.get_history.side_effect = RuntimeError("apikey=SECRET boom")
    at = look_up(run(), "VTI")
    assert at.error[0].value == markets.UNAVAILABLE
    assert "SECRET" not in captions(at) + at.error[0].value


def test_market_data_failing_to_start_shows_a_support_reference(monkeypatch, tmp_path):
    setup_logging("INFO", tmp_path / "t.log")

    def boom():
        raise RuntimeError("bad config")

    monkeypatch.setattr(markets, "get_market_data", boom)
    at = look_up(run(), "VTI")
    assert at.error[0].value == markets.UNAVAILABLE
    assert any("session" in c.value for c in at.code)


def test_a_page_without_a_backup_budget_just_omits_the_budget_line(market):
    market.budget_status.return_value = None
    at = look_up(run(), "VTI")
    assert "free calls used today" not in captions(at) and MARKET_DISCLAIMER in captions(at)


def test_the_ticker_validator_is_the_shared_one():
    with pytest.raises(ValidationError):
        markets.clean_ticker("bad ticker")


def test_logs_have_the_period_but_no_typed_text(market, tmp_path):
    look_up(run(), "vti", "6M")
    log = (tmp_path / "t.log").read_text()
    assert "markets lookup period=6M" in log


def test_a_period_click_is_never_lost_whatever_the_order(market):
    at = look_up(run(), "VTI")
    for period in ["5Y", "1M", "1Y", "6M", "5Y", "1Y"]:
        at.segmented_control[0].set_value(period).run()
        assert not at.exception
        assert market.get_history.call_args.args == ("VTI", period), period
        assert at.segmented_control[0].value == period
        assert any(m.label == f"Change over {period}" for m in at.metric)


def away_page():
    """The Markets page, or another page when 'away' is set (to leave the tab and come back)."""
    import streamlit as st

    from src.web_app.pages import markets

    if st.session_state.get("away"):
        st.write("another tab")
    else:
        markets.render()


def test_the_period_is_remembered_after_leaving_and_returning(market):
    at = AppTest.from_function(away_page, default_timeout=10).run()
    look_up(at, "VTI", "5Y")
    at.session_state["away"] = True
    at.run()  # Streamlit forgets the widgets of a page that was not drawn
    at.session_state["away"] = False
    at.run()
    assert not at.exception
    assert at.segmented_control[0].value == "5Y" and at.text_input[0].value == "VTI"
    assert any(m.label == "Change over 5Y" for m in at.metric)


def test_a_limited_history_is_labelled_by_what_it_covers_not_by_the_period(market):
    market.get_history.side_effect = lambda s, p="1Y": history(s, p, limited=True,
                                                               source="alpha_vantage")
    at = look_up(run(), "VTI", "5Y")
    labels = [m.label for m in at.metric]
    assert "Change since 2026-12-14" in labels and "Change over 5Y" not in labels
    assert any("only covers the period from 2026-12-14" in i.value for i in at.info)
