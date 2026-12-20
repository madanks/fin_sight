"""Market tools for the model: results, error translation, and the full tool-calling loop."""

import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from src.core.config import CONFIG_PATH, build_settings
from src.core.llm import LLMClient
from src.core.tooling import ToolRegistry
from src.tools.budget import CallBudget
from src.tools.cache import Cache
from src.tools.market_data import MarketData
from src.tools.market_providers import ProviderError, SymbolNotFound
from src.tools.market_tools import build_market_tools, history_result, quote_result
from src.tools.market_types import Bar, History, Quote


class Fake:
    name, uses_budget, available = "yfinance", False, True

    def __init__(self, error=None):
        self.error = error

    def quote(self, symbol):
        if self.error:
            raise self.error
        return Quote(symbol, 110.0, 100.0, "USD", "yfinance")

    def history(self, symbol, period):
        if self.error:
            raise self.error
        # Daily closes, except a 5Y history, which is weekly (like the real provider's).
        step = 7 if period == "5Y" else 1
        days = [date(2026, 1, 2) + timedelta(days=step * i) for i in range(3)]
        bars = [Bar(d.isoformat(), c) for d, c in zip(days, (100.0, 130.0, 110.0), strict=True)]
        return History(symbol, period, bars, "yfinance")


def registry(tmp_path, error=None):
    cache = Cache(tmp_path / "c.db", ttl_seconds=1800)
    budget = CallBudget(tmp_path / "u.db", "alpha_vantage", 25, today=lambda: date(2026, 12, 18))
    return ToolRegistry(build_market_tools(MarketData([Fake(error)], cache, budget)))


def test_two_tools_with_clear_schemas(tmp_path):
    reg = registry(tmp_path)
    assert reg.names == ["get_stock_quote", "get_price_history"]
    history = reg.schemas()[1]["function"]["parameters"]
    assert history["properties"]["period"]["enum"] == ["1M", "6M", "1Y", "5Y"]
    assert history["required"] == ["symbol"]


def test_quote_result_has_ready_made_numbers_and_freshness(tmp_path):
    out = registry(tmp_path).execute("get_stock_quote", '{"symbol": "aapl"}')
    data = json.loads(out.content)
    assert out.ok
    assert data["symbol"] == "AAPL" and data["price"] == 110.0
    assert data["change"] == 10.0 and data["change_percent"] == 10.0
    assert data["source"] == "Yahoo Finance" and data["data_as_of"].startswith("as of")
    assert data["warning"] is None and "not advice" in data["note"]


def test_history_result_is_a_summary_computed_in_python(tmp_path):
    out = registry(tmp_path).execute("get_price_history", '{"symbol": "AAPL", "period": "6M"}')
    data = json.loads(out.content)
    assert (data["first_close"], data["last_close"]) == (100.0, 110.0)
    assert data["change_percent"] == 10.0
    assert data["high"] == {"date": "2026-01-03", "close": 130.0}
    assert data["low"] == {"date": "2026-01-02", "close": 100.0}
    assert data["data_points"] == 3 and data["interval"] == "daily"
    assert "bars" not in data  # the full series is never sent to the model


def test_history_defaults_to_one_year_and_five_years_is_weekly(tmp_path):
    reg = registry(tmp_path)
    assert json.loads(reg.execute("get_price_history", '{"symbol": "A"}').content)["period"] == "1Y"
    five = json.loads(reg.execute("get_price_history", '{"symbol": "A", "period": "5Y"}').content)
    assert five["interval"] == "weekly"


def test_bad_period_is_an_invalid_argument(tmp_path):
    out = registry(tmp_path).execute("get_price_history", '{"symbol": "A", "period": "10Y"}')
    assert not out.ok and out.error == "invalid_arguments" and "period" in out.content


def test_bad_ticker_message_reaches_the_model(tmp_path):
    out = registry(tmp_path).execute("get_stock_quote", '{"symbol": "$$$"}')
    assert not out.ok and out.error == "tool_error" and "ticker" in out.content


def test_unknown_symbol_and_outage_give_different_messages(tmp_path):
    missing = registry(tmp_path, SymbolNotFound("x")).execute("get_stock_quote", '{"symbol":"ZZ"}')
    down = registry(tmp_path, ProviderError("x")).execute("get_stock_quote", '{"symbol":"ZZ"}')
    assert "Check that the symbol is correct" in missing.content
    assert "try again" in down.content


def test_stale_and_limited_data_carry_a_warning():
    stale = Quote("A", 1.0, None, None, "yfinance", fetched_at=1.0, age_seconds=9000, stale=True)
    assert "out of date" in quote_result(stale)["warning"]
    limited = History("A", "1Y", [Bar("2026-07-30", 1.0), Bar("2026-12-01", 2.0)], "alpha_vantage",
                      limited=True)
    assert "2026-07-30" in history_result(limited)["warning"]
    assert quote_result(stale)["change_percent"] is None  # no previous close, no invented change


# ---------- the whole loop with a fake model ----------


def reply_tool(call_id, name, args):
    function = SimpleNamespace(name=name, arguments=json.dumps(args))
    call = SimpleNamespace(id=call_id, function=function)
    msg = SimpleNamespace(content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def reply_text(text):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def test_model_asks_for_a_quote_and_answers_from_the_result(tmp_path):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    fake = MagicMock()
    fake.chat.completions.create.side_effect = [
        reply_tool("c1", "get_stock_quote", {"symbol": "AAPL"}),
        reply_text("AAPL is $110.00."),
    ]
    llm = LLMClient(build_settings(raw, env={}), client=fake)
    run = llm.complete_with_tools([{"role": "user", "content": "AAPL?"}], registry(tmp_path))
    assert run.answer == "AAPL is $110.00." and run.calls[0].ok
    sent = fake.chat.completions.create.call_args_list[1].kwargs["messages"][-1]
    assert sent["role"] == "tool" and json.loads(sent["content"])["price"] == 110.0


@pytest.mark.parametrize("name", ["get_stock_quote", "get_price_history"])
def test_every_tool_description_tells_the_model_when_to_use_it(tmp_path, name):
    schema = next(s for s in registry(tmp_path).schemas() if s["function"]["name"] == name)
    assert len(schema["function"]["description"]) > 40
