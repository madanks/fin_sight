"""MCP: the server's tools, the client's fallback rules, ids across the process boundary."""

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from mcp.shared.memory import create_connected_server_and_client_session

from src.core.config import CONFIG_PATH, ConfigError, build_settings
from src.core.tooling import Tool, ToolRegistry
from src.core.tracing import scrub
from src.tools import mcp_client as mc
from src.tools import mcp_server as ms
from src.tools.budget import CallBudget
from src.tools.cache import Cache
from src.tools.market_data import MarketData
from src.tools.market_providers import SymbolNotFound
from src.tools.market_tools import build_market_tools
from src.tools.market_types import Bar, History, Quote
from src.utils.logging import call_context, session_context, setup_logging


class Fake:
    name, uses_budget, available = "yfinance", False, True

    def __init__(self, error=None):
        self.error = error
        self.calls = 0

    def quote(self, symbol):
        self.calls += 1
        if self.error:
            raise self.error
        return Quote(symbol, 110.0, 100.0, "USD", "yfinance")

    def history(self, symbol, period):
        self.calls += 1
        if self.error:
            raise self.error
        days = [date(2026, 1, 2) + timedelta(days=i) for i in range(3)]
        bars = [Bar(d.isoformat(), c) for d, c in zip(days, (100.0, 130.0, 110.0), strict=True)]
        return History(symbol, period, bars, "yfinance")


def market(tmp_path, error=None):
    cache = Cache(tmp_path / "c.db", ttl_seconds=1800)
    budget = CallBudget(tmp_path / "u.db", "alpha_vantage", 25, today=lambda: date(2026, 12, 18))
    provider = Fake(error)
    return MarketData([provider], cache, budget), provider


def memory_connect(server):
    """A connection factory that talks to ``server`` in this process, with no subprocess."""
    @asynccontextmanager
    async def connect():
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            yield session

    return connect


def client_for(tmp_path, error=None, **kw):
    mkt, provider = market(tmp_path, error)
    client = mc.McpMarketClient(memory_connect(ms.build_server(mkt)), **kw)
    return client, mkt, provider


def direct_text(mkt, name, **args):
    registry = ToolRegistry(build_market_tools(mkt))
    return registry.execute(name, json.dumps(args)).content


@pytest.fixture(autouse=True)
def logs(tmp_path):
    setup_logging("INFO", tmp_path / "t.log")
    return tmp_path / "t.log"


# ---------- the server ----------


def run(coro):
    return asyncio.run(coro)


def test_the_server_offers_exactly_the_two_market_tools_with_clear_schemas(tmp_path):
    mkt, _ = market(tmp_path)
    server = ms.build_server(mkt)

    async def go():
        async with create_connected_server_and_client_session(server._mcp_server) as c:
            return (await c.list_tools()).tools

    tools = {t.name: t for t in run(go())}
    direct = {t.name: t for t in build_market_tools(mkt)}
    assert set(tools) == {"get_stock_quote", "get_price_history"}
    assert tools["get_price_history"].inputSchema["properties"]["period"]["enum"] == [
        "1M", "6M", "1Y", "5Y"
    ]
    assert tools["get_stock_quote"].inputSchema["required"] == ["symbol"]
    for name, tool in tools.items():
        assert tool.description == direct[name].description


def test_a_call_through_the_server_returns_the_same_text_as_the_direct_tool(tmp_path):
    client, mkt, _ = client_for(tmp_path)

    def figures(text):  # the freshness label differs between a live and a cached answer
        return {k: v for k, v in json.loads(text).items() if k not in ("data_as_of", "notice")}

    try:
        quote = client.call("get_stock_quote", {"symbol": "aapl"})
        assert figures(quote) == figures(direct_text(mkt, "get_stock_quote", symbol="aapl"))
        history = client.call("get_price_history", {"symbol": "AAPL", "period": "6M"})
        assert figures(history) == figures(
            direct_text(mkt, "get_price_history", symbol="AAPL", period="6M"))
    finally:
        client.close()


def test_the_servers_answers_share_the_apps_cache(tmp_path):
    client, _, provider = client_for(tmp_path)
    try:
        client.call("get_stock_quote", {"symbol": "AAPL"})
        client.call("get_stock_quote", {"symbol": "AAPL"})
    finally:
        client.close()
    assert provider.calls == 1  # the second one came from the cache


def test_a_tool_failure_reaches_the_client_as_a_plain_message(tmp_path):
    client, _, _ = client_for(tmp_path, error=SymbolNotFound("NOPE"))
    try:
        with pytest.raises(mc.McpToolFailure) as exc:
            client.call("get_stock_quote", {"symbol": "NOPE"})
        assert "Error executing tool" not in str(exc.value) and str(exc.value)
        with pytest.raises(mc.McpToolFailure):  # not a connection problem: still connected
            client.call("get_stock_quote", {"symbol": "bad symbol!!"})
    finally:
        client.close()


def test_a_crashing_tool_shows_the_model_no_internals_and_is_logged(tmp_path, logs):
    mkt = MagicMock()
    mkt.get_quote.side_effect = RuntimeError("secret internals sk-12345")
    client = mc.McpMarketClient(memory_connect(ms.build_server(mkt)))
    try:
        with pytest.raises(mc.McpToolFailure) as exc:
            client.call("get_stock_quote", {"symbol": "AAPL"})
    finally:
        client.close()
    assert str(exc.value) == ms.GENERIC_FAILURE and "secret" not in str(exc.value)
    assert "mcp tool crashed tool=get_stock_quote" in logs.read_text()


def test_the_server_logs_under_the_ids_the_client_sent(tmp_path, logs):
    client, _, _ = client_for(tmp_path)
    try:
        with session_context("sess1234"), call_context("call5678"):
            client.call("get_stock_quote", {"symbol": "AAPL"})
    finally:
        client.close()
    lines = [x for x in logs.read_text().splitlines() if "mcp tool call" in x]
    assert lines and all("| sess1234 | call5678 |" in x for x in lines)


@pytest.mark.parametrize("bad", ["x | y | forged", "a\nb", "", "z" * 80, 123])
def test_ids_that_are_not_ids_are_ignored(bad):
    meta = SimpleNamespace(session_id=bad, call_id=bad)
    assert ms._id_from(meta, "session_id") is None and ms._id_from(meta, "call_id") is None
    assert ms._id_from(None, "call_id") is None
    assert ms._id_from(SimpleNamespace(call_id="abc-123_X"), "call_id") == "abc-123_X"


def test_the_servers_own_log_lines_hold_no_price_and_no_provider_message(tmp_path, logs):
    client, _, _ = client_for(tmp_path)
    try:
        client.call("get_stock_quote", {"symbol": "AAPL"})
    finally:
        client.close()
    mine = [x for x in logs.read_text().splitlines() if "mcp tool call" in x]
    assert mine and not any(w in " ".join(mine) for w in ("110", "AAPL", "Yahoo"))


# ---------- the client ----------


def test_several_threads_can_call_at_once(tmp_path):
    client, mkt, _ = client_for(tmp_path)
    results, errors = [], []

    def worker(sym):
        try:
            results.append(client.call("get_stock_quote", {"symbol": sym}))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(s,))
                   for s in ("AAPL", "MSFT", "VTI", "QQQ", "SPY", "IBM")]
        [t.start() for t in threads]
        [t.join(15) for t in threads]
    finally:
        client.close()
    assert not errors and len(results) == 6
    symbols = {json.loads(r)["symbol"] for r in results}
    assert symbols == {"AAPL", "MSFT", "VTI", "QQQ", "SPY", "IBM"}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_server_that_will_not_start_means_fallback_then_a_quiet_period_then_a_retry():
    attempts = []
    clock = Clock()

    @asynccontextmanager
    async def broken():
        attempts.append(1)
        raise OSError("no such file")
        yield  # pragma: no cover

    client = mc.McpMarketClient(broken, retry_after=60, start_timeout=5, clock=clock)
    with pytest.raises(mc.McpUnavailable) as first:
        client.call("get_stock_quote", {"symbol": "AAPL"})
    assert str(first.value) == "OSError"
    with pytest.raises(mc.McpUnavailable) as second:  # inside the quiet period: no new attempt
        client.call("get_stock_quote", {"symbol": "AAPL"})
    assert "cooling down" in str(second.value) and len(attempts) == 1
    clock.now += 61
    with pytest.raises(mc.McpUnavailable):
        client.call("get_stock_quote", {"symbol": "AAPL"})
    assert len(attempts) == 2


def test_a_server_that_never_says_hello_times_out():
    @asynccontextmanager
    async def silent():
        await asyncio.sleep(60)
        yield None  # pragma: no cover

    client = mc.McpMarketClient(silent, start_timeout=0.3)
    started = time.perf_counter()
    with pytest.raises(mc.McpUnavailable) as exc:
        client.call("get_stock_quote", {"symbol": "AAPL"})
    assert str(exc.value) == "timeout" and time.perf_counter() - started < 8


class FlakySession:
    def __init__(self, fail):
        self.fail = fail

    async def call_tool(self, name, arguments, read_timeout_seconds=None, meta=None):
        if self.fail == "hang":
            await asyncio.sleep(60)
        raise ConnectionResetError("server went away")


def test_a_server_that_dies_mid_run_means_fallback_and_then_recovery(tmp_path):
    mkt, _ = market(tmp_path)
    good = memory_connect(ms.build_server(mkt))
    state = {"broken": True}
    clock = Clock()

    @asynccontextmanager
    async def connect():
        if state["broken"]:
            yield FlakySession("die")
        else:
            async with good() as session:
                yield session

    client = mc.McpMarketClient(connect, retry_after=30, clock=clock)
    try:
        with pytest.raises(mc.McpUnavailable) as exc:
            client.call("get_stock_quote", {"symbol": "AAPL"})
        assert str(exc.value) == "ConnectionResetError"
        state["broken"] = False
        with pytest.raises(mc.McpUnavailable):  # still in the quiet period
            client.call("get_stock_quote", {"symbol": "AAPL"})
        clock.now += 31
        assert json.loads(client.call("get_stock_quote", {"symbol": "AAPL"}))["symbol"] == "AAPL"
    finally:
        client.close()


def test_a_call_that_never_returns_is_given_up_on(monkeypatch):
    monkeypatch.setattr(mc, "_RESULT_SLACK", 0.2)

    @asynccontextmanager
    async def connect():
        yield FlakySession("hang")

    client = mc.McpMarketClient(connect, call_timeout=0.2)
    try:
        started = time.perf_counter()
        with pytest.raises(mc.McpUnavailable):
            client.call("get_stock_quote", {"symbol": "AAPL"})
        assert time.perf_counter() - started < 5
    finally:
        client.close()


def test_close_stops_the_background_thread(tmp_path):
    client, _, _ = client_for(tmp_path)
    client.call("get_stock_quote", {"symbol": "AAPL"})
    thread = client._thread
    assert thread.is_alive()
    client.close()
    assert not thread.is_alive() and client._session is None


def test_the_client_log_lines_carry_the_ids_and_no_symbol_or_price(tmp_path, logs):
    client, _, _ = client_for(tmp_path)
    try:
        with session_context("sess1234"), call_context("call5678"):
            client.call("get_stock_quote", {"symbol": "AAPL"})
    finally:
        client.close()
    mine = [x for x in logs.read_text().splitlines() if "mcp client call" in x]
    assert mine and all("| sess1234 | call5678 |" in x for x in mine)
    assert not any(w in " ".join(mine) for w in ("AAPL", "110", "Yahoo"))


# ---------- the tools, routed through MCP ----------


def tools_and_registry(tmp_path, client, error=None):
    mkt, provider = market(tmp_path, error)
    direct = build_market_tools(mkt)
    return ToolRegistry(mc.route_through_mcp(direct, client)), mkt, provider


def test_routing_keeps_names_and_schemas_and_uses_the_server_when_it_is_there(tmp_path):
    (tmp_path / "srv").mkdir()
    (tmp_path / "app").mkdir()
    client, _, server_provider = client_for(tmp_path / "srv")
    app_mkt, app_provider = market(tmp_path / "app")
    registry = ToolRegistry(mc.route_through_mcp(build_market_tools(app_mkt), client))
    plain = ToolRegistry(build_market_tools(app_mkt))
    try:
        assert registry.names == plain.names and registry.schemas() == plain.schemas()
        out = registry.execute("get_stock_quote", '{"symbol": "AAPL"}')
        assert out.ok and json.loads(out.content)["price"] == 110.0
        assert app_provider.calls == 0  # the app's own provider was not touched
        assert server_provider.calls == 1
    finally:
        client.close()


def test_routing_falls_back_to_the_direct_tool_when_the_server_is_unavailable(tmp_path, logs):
    @asynccontextmanager
    async def broken():
        raise OSError("nope")
        yield  # pragma: no cover

    client = mc.McpMarketClient(broken)
    registry, _, provider = tools_and_registry(tmp_path, client)
    out = registry.execute("get_stock_quote", '{"symbol": "AAPL"}')
    assert out.ok and json.loads(out.content)["price"] == 110.0 and provider.calls == 1
    text = logs.read_text()
    assert "mcp fallback tool=get_stock_quote transport=direct reason=OSError" in text
    assert "AAPL" not in " ".join(x for x in text.splitlines() if "mcp fallback" in x)


def test_a_symbol_the_server_rejects_is_reported_to_the_model_not_retried_directly(tmp_path):
    (tmp_path / "srv").mkdir()
    (tmp_path / "app").mkdir()
    client, _, _ = client_for(tmp_path / "srv", error=SymbolNotFound("NOPE"))
    app_mkt, app_provider = market(tmp_path / "app")
    registry = ToolRegistry(mc.route_through_mcp(build_market_tools(app_mkt), client))
    try:
        out = registry.execute("get_stock_quote", '{"symbol": "NOPE"}')
    finally:
        client.close()
    assert not out.ok and out.error == "tool_error" and "Error executing" not in out.content
    assert app_provider.calls == 0


def test_the_trace_step_records_the_transport_and_survives_the_scrub_filter():
    kept = scrub({"transport": "direct_fallback", "reason": "timeout", "ok": True,
                  "tool_name": "get_stock_quote"})
    assert kept == {"transport": "direct_fallback", "reason": "timeout", "ok": True,
                    "tool_name": "get_stock_quote"}


def test_the_market_agent_uses_the_client_it_is_given(tmp_path):
    from src.agents.market_agent import MarketAgent

    class Remote:
        def __init__(self):
            self.calls = []

        def call(self, name, arguments):
            self.calls.append((name, arguments))
            return json.dumps({"symbol": "AAPL", "price": 1.0})

    remote = Remote()
    mkt, provider = market(tmp_path)
    s = build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})
    agent = MarketAgent(s, llm=MagicMock(), market=mkt, mcp_client=remote)
    out = agent._registry.execute("get_price_history", '{"symbol": "AAPL", "period": "1M"}')
    assert out.ok and remote.calls == [("get_price_history", {"symbol": "AAPL", "period": "1M"})]
    assert provider.calls == 0
    plain = MarketAgent(s, llm=MagicMock(), market=mkt)
    assert plain._registry.execute("get_stock_quote", '{"symbol": "AAPL"}').ok
    assert provider.calls == 1


# ---------- settings ----------


def raw():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_mcp_settings_come_from_the_config_file():
    s = build_settings(raw(), env={})
    assert s.mcp.enabled is True and s.mcp.retry_after_seconds == 60
    r = raw()
    r["mcp"] = {"enabled": False, "start_timeout_seconds": 3, "call_timeout_seconds": 7,
                "retry_after_seconds": 9}
    s = build_settings(r, env={})
    assert (s.mcp.enabled, s.mcp.start_timeout_seconds, s.mcp.call_timeout_seconds,
            s.mcp.retry_after_seconds) == (False, 3.0, 7.0, 9.0)
    r.pop("mcp")
    assert build_settings(r, env={}).mcp.enabled is False


@pytest.mark.parametrize("key", ["start_timeout_seconds", "call_timeout_seconds",
                                 "retry_after_seconds"])
def test_a_zero_timeout_is_rejected(key):
    r = raw()
    r["mcp"] = {"enabled": True, key: 0}
    with pytest.raises(ConfigError):
        build_settings(r, env={})


def test_the_client_is_only_built_when_enabled():
    on = build_settings(raw(), env={})
    assert mc.McpMarketClient.from_settings(on) is not None
    r = raw()
    r["mcp"] = {"enabled": False}
    assert mc.McpMarketClient.from_settings(build_settings(r, env={})) is None


def test_tool_is_a_plain_dataclass_so_wrapping_keeps_every_other_field(tmp_path):
    mkt, _ = market(tmp_path)
    original = build_market_tools(mkt)
    wrapped = mc.route_through_mcp(original, MagicMock())
    for a, b in zip(original, wrapped, strict=True):
        assert isinstance(b, Tool) and (a.name, a.description, a.args_model) == (
            b.name, b.description, b.args_model)
        assert a.run is not b.run


def test_the_server_gets_the_data_folder_and_the_backup_key_but_not_the_other_keys(monkeypatch):
    from src.tools.mcp_client import server_params

    monkeypatch.setenv("FINSIGHT_DATA_DIR", "/data")
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "av-key")
    monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
    monkeypatch.setenv("PINECONE_API_KEY", "pc-key")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-key")
    params = server_params()
    assert params.env["FINSIGHT_DATA_DIR"] == "/data"
    assert params.env["ALPHA_VANTAGE_API_KEY"] == "av-key"
    assert {"OPENAI_API_KEY", "PINECONE_API_KEY", "LANGSMITH_API_KEY"}.isdisjoint(params.env)
    assert params.args == ["-m", "src.tools.mcp_server"]


def test_unset_settings_are_not_passed_as_empty_values(monkeypatch):
    from src.tools.mcp_client import server_params

    monkeypatch.delenv("FINSIGHT_DATA_DIR", raising=False)
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "")
    env = server_params().env
    assert "FINSIGHT_DATA_DIR" not in env and "ALPHA_VANTAGE_API_KEY" not in env
