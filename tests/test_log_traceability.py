"""Checks that logging is useful for tracing and does not leak private data."""

import logging
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from openai import AuthenticationError

from src.agents.qa_agent import FINANCE_QA, QAAgent
from src.core.config import CONFIG_PATH, build_settings
from src.core.llm import LLMClient
from src.core.profile import ProfileStore
from src.rag.chunker import Chunk
from src.rag.citations import check_citations
from src.rag.retriever import Retrieval
from src.rag.vector_store import SearchHit
from src.tools.budget import CallBudget
from src.tools.cache import Cache
from src.tools.market_data import MarketData
from src.tools.market_providers import AlphaVantageProvider, ProviderError
from src.tools.market_types import Quote
from src.utils.log_trace import trace
from src.utils.logging import (
    NO_ID,
    call_context,
    current_call_id,
    current_session_id,
    session_context,
    setup_logging,
)

try:
    import httpx
except ImportError:  # pragma: no cover
    import httpx2 as httpx


def settings():
    return build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})


@pytest.fixture
def log_file(tmp_path):
    """Real logging setup writing to a file; handlers and level are restored afterwards."""
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    path = tmp_path / "logs" / "finsight.log"
    setup_logging("DEBUG", path)
    yield path
    for handler in root.handlers[:]:
        if handler not in before:
            handler.close()
            root.removeHandler(handler)
    root.setLevel(level)


def lines(path):
    for handler in logging.getLogger().handlers:
        handler.flush()
    return path.read_text(encoding="utf-8").splitlines()


# ---------- request ids and the log file ----------


def test_call_context_sets_nests_and_resets():
    assert current_call_id() == NO_ID
    with call_context() as outer:
        assert len(outer) == 8 and current_call_id() == outer
        with call_context() as inner:
            assert inner == outer  # nested work stays under the same call
        with call_context(new=True) as separate:
            assert separate != outer and current_call_id() == separate
        with call_context("custom01") as explicit:
            assert explicit == "custom01"
        assert current_call_id() == outer
    assert current_call_id() == NO_ID


def test_session_context_sets_and_resets():
    assert current_session_id() == NO_ID
    with session_context("sess0001"):
        assert current_session_id() == "sess0001"
        with call_context("call0001"):
            assert current_session_id() == "sess0001"  # a call does not change the session
    assert current_session_id() == NO_ID


def test_log_lines_carry_session_and_call_ids_and_go_to_the_file(log_file):
    log = logging.getLogger("finsight.test")
    log.info("outside")
    with session_context("sess0001"), call_context("call0001"):
        log.info("inside event key=value")
    out, inside = lines(log_file)[-2:]
    assert "| INFO    | - | - | finsight.test | outside" in out
    assert "| INFO    | sess0001 | call0001 | finsight.test | inside event key=value" in inside


def test_setup_is_idempotent_for_the_file_handler(log_file):
    before = len(logging.getLogger().handlers)
    setup_logging("INFO", log_file)
    setup_logging("INFO", log_file)
    assert len(logging.getLogger().handlers) == before


# ---------- the Q&A agent: one id per question, no private text ----------


def chunk(i=0):
    return Chunk(f"a{i}-0", f"a{i}", "Roth IRA basics", "retirement", "beginner",
                 "https://irs.gov/roth", "Roth text.", "Limits")


def make_agent(hits, reply="Roth uses after-tax money [1]."):
    llm, retriever = MagicMock(), MagicMock()
    llm.complete.return_value = reply
    retriever.retrieve.return_value = Retrieval(hits)
    return QAAgent(FINANCE_QA, settings(), llm=llm, retriever=retriever)


def ids_of(line):
    parts = line.split(" | ", 5)
    return parts[2], parts[3]


def test_a_question_is_traced_under_one_call_id(log_file):
    agent = make_agent([SearchHit(chunk(), 0.8)])
    with session_context("sess0001"):
        response = agent.answer("What is a Roth IRA?")
    mine = [ln for ln in lines(log_file) if "agent=finance_qa" in ln]
    assert {ids_of(ln) for ln in mine} == {("sess0001", response.call_id)}
    assert len(response.call_id) == 8 and response.call_id != NO_ID
    text = "\n".join(mine)
    for event in ("question received", "citations", "answered"):
        assert event in text


def test_every_question_gets_its_own_call_id_but_shares_the_session(log_file):
    agent = make_agent([SearchHit(chunk(), 0.8)])
    with session_context("sess0001"), call_context():  # like a page run
        first = agent.answer("What is a Roth IRA?")
        second = agent.answer("And a traditional IRA?")
        page_run = current_call_id()
    assert len({first.call_id, second.call_id, page_run}) == 3  # all different
    answered = [ids_of(ln) for ln in lines(log_file) if "answered agent" in ln]
    assert answered == [("sess0001", first.call_id), ("sess0001", second.call_id)]


def test_calls_made_inside_a_question_share_its_call_id(log_file, tmp_path):
    md = MarketData([Provider("yfinance")], Cache(tmp_path / "c.db", 60))
    with session_context("sess0001"), call_context(new=True) as call:
        md.get_quote("AAPL")
    market_lines = [ln for ln in lines(log_file) if "market served" in ln]
    assert [ids_of(ln) for ln in market_lines] == [("sess0001", call)]


# ---------- the trace tool ----------


def test_trace_finds_one_call_or_a_whole_session(log_file):
    log = logging.getLogger("finsight.test")
    with session_context("sessAAAA"):
        with call_context("callAAAA"):
            log.info("first call")
        with call_context("callBBBB"):
            log.info("second call")
    with session_context("sessCCCC"), call_context("callCCCC"):
        log.info("someone else")
    one_call = list(trace("callAAAA", log_file))
    assert len(one_call) == 1 and "first call" in one_call[0]
    session = list(trace("sessAAAA", log_file))
    assert [ln.rsplit(" | ", 1)[1] for ln in session] == ["first call", "second call"]
    assert list(trace("nope0000", log_file)) == []


def test_trace_keeps_tracebacks_with_their_record(log_file):
    log = logging.getLogger("finsight.test")
    with call_context("callERR1"):
        try:
            raise ValueError("kaboom")
        except ValueError:
            log.exception("it failed")
    with call_context("callOK02"):
        log.info("fine")
    out = list(trace("callERR1", log_file))
    assert "it failed" in out[0] and any("Traceback" in ln for ln in out)
    assert out[-1].strip().endswith("ValueError: kaboom")
    assert not any("fine" in ln for ln in out)


def test_trace_reads_rotated_files_oldest_first(tmp_path):
    base = tmp_path / "finsight.log"
    row = "2026-12-18 10:00:0{n},000 | INFO    | sessAAAA | call{n}000 | m | event {n}\n"
    (tmp_path / "finsight.log.2").write_text(row.format(n=1))
    (tmp_path / "finsight.log.1").write_text(row.format(n=2))
    base.write_text(row.format(n=3))
    assert [ln[-7:] for ln in trace("sessAAAA", base)] == ["event 1", "event 2", "event 3"]
    assert list(trace("sessAAAA", tmp_path / "missing.log")) == []


def test_question_text_is_only_logged_at_debug(log_file):
    secret = "my account number is 12345678 what is a Roth IRA"
    make_agent([SearchHit(chunk(), 0.8)]).answer(secret)
    info_and_up = [ln for ln in lines(log_file) if "| DEBUG" not in ln]
    assert all("12345678" not in ln for ln in info_and_up)
    assert any("chars=" in ln for ln in info_and_up)
    assert any("question preview" in ln and "12345678" in ln for ln in lines(log_file))


def test_failures_are_logged_with_a_traceback(caplog):
    agent = make_agent([SearchHit(chunk(), 0.8)])
    agent._llm.complete.side_effect = RuntimeError("boom")
    with caplog.at_level(logging.INFO):
        agent.answer("What is a Roth IRA?")
    failed = [r for r in caplog.records if "agent failed" in r.getMessage()]
    assert failed and failed[0].exc_info is not None and failed[0].levelno == logging.ERROR


def test_no_match_and_rejected_input_are_logged(caplog):
    with caplog.at_level(logging.INFO):
        make_agent([]).answer("zzz unknown topic")
        make_agent([]).answer("   ")
    text = caplog.text
    assert "no relevant passages" in text and "question rejected" in text


def test_invalid_citations_are_logged_as_warnings(caplog):
    with caplog.at_level(logging.WARNING):
        check_citations("Fact [9] and [1].", 2)
    assert "invalid citations removed numbers=9 passages=2" in caplog.text


# ---------- privacy ----------


def test_profile_logs_use_ids_never_names_or_goals(caplog, tmp_path):
    store = ProfileStore(tmp_path / "p.db")
    with caplog.at_level(logging.DEBUG):
        p = store.create("Secret Sam", "beginner", ["Buy a yacht for Dana"], "growth")
        store.update(p.id, name="Another Name", goals=["Private goal"])
        store.delete(p.id)
    assert "profile created id=" in caplog.text and "profile deleted" in caplog.text
    for private in ("Secret Sam", "yacht", "Dana", "Another Name", "Private goal"):
        assert private not in caplog.text


def test_llm_errors_log_only_the_type_not_the_message(caplog):
    fake = MagicMock()
    resp = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com"))
    fake.chat.completions.create.side_effect = AuthenticationError(
        "Incorrect API key provided: sk-SECRET123", response=resp, body=None
    )
    with caplog.at_level(logging.DEBUG), pytest.raises(AuthenticationError):
        LLMClient(settings(), client=fake).complete([{"role": "user", "content": "hi"}])
    assert "llm call failed for good error=AuthenticationError" in caplog.text
    assert "sk-SECRET123" not in caplog.text


def test_llm_success_logs_model_timing_and_token_usage(caplog):
    fake = MagicMock()
    fake.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
    )
    with caplog.at_level(logging.INFO):
        LLMClient(settings(), client=fake).complete([{"role": "user", "content": "SECRET PROMPT"}])
    assert "prompt_tokens=120 completion_tokens=30 messages=1" in caplog.text
    assert "SECRET PROMPT" not in caplog.text


# ---------- market tools ----------


class Provider:
    def __init__(self, name, fail=False, uses_budget=False):
        self.name, self.fail, self.uses_budget, self.available = name, fail, uses_budget, True

    def quote(self, symbol):
        if self.fail:
            raise ProviderError("down")
        return Quote(symbol, 10.0, 9.0, "USD", self.name)


def market(tmp_path, providers, limit=25):
    cache = Cache(tmp_path / "c.db", ttl_seconds=1800)
    budget = CallBudget(tmp_path / "u.db", "alpha_vantage", limit, today=lambda: date(2026, 12, 18))
    return MarketData(providers, cache, budget)


def test_market_requests_log_source_origin_and_fallback(caplog, tmp_path):
    backup = Provider("alpha_vantage", uses_budget=True)
    md = market(tmp_path, [Provider("yfinance", fail=True), backup])
    with caplog.at_level(logging.DEBUG):
        md.get_quote("AAPL")
        md.get_quote("AAPL")
    text = caplog.text
    assert "provider failed name=yfinance kind=quote symbol=AAPL" in text
    assert "budget reserved provider=alpha_vantage used=1 limit=25" in text
    assert "market served kind=quote symbol=AAPL source=alpha_vantage origin=live" in text
    assert "fallback=True" in text and "origin=cache" in text
    assert "cache hit key=quote:AAPL" in text


def test_exhausted_budget_and_unavailable_data_are_logged(caplog, tmp_path):
    md = market(tmp_path, [Provider("alpha_vantage", uses_budget=True)], limit=0)
    with caplog.at_level(logging.INFO), pytest.raises(Exception):  # noqa: B017
        md.get_quote("AAPL")
    assert "budget refused provider=alpha_vantage" in caplog.text
    assert "provider skipped name=alpha_vantage reason=daily_limit" in caplog.text
    assert "market data unavailable kind=quote symbol=AAPL" in caplog.text


def test_stale_data_is_a_warning(caplog, tmp_path):
    md = market(tmp_path, [Provider("yfinance")])
    md.get_quote("AAPL")
    md._providers[0].fail = True
    md._cache.ttl_seconds = 0.000001  # make the saved entry count as old
    with caplog.at_level(logging.WARNING):
        md.get_quote("AAPL")
    assert any(r.levelno == logging.WARNING and "serving stale data" in r.getMessage()
               for r in caplog.records)


def test_api_key_never_appears_in_market_logs(caplog, tmp_path):
    def boom(url):
        raise RuntimeError(f"cannot reach {url}")  # a careless library would include the URL

    provider = AlphaVantageProvider("SUPERSECRETKEY", fetch_json=boom)
    md = market(tmp_path, [provider])
    with caplog.at_level(logging.DEBUG), pytest.raises(Exception):  # noqa: B017
        md.get_quote("AAPL")
    assert "SUPERSECRETKEY" not in caplog.text
    assert "provider failed name=alpha_vantage" in caplog.text
    assert "error=RuntimeError" in caplog.text


def test_trace_many_merges_the_apps_log_and_the_mcp_servers_log_by_time(tmp_path):
    from src.utils.log_trace import trace_many

    app = tmp_path / "finsight.log"
    server = tmp_path / "mcp_server.log"
    app.write_text(
        "2026-12-24 10:00:00,100 | INFO    | s1 | c1 | src.app | first\n"
        "2026-12-24 10:00:00,300 | INFO    | s1 | c1 | src.app | third\n"
        "2026-12-24 10:00:00,350 | INFO    | s9 | c9 | src.app | someone else\n"
        "2026-12-24 10:00:00,400 | ERROR   | s1 | c1 | src.app | fifth\nTraceback line\n",
        encoding="utf-8",
    )
    server.write_text(
        "2026-12-24 10:00:00,200 | INFO    | s1 | c1 | src.tools.mcp_server | second\n"
        "2026-12-24 10:00:00,360 | INFO    | s9 | c9 | src.tools.mcp_server | not mine\n"
        "2026-12-24 10:00:00,310 | INFO    | s1 | c1 | src.tools.mcp_server | fourth\n",
        encoding="utf-8",
    )
    lines = list(trace_many("c1", [app, server]))
    assert [x.split(" | ")[-1] for x in lines] == [
        "first", "second", "third", "fourth", "fifth", "Traceback line"
    ]
    assert list(trace_many("s1", [app, server])) == lines  # a session id works the same way
    assert list(trace_many("c1", [tmp_path / "missing.log", app]))  # a missing log is skipped
