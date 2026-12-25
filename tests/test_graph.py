"""The LangGraph pipeline: wiring, short cuts, parallel order, saved chat state, trace privacy."""

import gzip
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import pytest
import yaml
from langgraph.checkpoint.memory import InMemorySaver

from src.core import tracing
from src.core.config import CONFIG_PATH, build_settings
from src.utils.logging import session_context
from src.workflow.orchestrator import AgentAnswer, Orchestrator, Specialist
from src.workflow.router import Route

NAMES = {"finance_qa": "Finance", "market": "Market"}


def settings():
    return build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})


def special(key, text, delay=0.0, order=None):
    def run(question, history, profile, call_id):
        time.sleep(delay)
        if order is not None:
            order.append(key)
        return AgentAnswer(key, NAMES[key], text, grounded=True)

    return Specialist(NAMES[key], "", run)


def build(route, specialists, checkpointer=None, merged="Combined text."):
    router = MagicMock()
    router.route.return_value = route
    llm = MagicMock()
    llm.complete.return_value = merged
    orch = Orchestrator(specialists, settings(), llm=llm, router=router, checkpointer=checkpointer)
    return orch, router, llm


def both(order=None, delays=(0.0, 0.0)):
    return {
        "finance_qa": special("finance_qa", "Finance part.", delays[0], order),
        "market": special("market", "Market part.", delays[1], order),
    }


def test_the_graph_has_one_node_per_step():
    orch, _, _ = build(Route("agents", ("finance_qa",), 0.9), both())
    nodes = set(orch._graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == {"guard", "saved", "route", "specialist", "assemble", "finish"}


def test_a_declined_question_never_reaches_the_router():
    orch, router, _ = build(Route("agents", ("finance_qa",), 0.9), both())
    res = orch.answer("Should I buy Tesla stock today?")
    assert res.kind == "declined" and not router.route.called


def test_a_clarifying_question_skips_every_specialist():
    ran = []
    orch, _, llm = build(Route("clarify", message="Which stock?", confidence=0.4), both(ran))
    res = orch.answer("What about it?")
    assert res.kind == "clarify" and res.answer == "Which stock?"
    assert ran == [] and not llm.complete.called


def test_one_specialist_passes_through_without_a_model_call():
    orch, _, llm = build(Route("agents", ("finance_qa",), 0.9), both())
    res = orch.answer("What is an ETF?")
    assert res.answer == "Finance part." and res.agents == ("finance_qa",)
    assert not llm.complete.called


def test_two_specialists_run_at_the_same_time_and_parts_keep_the_route_order():
    ran = []
    orch, _, _ = build(Route("agents", ("finance_qa", "market"), 0.9),
                       both(ran, delays=(0.3, 0.0)))
    start = time.perf_counter()
    res = orch.answer("What is an ETF and what is VTI at?")
    assert time.perf_counter() - start < 0.55 + 0.3  # one 0.3 s wait, not two in a row
    assert ran == ["market", "finance_qa"]  # the slower first one finished last
    assert [p.agent for p in res.parts] == ["finance_qa", "market"]  # route order, not finish order


def test_a_checkpointer_saves_each_chat_under_its_thread_and_never_adds_old_answers():
    saver = InMemorySaver()
    orch, router, _ = build(Route("agents", ("finance_qa", "market"), 0.9), both(), saver)
    with session_context("chat-one"):
        orch.answer("First question about ETFs and prices")
        router.route.return_value = Route("agents", ("finance_qa",), 0.9)
        second = orch.answer("Second question about ETFs")
    assert len(second.parts) == 1  # the first answer's two parts were not carried over
    saved = orch._graph.get_state({"configurable": {"thread_id": "chat-one"}})
    assert saved.values["response"].answer == "Finance part."


def test_without_a_checkpointer_nothing_is_saved_between_questions():
    orch, _, _ = build(Route("agents", ("finance_qa",), 0.9), both())
    assert orch._checkpointed is False
    assert orch.answer("What is an ETF?").kind == "answer"


# ---------- LangSmith privacy: LangGraph's own spans must not carry text ----------


@pytest.fixture
def capture(monkeypatch):
    bodies: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def _ok(self):
            n = int(self.headers.get("content-length") or 0)
            raw = self.rfile.read(n) if n else b""
            if self.headers.get("content-encoding") == "gzip":
                raw = gzip.decompress(raw)
            bodies.append(raw)
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        do_POST = do_PATCH = do_GET = do_PUT = _ok

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("LANGSMITH_API_KEY", "dummy-key")
    yield bodies
    server.shutdown()
    tracing.set_tracer(None)


def run_two(orch):
    with session_context("sess1234"):
        return orch.answer(
            "QUESTION-ZEBRA what is an ETF and what is VTI at?",
            [{"role": "user", "content": "HISTORY-ZEBRA"}],
        )


def test_graph_spans_are_sent_without_question_answer_or_history_text(capture, monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    s = replace(
        settings(),
        observability=replace(settings().observability, enabled=True),
        secrets=replace(settings().secrets, langsmith_api_key="dummy-key"),
    )
    tracing.set_tracer(tracing.Tracer.from_settings(s))
    assert tracing.get_tracer().active
    specs = {
        "finance_qa": special("finance_qa", "ANSWER-ONE-ZEBRA text"),
        "market": special("market", "ANSWER-TWO-ZEBRA text"),
    }
    orch, _, _ = build(Route("agents", ("finance_qa", "market"), 0.9), specs,
                       merged="COMBINED-ZEBRA text")
    assert run_two(orch).kind == "answer"
    tracing.get_tracer()  # keep the tracer alive until the SDK has flushed
    time.sleep(3)
    sent = b"".join(capture)
    assert b"fan_out" in sent or b"specialist" in sent  # the graph's spans did get sent
    assert b"ZEBRA" not in sent


def test_with_tracing_off_langgraph_sends_nothing_even_if_the_environment_asks(
    capture, monkeypatch
):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")  # someone's shell setting
    tracing.set_tracer(tracing.Tracer())  # the app's own tracer is off
    specs = {
        "finance_qa": special("finance_qa", "ANSWER-ONE-ZEBRA text"),
        "market": special("market", "ANSWER-TWO-ZEBRA text"),
    }
    orch, _, _ = build(Route("agents", ("finance_qa", "market"), 0.9), specs)
    assert run_two(orch).kind == "answer"
    time.sleep(2)
    assert capture == []


# ---------- the checkpointer setting ----------


def test_the_checkpointer_setting_defaults_to_none_and_rejects_unknown_values():
    from src.core.config import ConfigError

    assert settings().workflow.checkpointer == "none"
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["workflow"] = {"checkpointer": "redis"}
    with pytest.raises(ConfigError):
        build_settings(raw, env={})


def test_build_checkpointer_gives_none_memory_or_a_sqlite_file(tmp_path):
    from src.workflow.graph import build_checkpointer

    def with_kind(kind):
        s = settings()
        return replace(s, workflow=replace(s.workflow, checkpointer=kind),
                       storage=replace(s.storage, data_dir=tmp_path))

    assert build_checkpointer(with_kind("none")) is None
    assert isinstance(build_checkpointer(with_kind("memory")), InMemorySaver)
    saver = build_checkpointer(with_kind("sqlite"))
    assert (tmp_path / "checkpoints.db").exists()
    orch, _, _ = build(Route("agents", ("finance_qa",), 0.9), both(), saver)
    with session_context("chat-sql"):
        assert orch.answer("What is an ETF?").kind == "answer"
    saved = orch._graph.get_state({"configurable": {"thread_id": "chat-sql"}})
    assert saved.values["response"].answer == "Finance part."


def test_a_question_with_no_session_gets_a_thread_of_its_own():
    saver = InMemorySaver()
    orch, _, _ = build(Route("agents", ("finance_qa",), 0.9), both(), saver)
    first, second = orch.answer("What is an ETF?"), orch.answer("What is an index fund?")
    threads = {t.config["configurable"]["thread_id"] for t in orch._graph.checkpointer.list(None)}
    assert threads == {first.call_id, second.call_id}
