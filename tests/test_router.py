"""Router rules: menu, confidence, clarifying questions, composite limits, fallback, privacy."""

from unittest.mock import MagicMock

import pytest
import yaml

from src.core.config import CONFIG_PATH, ConfigError, build_settings
from src.utils.logging import current_call_id, session_context, setup_logging
from src.workflow.router import (
    DEFAULT_CLARIFY,
    OUT_OF_SCOPE_MESSAGE,
    Route,
    RouteChoice,
    Router,
    build_prompt,
)


def raw_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def settings(**router):
    raw = raw_config()
    raw["router"] = {**raw["router"], **router}
    return build_settings(raw, env={})


def choice(agents, confidence=0.9, clarify=None, out=False):
    return RouteChoice(
        agents=agents, confidence=confidence, clarifying_question=clarify, out_of_scope=out
    )


def router_for(result, enabled=("finance_qa", "tax_education", "market"), **cfg):
    llm = MagicMock()
    if isinstance(result, Exception):
        llm.complete_structured.side_effect = result
    else:
        llm.complete_structured.return_value = result
    return Router(settings(**cfg), llm=llm, enabled=enabled), llm


# ---------- decisions ----------


def test_a_clear_single_route():
    router, _ = router_for(choice(["finance_qa"], 0.95))
    route = router.route("What is an ETF?")
    assert route == Route("agents", ("finance_qa",), 0.95)


def test_two_part_question_runs_both_when_confident():
    router, _ = router_for(choice(["finance_qa", "market"], 0.9))
    assert router.route("What is an ETF and what is VTI at?").agents == ("finance_qa", "market")


def test_two_agents_need_composite_confidence_otherwise_the_first_only():
    router, _ = router_for(choice(["finance_qa", "market"], 0.65))  # >= min, < composite
    route = router.route("ETF and VTI?")
    assert route.kind == "agents" and route.agents == ("finance_qa",)


def test_never_more_than_max_agents():
    router, _ = router_for(choice(["finance_qa", "market", "tax_education"], 0.95))
    assert len(router.route("Everything please").agents) == 2


def test_low_confidence_asks_the_models_clarifying_question():
    router, _ = router_for(choice(["market"], 0.3, "Which company do you mean?"))
    route = router.route("How is it doing?")
    assert route.kind == "clarify" and route.message == "Which company do you mean?"


def test_no_agents_asks_a_question_and_a_bad_question_gets_the_default():
    router, _ = router_for(choice([], 0.5, "Tell me everything about what you want"))
    route = router.route("hi")
    assert route.kind == "clarify" and route.message == DEFAULT_CLARIFY  # not a question
    long_q = "Why? " + "x" * 300 + "?"
    router, _ = router_for(choice([], 0.5, long_q))
    assert router.route("hi").message == DEFAULT_CLARIFY


def test_out_of_scope():
    router, _ = router_for(choice([], 0.9, None, out=True))
    route = router.route("What's a good pasta recipe?")
    assert route.kind == "out_of_scope" and route.message == OUT_OF_SCOPE_MESSAGE


def test_agents_that_do_not_exist_yet_are_dropped():
    router, _ = router_for(choice(["portfolio", "market"], 0.95))
    assert router.route("Analyse my portfolio and AAPL price").agents == ("market",)
    only_future, _ = router_for(choice(["portfolio"], 0.95))
    assert only_future.route("Analyse my portfolio").kind == "clarify"


def test_duplicates_are_removed():
    router, _ = router_for(choice(["market", "market"], 0.95))
    assert router.route("AAPL price").agents == ("market",)


def test_confidence_is_clamped():
    router, _ = router_for(choice(["market"], 7.0))
    assert router.route("AAPL?").confidence == 1.0


def test_confidence_thresholds_come_from_config():
    router, _ = router_for(choice(["market"], 0.7), min_confidence=0.8, composite_confidence=0.9)
    assert router.route("AAPL?").kind == "clarify"


def test_invalid_input_never_reaches_the_model():
    router, llm = router_for(choice(["market"]))
    route = router.route("   ")
    assert route.kind == "clarify" and route.message and not llm.complete_structured.called


def test_a_failed_routing_call_falls_back_to_finance_qa_and_logs_it(caplog):
    import logging

    router, _ = router_for(RuntimeError("boom with details"))
    with caplog.at_level(logging.ERROR, logger="finsight"):
        route = router.route("Anything")
    assert route == Route("agents", ("finance_qa",), 0.0, fallback=True)
    assert any(r.exc_info for r in caplog.records)  # traceback kept in the log


# ---------- what the model is shown ----------


def test_prompt_lists_only_enabled_agents():
    text = build_prompt(("finance_qa", "market"), 2)
    assert "finance_qa:" in text and "market:" in text
    assert "tax_education:" not in text and "portfolio:" not in text


def test_etf_definitions_are_steered_to_finance_qa_in_the_prompt():
    assert "even when they mention a product like an ETF" in build_prompt(("finance_qa",), 2)


def test_company_overviews_are_steered_to_a_clarifying_question():
    text = build_prompt(("finance_qa", "market"), 2)
    assert "no company profiles" in text and "current price, how it has moved" in text


def test_market_is_described_as_stocks_and_etfs_only():
    text = build_prompt(("market",), 2)
    assert "stocks and ETFs only" in text and "exchange rates, crypto or commodities" in text


def test_prompt_tells_the_model_to_ask_when_a_reference_is_unnamed():
    assert "unnamed" in build_prompt(("market",), 2)


def test_history_helps_follow_ups_and_is_truncated():
    router, llm = router_for(choice(["market"], 0.9))
    history = [
        {"role": "user", "content": "Price of AAPL?"},
        {"role": "assistant", "content": "A" * 1000},
    ]
    router.route("and Microsoft?", history)
    user = llm.complete_structured.call_args.args[0][1]["content"]
    assert "user: Price of AAPL?" in user and "Latest message: and Microsoft?" in user
    assert "A" * 201 not in user


def test_only_the_last_few_turns_are_sent():
    router, llm = router_for(choice(["market"], 0.9), history_turns=2)
    history = [{"role": "user", "content": f"msg{i}"} for i in range(6)]
    router.route("next", history)
    user = llm.complete_structured.call_args.args[0][1]["content"]
    assert "msg5" in user and "msg4" in user and "msg3" not in user


def test_the_profile_is_never_part_of_routing():
    router, llm = router_for(choice(["market"], 0.9))
    router.route("AAPL?")
    messages = llm.complete_structured.call_args.args[0]
    assert len(messages) == 2 and "About the user" not in messages[0]["content"]


# ---------- config ----------


def test_bad_router_config_is_rejected():
    raw = raw_config()
    raw["router"] = {"min_confidence": 0.9, "composite_confidence": 0.5}
    with pytest.raises(ConfigError):
        build_settings(raw, env={})


def test_router_section_is_optional():
    raw = raw_config()
    del raw["router"]
    assert build_settings(raw, env={}).router.composite_confidence == 0.75


def test_unknown_or_empty_enabled_lists_are_rejected():
    with pytest.raises(ValueError):
        Router(settings(), llm=MagicMock(), enabled=("nope",))
    with pytest.raises(ValueError):
        Router(settings(), llm=MagicMock(), enabled=())


# ---------- logging ----------


def test_routing_is_logged_under_the_callers_ids_without_the_question(tmp_path):
    from src.utils.log_trace import trace
    from src.utils.logging import call_context

    log_file = tmp_path / "t.log"
    setup_logging("INFO", log_file)
    router, _ = router_for(choice(["finance_qa", "market"], 0.9))
    with session_context("sessrout1"), call_context("callrout1"):
        router.route("A very private question about my money")
    assert current_call_id() == "-"
    lines = list(trace("callrout1", log_file))
    assert any("routed kind=agents agents=finance_qa,market confidence=0.90" in x for x in lines)
    assert all("sessrout1" in x for x in lines)
    assert "private question" not in log_file.read_text()
