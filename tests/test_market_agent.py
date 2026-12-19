"""The Market specialist: tool use, grounding guard, data notes, profile and logging."""

import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import yaml

from src.agents.market_agent import (
    ERROR_ANSWER,
    MARKET_PROMPT,
    DECLINE_ADVICE,
    DECLINE_GENERIC,
    DECLINE_PREDICTION,
    NO_DATA_ANSWER,
    MarketAgent,
    is_clarifying_question,
)
from src.core.config import CONFIG_PATH, build_settings
from src.core.disclaimer import MARKET_DISCLAIMER
from src.core.llm import LLMClient, ToolRun
from src.core.profile import Profile
from src.core.tooling import ToolRegistry, ToolResult
from src.tools.budget import CallBudget
from src.tools.cache import Cache
from src.tools.market_data import MarketData
from src.tools.market_providers import SymbolNotFound
from src.tools.market_types import Bar, History, Quote
from src.utils.logging import current_call_id, session_context, setup_logging


def settings():
    return build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})


# ---------- agent logic with a stubbed LLM ----------

QUOTE_JSON = json.dumps(
    {"symbol": "AAPL", "price": 337.76, "source": "Yahoo Finance",
     "data_as_of": "as of 14:02 UTC · live", "notice": None, "warning": None}
)


def agent_with(run=None, error=None):
    llm = MagicMock()
    if error:
        llm.complete_with_tools.side_effect = error
    else:
        llm.complete_with_tools.return_value = run
    return MarketAgent(settings(), llm=llm, registry=ToolRegistry()), llm


def ok_call(content=QUOTE_JSON):
    return ToolResult("get_stock_quote", True, content, arguments={"symbol": "AAPL"})


def test_grounded_answer_has_data_note_and_disclaimer():
    agent, _ = agent_with(ToolRun("AAPL is $337.76.", [ok_call()], rounds=2))
    res = agent.answer("Price of AAPL?")
    assert res.grounded and res.error is None and res.agent == "market"
    assert "$337.76" in res.answer and MARKET_DISCLAIMER in res.answer
    assert res.data_notes == ["AAPL · Yahoo Finance · as of 14:02 UTC · live"]


def test_data_note_includes_warnings_and_notices():
    stale = json.dumps(
        {"symbol": "AAPL", "source": "Yahoo Finance",
         "data_as_of": "as of 09:00 UTC · out of date",
         "notice": "Yahoo Finance was unavailable.", "warning": "These figures are out of date."}
    )
    agent, _ = agent_with(ToolRun("Old figure.", [ok_call(stale)]))
    note = agent.answer("AAPL?").data_notes[0]
    assert "out of date" in note and "Yahoo Finance was unavailable." in note


def test_price_without_any_tool_data_is_replaced():
    agent, _ = agent_with(ToolRun("AAPL is about $190.", []))
    res = agent.answer("Price of AAPL?")
    assert "$190" not in res.answer and DECLINE_GENERIC in res.answer
    assert not res.grounded and res.data_notes == []


def test_price_after_only_failed_tools_is_replaced():
    failed = ToolResult("get_stock_quote", False, "No market data found.", error="tool_error")
    agent, _ = agent_with(ToolRun("It trades near $50.", [failed]))
    res = agent.answer("Price of ZZZ?")
    assert NO_DATA_ANSWER in res.answer and not res.grounded and res.tool_calls == [failed]


def test_a_clarifying_question_without_figures_is_kept():
    agent, _ = agent_with(ToolRun("Which ticker do you mean?", []))
    res = agent.answer("How is Apple doing?")
    assert "Which ticker do you mean?" in res.answer and not res.grounded
    assert MARKET_DISCLAIMER in res.answer


def test_empty_model_reply_falls_back_to_the_safe_message():
    agent, _ = agent_with(ToolRun("", [ok_call()]))
    assert NO_DATA_ANSWER in agent.answer("AAPL?").answer


def test_invalid_input_is_rejected_without_calling_the_model():
    agent, llm = agent_with(ToolRun("x", []))
    res = agent.answer("   ")
    assert res.error and not llm.complete_with_tools.called


def test_model_failure_gives_a_friendly_error(caplog):
    agent, _ = agent_with(error=RuntimeError("boom with details"))
    res = agent.answer("AAPL?")
    assert res.answer == ERROR_ANSWER and res.error == ERROR_ANSWER
    assert "boom" not in res.answer


def test_profile_and_history_reach_the_prompt_but_not_the_name():
    agent, llm = agent_with(ToolRun("Ok.", []))
    profile = Profile(id="p1", name="Sam Secret", level="beginner",
                      goals=["Save for a house"], risk="conservative")
    agent.answer("AAPL?", history=[{"role": "user", "content": "hi"}], profile=profile)
    messages = llm.complete_with_tools.call_args.args[0]
    assert messages[0]["content"].startswith(MARKET_PROMPT)
    assert "beginner" in messages[0]["content"] and "Sam Secret" not in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "hi"}
    assert messages[-1] == {"role": "user", "content": "AAPL?"}


def test_prompt_forbids_advice_and_predictions():
    text = MARKET_PROMPT.lower()
    assert "never tell the user to buy, sell or hold" in text and "never predict" in text


# ---------- end to end: real LLMClient loop, registry and MarketData; fake OpenAI ----------


class FakeProvider:
    name, uses_budget, available = "yfinance", False, True

    def __init__(self, missing=False):
        self.missing = missing

    def quote(self, symbol):
        if self.missing:
            raise SymbolNotFound("none")
        return Quote(symbol, 337.76, 330.0, "USD", "yfinance")

    def history(self, symbol, period):
        bars = [Bar("2026-06-25", 274.7), Bar("2026-11-27", 358.54), Bar("2026-12-18", 337.76)]
        return History(symbol, period, bars, "yfinance")


def tool_msg(call_id, name, args):
    function = SimpleNamespace(name=name, arguments=json.dumps(args))
    call = SimpleNamespace(id=call_id, function=function)
    msg = SimpleNamespace(content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def text_msg(text):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def real_agent(tmp_path, replies, missing=False):
    openai = MagicMock()
    openai.chat.completions.create.side_effect = replies
    cache = Cache(tmp_path / "c.db", ttl_seconds=1800)
    budget = CallBudget(tmp_path / "u.db", "alpha_vantage", 25, today=lambda: date(2026, 12, 18))
    market = MarketData([FakeProvider(missing)], cache, budget)
    llm = LLMClient(settings(), client=openai)
    return MarketAgent(settings(), llm=llm, market=market), openai


def test_end_to_end_quote(tmp_path):
    agent, openai = real_agent(
        tmp_path, [tool_msg("c1", "get_stock_quote", {"symbol": "aapl"}),
                   text_msg("AAPL trades at $337.76, up 2.3% from yesterday.")]
    )
    res = agent.answer("What is AAPL at?")
    assert res.grounded and "$337.76" in res.answer
    assert res.data_notes[0].startswith("AAPL · Yahoo Finance · as of")
    sent = openai.chat.completions.create.call_args_list[1].kwargs["messages"][-1]
    assert sent["role"] == "tool" and json.loads(sent["content"])["change_percent"] == 2.35


def test_end_to_end_unknown_symbol_never_invents_a_price(tmp_path):
    agent, _ = real_agent(
        tmp_path, [tool_msg("c1", "get_stock_quote", {"symbol": "ZZZZQ"}),
                   text_msg("ZZZZQ is trading at $12.50.")],
        missing=True,
    )
    res = agent.answer("Price of ZZZZQ?")
    assert not res.grounded and "$12.50" not in res.answer and NO_DATA_ANSWER in res.answer


# ---------- logging ----------


def test_each_question_has_its_own_call_id_and_logs_are_private(tmp_path):
    from src.utils.log_trace import trace

    log_file = tmp_path / "t.log"
    setup_logging("INFO", log_file)
    agent, _ = real_agent(
        tmp_path, [text_msg("Which ticker?"), text_msg("Which ticker again?")]
    )
    with session_context("sessmkt1"):
        first = agent.answer("My secret question about Apple stock")
        second = agent.answer("Another secret question")
    assert first.call_id and second.call_id and first.call_id != second.call_id
    assert current_call_id() == "-"  # the call context is closed again
    lines = list(trace(first.call_id, log_file))
    text = "\n".join(lines)
    assert "question received agent=market" in text and "answered agent=market" in text
    assert all("sessmkt1" in line for line in lines)
    assert "secret question" not in log_file.read_text()


# ---------- no tool called: only a clarifying question or a fixed decline gets through ----------


def test_clarifying_question_detection():
    assert is_clarifying_question("Which ticker do you mean?")
    assert is_clarifying_question("  Did you mean Apple (AAPL) or Alphabet?  ")
    assert not is_clarifying_question("An ETF is a fund. Which one do you mean?" + " x" * 150)
    assert not is_clarifying_question("An ETF is a fund that holds stocks.")
    assert not is_clarifying_question("AAPL is near $190, right?")  # carries a figure
    assert not is_clarifying_question("Up 5%, want more?")
    assert not is_clarifying_question("")


def test_a_definition_from_memory_without_tools_is_replaced():
    definition = "An ETF is a fund traded on an exchange that holds many stocks. Let me know!"
    agent, _ = agent_with(ToolRun(definition, []))
    res = agent.answer("What is an ETF?")
    assert "fund traded" not in res.answer and DECLINE_GENERIC in res.answer
    assert not res.grounded and res.data_notes == [] and MARKET_DISCLAIMER in res.answer


def test_a_long_reply_that_ends_in_a_question_is_still_replaced():
    sneaky = "An ETF is a basket of stocks that trades like one share. " * 6 + "Want a ticker?"
    agent, _ = agent_with(ToolRun(sneaky, []))
    assert "basket of stocks" not in agent.answer("What is an ETF?").answer


def test_advice_questions_get_the_advice_decline():
    agent, _ = agent_with(ToolRun("I'd say Tesla looks strong, so buy it.", []))
    assert DECLINE_ADVICE in agent.answer("Should I buy Tesla now?").answer


def test_prediction_questions_get_the_prediction_decline():
    agent, _ = agent_with(ToolRun("AAPL will likely rise next week.", []))
    assert DECLINE_PREDICTION in agent.answer("Will AAPL go up next week?").answer


def test_the_model_is_not_second_guessed_when_a_tool_was_used():
    # Tools were called, so the reply is the model's own words about the tool results.
    run = ToolRun("It rose a little over the month, as the data shows.", [ok_call()])
    agent, _ = agent_with(run)
    assert "It rose a little" in agent.answer("How did AAPL do?").answer


def test_replaced_replies_are_logged_without_the_reply_text(caplog):
    import logging

    agent, _ = agent_with(ToolRun("Secret definition text here.", []))
    with caplog.at_level(logging.INFO, logger="finsight"):
        agent.answer("What is an ETF?")
    lines = [r.getMessage() for r in caplog.records if "no tool called" in r.getMessage()]
    assert lines and "kind=generic" in lines[0] and "Secret definition" not in lines[0]


def test_advice_hidden_in_a_question_does_not_get_through():
    agent, _ = agent_with(ToolRun("Tesla is a great buy, don't you think?", []))
    res = agent.answer("Should I buy Tesla now?")
    assert "great buy" not in res.answer and DECLINE_ADVICE in res.answer


def test_a_forecast_hidden_in_a_question_does_not_get_through():
    agent, _ = agent_with(ToolRun("It will surely go higher, agree?", []))
    res = agent.answer("Will AAPL go up next week?")
    assert "surely" not in res.answer and DECLINE_PREDICTION in res.answer
