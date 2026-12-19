"""Tool definitions, the registry's safe executor, and the LLMClient tool-calling loop."""

import json
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import BaseModel, Field

from src.core.config import CONFIG_PATH, build_settings
from src.core.llm import LLMClient
from src.core.tooling import MAX_RESULT_CHARS, Tool, ToolError, ToolRegistry
from src.utils.logging import call_context, session_context


class SymbolArgs(BaseModel):
    symbol: str = Field(description="Ticker symbol, e.g. AAPL")
    days: int = 5


@dataclass
class Price:
    symbol: str
    price: float


def price_tool(run=None):
    return Tool(
        name="get_price",
        description="Latest price for a ticker.",
        args_model=SymbolArgs,
        run=run or (lambda a: Price(a.symbol, 123.4)),
    )


# ---------- definitions and registry ----------


def test_schema_is_an_openai_function_tool():
    schema = price_tool().schema()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "get_price" and fn["description"].startswith("Latest price")
    assert fn["parameters"]["required"] == ["symbol"]
    assert fn["parameters"]["properties"]["symbol"]["description"].startswith("Ticker")
    assert "title" not in fn["parameters"]


def test_duplicate_names_are_rejected():
    registry = ToolRegistry([price_tool()])
    with pytest.raises(ValueError):
        registry.register(price_tool())
    assert registry.names == ["get_price"] and len(registry) == 1


def test_execute_returns_json_for_dataclass_and_model_and_text():
    out = ToolRegistry([price_tool()]).execute("get_price", '{"symbol": "AAPL"}')
    assert out.ok and json.loads(out.content) == {"symbol": "AAPL", "price": 123.4}
    assert out.arguments == {"symbol": "AAPL"}

    as_model = Tool("m", "d", SymbolArgs, lambda a: SymbolArgs(symbol="X"))
    out_model = ToolRegistry([as_model]).execute("m", '{"symbol":"x"}')
    assert json.loads(out_model.content)["symbol"] == "X"
    as_text = Tool("t", "d", SymbolArgs, lambda a: "plain")
    assert ToolRegistry([as_text]).execute("t", '{"symbol":"x"}').content == "plain"


def test_long_output_is_capped():
    big = Tool("big", "d", SymbolArgs, lambda a: "x" * (MAX_RESULT_CHARS + 500))
    out = ToolRegistry([big]).execute("big", '{"symbol":"a"}')
    assert len(out.content) < MAX_RESULT_CHARS + 50 and out.content.endswith("[truncated]")


@pytest.mark.parametrize(
    "name, raw, reason",
    [
        ("nope", "{}", "unknown_tool"),
        ("get_price", "{not json", "bad_json"),
        ("get_price", "[1, 2]", "bad_json"),
        ("get_price", '{"days": 3}', "invalid_arguments"),
        ("get_price", '{"symbol": "A", "days": "many"}', "invalid_arguments"),
    ],
)
def test_bad_calls_return_a_failed_result_not_an_exception(name, raw, reason):
    out = ToolRegistry([price_tool()]).execute(name, raw)
    assert not out.ok and out.error == reason and out.content


def test_invalid_arguments_name_the_fields_for_the_model():
    out = ToolRegistry([price_tool()]).execute("get_price", '{"days": "many"}')
    assert "symbol" in out.content and "days" in out.content


def test_empty_arguments_are_treated_as_an_empty_object():
    class NoArgs(BaseModel):
        pass

    tool = Tool("noargs", "d", NoArgs, lambda a: "ok")
    assert ToolRegistry([tool]).execute("noargs", "").ok


def test_tool_error_message_reaches_the_model():
    def run(args):
        raise ToolError("No data for ZZZ.")

    out = ToolRegistry([price_tool(run)]).execute("get_price", '{"symbol": "ZZZ"}')
    assert not out.ok and out.content == "No data for ZZZ." and out.error == "tool_error"


def test_unexpected_crash_is_logged_and_hidden_from_the_model(caplog):
    def run(args):
        raise RuntimeError("db password is hunter2")

    with caplog.at_level(logging.WARNING, logger="finsight"):
        out = ToolRegistry([price_tool(run)]).execute("get_price", '{"symbol": "A"}')
    assert not out.ok and "hunter2" not in out.content and out.error == "crashed"
    crash = [r for r in caplog.records if "tool crashed" in r.getMessage()]
    assert crash and crash[0].exc_info  # the traceback is kept for debugging


# ---------- the LLMClient loop ----------


def settings():
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["llm"]["max_retries"] = 1
    return build_settings(raw, env={})


def text_reply(text):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def tool_reply(*calls):
    """calls: (id, tool name, arguments dict or raw string)."""
    items = [
        SimpleNamespace(
            id=cid,
            function=SimpleNamespace(
                name=name, arguments=args if isinstance(args, str) else json.dumps(args)
            ),
        )
        for cid, name, args in calls
    ]
    msg = SimpleNamespace(content=None, tool_calls=items)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


def client_with(*replies):
    fake = MagicMock()
    fake.chat.completions.create.side_effect = list(replies)
    return LLMClient(settings(), client=fake), fake


USER = [{"role": "user", "content": "What is AAPL trading at?"}]


def test_no_tool_needed_returns_the_answer_in_one_round():
    llm, fake = client_with(text_reply(" Hello. "))
    run = llm.complete_with_tools(USER, ToolRegistry([price_tool()]))
    assert run.answer == "Hello." and run.calls == [] and run.rounds == 1 and not run.exhausted
    assert fake.chat.completions.create.call_args.kwargs["tools"][0]["function"]["name"] == (
        "get_price"
    )


def test_tool_result_is_sent_back_and_the_final_answer_returned():
    llm, fake = client_with(
        tool_reply(("c1", "get_price", {"symbol": "AAPL"})), text_reply("AAPL is 123.4.")
    )
    run = llm.complete_with_tools(USER, ToolRegistry([price_tool()]))
    assert run.answer == "AAPL is 123.4." and run.rounds == 2
    assert [c.name for c in run.calls] == ["get_price"] and run.calls[0].ok

    second = fake.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert second[0] == USER[0]
    assert second[1]["role"] == "assistant"
    assert second[1]["tool_calls"][0]["id"] == "c1"
    assert second[1]["tool_calls"][0]["function"]["name"] == "get_price"
    assert second[2]["role"] == "tool" and second[2]["tool_call_id"] == "c1"
    assert json.loads(second[2]["content"])["price"] == 123.4
    assert USER == [{"role": "user", "content": "What is AAPL trading at?"}]  # input not mutated


def test_several_tool_calls_in_one_round_all_run_in_order():
    llm, fake = client_with(
        tool_reply(("a", "get_price", {"symbol": "AAPL"}), ("b", "get_price", {"symbol": "MSFT"})),
        text_reply("Both."),
    )
    run = llm.complete_with_tools(USER, ToolRegistry([price_tool()]))
    assert [c.arguments["symbol"] for c in run.calls] == ["AAPL", "MSFT"]
    tool_msgs = [m for m in fake.chat.completions.create.call_args_list[1].kwargs["messages"]
                 if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]


def test_a_failed_tool_is_reported_to_the_model_which_can_still_answer():
    llm, fake = client_with(
        tool_reply(("c1", "ghost", {})), text_reply("I couldn't look that up.")
    )
    run = llm.complete_with_tools(USER, ToolRegistry([price_tool()]))
    assert run.answer == "I couldn't look that up." and not run.calls[0].ok
    tool_msg = fake.chat.completions.create.call_args_list[1].kwargs["messages"][-1]
    assert tool_msg["content"] == "Unknown tool: ghost."


def test_round_limit_forces_a_final_answer_without_tools():
    looping = [tool_reply((f"c{i}", "get_price", {"symbol": "A"})) for i in range(3)]
    llm, fake = client_with(*looping, text_reply("Giving up."))
    run = llm.complete_with_tools(USER, ToolRegistry([price_tool()]), max_rounds=3)
    assert run.answer == "Giving up." and run.exhausted and len(run.calls) == 3
    calls = fake.chat.completions.create.call_args_list
    assert len(calls) == 4 and calls[-1].kwargs["tool_choice"] == "none"
    assert "tool_choice" not in calls[0].kwargs


def test_an_empty_registry_sends_no_tools():
    llm, fake = client_with(text_reply("Plain."))
    run = llm.complete_with_tools(USER, ToolRegistry())
    assert run.answer == "Plain."
    assert "tools" not in fake.chat.completions.create.call_args.kwargs


# ---------- logging ----------


def test_logs_are_traceable_and_keep_arguments_out_of_info(tmp_path):
    from src.utils.logging import setup_logging
    from src.utils.log_trace import trace

    log_file = tmp_path / "t.log"
    setup_logging("INFO", log_file)
    llm, _ = client_with(
        tool_reply(("c1", "get_price", {"symbol": "SECRETSYM"})), text_reply("Done.")
    )
    with session_context("sess1111"), call_context("callaaaa"):
        llm.complete_with_tools(USER, ToolRegistry([price_tool()]))
    lines = list(trace("callaaaa", log_file))
    text = "\n".join(lines)
    assert "tool call name=get_price ok=true" in text
    assert "llm complete_with_tools" in text and "tools finished rounds=2" in text
    assert all("sess1111" in line for line in lines)
    assert "SECRETSYM" not in log_file.read_text()  # argument values are DEBUG only
