"""Portfolio specialist: real tools and service, a scripted model. The central property:
the model can propose changes but can never cause one to be saved."""

import json
import re
from unittest.mock import MagicMock

import pytest
import yaml

from src.agents.portfolio_agent import (
    DECLINE_GENERIC,
    ERROR_ANSWER,
    NEEDS_PROFILE,
    NO_DATA_ANSWER,
    NOT_SAVED,
    WAITING_NOTE,
    PortfolioAgent,
)
from src.core.approval import ApprovalError, ProposalRegistry
from src.core.config import CONFIG_PATH, build_settings
from src.core.disclaimer import PORTFOLIO_DISCLAIMER
from src.core.llm import ToolRun
from src.core.portfolio import Holding, PortfolioStore
from src.core.profile import Profile
from src.tools.market_types import MarketDataError, Quote
from src.tools.portfolio_service import PortfolioService
from src.utils.logging import session_context, setup_logging

PROFILE = Profile("prof-1", "Zorba", "beginner", "moderate", ["a house in Reykjavik"])


def settings():
    return build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})


class Market:
    def get_quote(self, symbol, allow_backup=True):
        prices = {"VTI": 250.0, "BND": 70.0}
        if symbol not in prices:
            raise MarketDataError("no data")
        return Quote(symbol, prices[symbol], None, "USD", "yfinance", fetched_at=1_800_000_000.0)


@pytest.fixture
def svc(tmp_path):
    return PortfolioService(PortfolioStore(tmp_path / "p.db"), Market(), ProposalRegistry())


def seed(svc, *holdings):
    for h in holdings:
        svc.approve(svc.propose_add("prof-1", h.symbol, h.shares, h.avg_cost, h.asset_class).id,
                    "prof-1")


def agent_running(svc, *steps, text="Done."):
    """An agent whose model asks for the given (tool, arguments) steps against the real tools."""
    llm = MagicMock()

    def fake(messages, registry):
        calls = [registry.execute(name, json.dumps(args)) for name, args in steps]
        return ToolRun(text, calls, rounds=2)

    llm.complete_with_tools.side_effect = fake
    return PortfolioAgent(svc, settings(), llm=llm), llm


# ---------- profile ----------


def test_no_profile_means_no_portfolio_and_no_model_call(svc):
    agent, llm = agent_running(svc)
    res = agent.answer("How is my portfolio doing?", profile=None)
    assert NEEDS_PROFILE in res.answer and PORTFOLIO_DISCLAIMER in res.answer
    assert not llm.complete_with_tools.called and not res.grounded and res.error is None


# ---------- reading ----------


def test_reading_the_portfolio_is_grounded_with_price_notes(svc):
    seed(svc, Holding("VTI", 10, 200), Holding("BND", 5, 80, "bond"))
    agent, _ = agent_running(svc, ("get_portfolio", {}), text="Your portfolio is worth $2,850.")
    res = agent.answer("How is my portfolio doing?", profile=PROFILE)
    assert res.grounded and res.error is None and not res.proposals
    assert PORTFOLIO_DISCLAIMER in res.answer
    assert [n.split(" · ")[0] for n in res.data_notes] == ["BND", "VTI"]  # sorted by symbol
    data = json.loads(res.tool_calls[0].content)
    assert data["total_value"] == 2850.0 and data["allocation_percent"] == {
        "stock": 87.7, "bond": 12.3}


def test_an_empty_portfolio_is_reported_as_empty(svc):
    agent, _ = agent_running(svc, ("get_portfolio", {}))
    res = agent.answer("What do I own?", profile=PROFILE)
    assert json.loads(res.tool_calls[0].content)["holding_count"] == 0 and res.grounded


def test_figures_after_only_failed_tools_are_replaced(svc):
    agent, _ = agent_running(
        svc, ("propose_remove_holding", {"symbol": "VTI"}), text="You have $12,000 invested."
    )  # the only tool call fails: the user holds nothing
    assert NO_DATA_ANSWER in agent.answer("What do I have?", profile=PROFILE).answer


def test_figures_with_no_tool_call_at_all_get_the_fixed_decline(svc):
    agent, _ = agent_running(svc, text="You have $12,000 invested.")
    res = agent.answer("What do I have?", profile=PROFILE)
    assert DECLINE_GENERIC in res.answer and "12,000" not in res.answer


def test_a_failed_read_with_figures_is_replaced_and_not_grounded(svc):
    svc.store.list = MagicMock(side_effect=RuntimeError("db down"))
    agent, _ = agent_running(svc, ("get_portfolio", {}), text="You have $12,000.")
    res = agent.answer("What do I have?", profile=PROFILE)
    assert NO_DATA_ANSWER in res.answer and not res.grounded


def test_no_tool_means_a_clarifying_question_or_a_fixed_decline(svc):
    agent, _ = agent_running(svc, text="Which holding do you mean?")
    assert "Which holding do you mean?" in agent.answer("change it", profile=PROFILE).answer
    agent, _ = agent_running(svc, text="A bond is a loan. You own some.")
    assert DECLINE_GENERIC in agent.answer("What is a bond?", profile=PROFILE).answer


# ---------- proposing, and never saving ----------


def test_a_proposal_is_returned_for_approval_and_nothing_is_saved(svc):
    agent, _ = agent_running(
        svc, ("propose_add_holding", {"symbol": "vti", "shares": 10, "avg_cost": 250}),
        text="I've prepared adding 10 shares of VTI for you.",
    )
    res = agent.answer("Add 10 shares of VTI that I bought at 250", profile=PROFILE)
    assert len(res.proposals) == 1 and res.proposals[0].title.startswith("Add 10 shares of VTI")
    assert res.proposals[0].lines == ("Add VTI: 10 shares at $250.00",)
    assert res.answer.count(WAITING_NOTE) == 1 and PORTFOLIO_DISCLAIMER in res.answer
    assert svc.store.list("prof-1") == []  # the model has saved nothing
    assert res.grounded


def test_only_the_users_approval_saves_it(svc):
    agent, _ = agent_running(
        svc, ("propose_add_holding", {"symbol": "VTI", "shares": 10, "avg_cost": 250}))
    view = agent.answer("Add VTI", profile=PROFILE).proposals[0]
    assert svc.store.list("prof-1") == []
    svc.approve(view.id, "prof-1")  # what the Approve button does
    assert [h.symbol for h in svc.store.list("prof-1")] == ["VTI"]


def test_the_model_has_no_tool_that_can_approve_or_write(svc):
    seen = {}

    def fake(messages, registry):
        seen["names"] = registry.names
        for name in ("approve", "approve_proposal", "save_holding", "apply", "reject",
                     "approve_change", "delete_holding"):
            assert not registry.execute(name, "{}").ok  # unknown tool
        return ToolRun("ok", [], rounds=1)

    llm = MagicMock()
    llm.complete_with_tools.side_effect = fake
    PortfolioAgent(svc, settings(), llm=llm).answer("hi", profile=PROFILE)
    assert sorted(seen["names"]) == [
        "get_portfolio", "propose_add_holding", "propose_change_holding",
        "propose_load_sample_portfolio", "propose_remove_holding"]
    assert not any("approve" in n for n in seen["names"])


def test_a_tool_result_never_hands_the_model_a_proposal_id_it_could_use(svc):
    agent, _ = agent_running(
        svc, ("propose_add_holding", {"symbol": "VTI", "shares": 10, "avg_cost": 250}))
    res = agent.answer("Add VTI", profile=PROFILE)
    content = res.tool_calls[0].content
    assert res.proposals[0].id not in content and "waiting_for_user_approval" in content


def test_claiming_a_saved_change_is_replaced_by_the_truth(svc):
    for claim in ("I've added 10 shares of VTI to your portfolio.",
                  "Done! VTI has been added.", "I have saved it.", "I removed BND for you.",
                  "VTI is now saved in your portfolio."):
        agent, _ = agent_running(svc, ("get_portfolio", {}), text=claim)
        res = agent.answer("Add VTI", profile=PROFILE)
        assert NOT_SAVED in res.answer and claim not in res.answer


def test_claiming_a_saved_change_with_a_real_proposal_points_to_the_card(svc):
    agent, _ = agent_running(
        svc, ("propose_add_holding", {"symbol": "VTI", "shares": 10, "avg_cost": 250}),
        text="I've added 10 shares of VTI to your portfolio.",
    )
    res = agent.answer("Add VTI", profile=PROFILE)
    assert "I've prepared this for your approval: Add 10 shares of VTI" in res.answer
    assert "I've added" not in res.answer and WAITING_NOTE in res.answer


@pytest.mark.parametrize("args", [
    {"symbol": "VTI; DROP TABLE holdings", "shares": 1, "avg_cost": 1},
    {"symbol": "VTI", "shares": -5, "avg_cost": 1},
    {"symbol": "VTI", "shares": 1e15, "avg_cost": 1},
    {"symbol": "VTI", "shares": 1, "avg_cost": "free"},
    {"symbol": "VTI", "shares": 1, "avg_cost": 1, "asset_class": "crypto"},
    {"symbol": "VTI", "shares": 1},
    {},
])
def test_bad_proposals_from_the_model_make_no_proposal(svc, args):
    agent, _ = agent_running(svc, ("propose_add_holding", args), text="Sorry about that.")
    res = agent.answer("Add VTI", profile=PROFILE)
    assert res.proposals == [] and svc.store.list("prof-1") == [] and len(svc.registry) == 0
    assert not res.tool_calls[0].ok and WAITING_NOTE not in res.answer


def test_change_and_remove_need_a_holding_the_user_really_has(svc):
    agent, _ = agent_running(svc, ("propose_remove_holding", {"symbol": "VTI"}))
    res = agent.answer("Remove VTI", profile=PROFILE)
    assert res.proposals == [] and "not in your portfolio" in res.tool_calls[0].content
    seed(svc, Holding("VTI", 10, 200))
    agent, _ = agent_running(svc, ("propose_change_holding", {"symbol": "VTI", "shares": 4}))
    assert agent.answer("Sell some", profile=PROFILE).proposals[0].lines == (
        "Update VTI: 10 shares at $200.00 → 4 shares at $200.00",)


def test_the_sample_portfolio_is_a_proposal_too(svc):
    agent, _ = agent_running(svc, ("propose_load_sample_portfolio", {}))
    res = agent.answer("Load the sample portfolio", profile=PROFILE)
    assert len(res.proposals[0].lines) == 7 and svc.store.list("prof-1") == []


def test_a_proposal_made_for_one_profile_cannot_be_approved_by_another(svc):
    agent, _ = agent_running(
        svc, ("propose_add_holding", {"symbol": "VTI", "shares": 1, "avg_cost": 1}))
    view = agent.answer("Add VTI", profile=PROFILE).proposals[0]
    with pytest.raises(ApprovalError):
        svc.approve(view.id, "someone-else")
    assert svc.store.list("prof-1") == [] and svc.store.list("someone-else") == []


# ---------- robustness and privacy ----------


def test_bad_input_and_model_failures_are_friendly(svc):
    agent, llm = agent_running(svc)
    for bad in ("", "   ", None, 5, "x" * 5000):
        res = agent.answer(bad, profile=PROFILE)
        assert res.error and not res.proposals
    assert not llm.complete_with_tools.called
    llm.complete_with_tools.side_effect = RuntimeError("secret internals")
    res = agent.answer("How is my portfolio?", profile=PROFILE)
    assert res.answer == ERROR_ANSWER and "secret" not in res.answer


def test_the_prompt_has_the_profile_level_but_not_the_name(svc):
    agent, llm = agent_running(svc)
    agent.answer("How is my portfolio?", profile=PROFILE)
    system = llm.complete_with_tools.call_args.args[0][0]["content"]
    assert "beginner" in system and "Zorba" not in system


def test_logs_hold_ids_and_counts_but_no_symbols_amounts_or_question_text(svc, tmp_path):
    log = tmp_path / "t.log"
    setup_logging("INFO", log)
    seed(svc, Holding("ZQXV", 123.456, 99.5))
    agent, _ = agent_running(
        svc, ("propose_add_holding", {"symbol": "ZQXV", "shares": 77.7, "avg_cost": 5.55}),
        ("get_portfolio", {}),
    )
    with session_context("sess1"):
        agent.answer("secret question about ZQXV holdings", profile=PROFILE)
    text = log.read_text()
    assert "answered agent=portfolio" in text and "proposal created" in text
    for private in ("ZQXV", "123.456", "77.7", "5.55", "secret question", "Zorba", "Reykjavik"):
        assert private not in text, private
    assert re.search(r"call_id|\| [0-9a-f]{8} \|", text)


def test_the_agent_is_traced_under_the_call_id_it_was_given(svc, tmp_path):
    log = tmp_path / "t.log"
    setup_logging("INFO", log)
    agent, _ = agent_running(svc, ("get_portfolio", {}))
    with session_context("sess2"):
        res = agent.answer("How is my portfolio?", profile=PROFILE, call_id="abcd1234")
    assert res.call_id == "abcd1234"
    assert "| abcd1234 |" in log.read_text()

