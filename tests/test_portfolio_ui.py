"""Approval card in the chat: Approve saves, Reject does not, and nothing else does."""

import pytest
from streamlit.testing.v1 import AppTest

from src.agents.portfolio_agent import WAITING_NOTE
from src.core.approval import ProposalRegistry, ProposalView
from src.core.portfolio import Holding, PortfolioError, PortfolioStore
from src.core.profile import Profile
from src.tools.approval_desk import ApprovalDesk
from src.tools.market_types import MarketDataError
from src.tools.portfolio_service import PortfolioService
from src.utils.logging import setup_logging
from src.web_app.pages import assistant
from src.workflow.orchestrator import Response
from tests.test_assistant_tab import page

ME = Profile("prof-1", "Zorba", "beginner", "moderate")


class NoMarket:
    def get_quote(self, symbol, allow_backup=True):
        raise MarketDataError("no data")


class Clock:
    now = 1_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def env(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    setup_logging("INFO", tmp_path / "t.log")
    clock = Clock()
    service = PortfolioService(
        PortfolioStore(tmp_path / "p.db"), NoMarket(), ProposalRegistry(clock=clock)
    )
    state = {"profile": ME}
    orch = MagicMock()
    monkeypatch.setattr(assistant, "get_orchestrator", lambda: orch)
    monkeypatch.setattr(assistant, "get_portfolio_service", lambda: service)
    desk = ApprovalDesk(service.registry, {"portfolio": service})
    monkeypatch.setattr(assistant, "get_approval_desk", lambda: desk)
    monkeypatch.setattr(assistant, "current_profile", lambda store: state["profile"])
    monkeypatch.setattr(assistant, "get_profile_store", lambda: None)

    def propose(symbol="VTI", shares=10, cost=250):
        proposal = service.propose_add("prof-1", symbol, shares, cost)
        view = ProposalView(proposal.id, proposal.title, ("Add VTI: 10 shares at $250.00",))
        orch.answer.return_value = Response(
            f"I've prepared adding {symbol}.\n\n{WAITING_NOTE}", agents=("portfolio",),
            labels=("Portfolio",), proposals=(view,), call_id="abc12345",
        )
        return proposal

    return SimpleEnv(service, orch, state, propose, clock)


class SimpleEnv:
    def __init__(self, service, orch, state, propose, clock):
        self.service, self.orch, self.state, self.propose, self.clock = (
            service, orch, state, propose, clock)


def ask(env, text="Add 10 shares of VTI at 250"):
    at = AppTest.from_function(page, default_timeout=10).run()
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    return at


def buttons(at):
    return {b.label: b for b in at.button}


def saved(env):
    return env.service.store.list("prof-1")


def test_the_card_shows_what_will_change_and_nothing_is_saved_yet(env):
    env.propose()
    at = ask(env)
    text = " ".join(m.value for m in at.markdown)
    assert "Add 10 shares of VTI at $250.00" in text and "Add VTI: 10 shares at $250.00" in text
    assert WAITING_NOTE in text
    assert {"Approve", "Reject"} <= set(buttons(at)) and saved(env) == []


def test_approve_saves_exactly_the_proposal_and_the_card_shows_it(env):
    env.propose()
    at = ask(env)
    buttons(at)["Approve"].click().run()
    assert not at.exception
    assert saved(env) == [Holding("VTI", 10.0, 250.0, "stock", "")]
    assert any("Saved: Add 10 shares of VTI" in s.value for s in at.success)
    assert "Approve" not in buttons(at) and "Reject" not in buttons(at)
    at.run()  # a redraw keeps the decided card as it was, and does not save twice
    assert len(saved(env)) == 1 and any("Saved" in s.value for s in at.success)


def test_reject_saves_nothing_and_removes_the_buttons(env):
    proposal = env.propose()
    at = ask(env)
    buttons(at)["Reject"].click().run()
    assert saved(env) == [] and "Approve" not in buttons(at)
    assert any("Rejected. Nothing was changed." in c.value for c in at.caption)
    assert env.service.registry.pending(proposal.id, "prof-1") is None


def test_without_a_profile_approving_is_refused_and_nothing_is_saved(env):
    env.propose()
    at = ask(env)
    env.state["profile"] = None
    buttons(at)["Approve"].click().run()
    assert saved(env) == [] and any("Choose your profile" in w.value for w in at.warning)


def test_another_profile_cannot_approve_it(env):
    env.propose()
    at = ask(env)
    env.state["profile"] = Profile("prof-2", "Sam", "beginner", "moderate")
    buttons(at)["Approve"].click().run()
    assert saved(env) == [] and env.service.store.list("prof-2") == []
    assert any("no longer available" in w.value for w in at.warning)


def test_an_expired_suggestion_cannot_be_approved(env):
    env.propose()
    at = ask(env)
    env.clock.now += 31 * 60
    buttons(at)["Approve"].click().run()
    assert saved(env) == [] and any("no longer available" in w.value for w in at.warning)


def test_a_portfolio_that_changed_since_the_suggestion_is_not_overwritten(env):
    env.propose()
    at = ask(env)
    other = env.service.propose_add("prof-1", "VTI", 99, 1)
    env.service.approve(other.id, "prof-1")
    buttons(at)["Approve"].click().run()
    assert saved(env)[0].shares == 99
    assert any("changed after this suggestion" in w.value for w in at.warning)


def test_the_logs_record_the_decision_without_holdings(env, tmp_path):
    env.propose("ZQXV", 7777.7, 8888.8)
    at = ask(env, "secret question")
    buttons(at)["Approve"].click().run()
    log = (tmp_path / "t.log").read_text()
    assert "proposal decision=approve outcome=approved" in log
    for private in ("ZQXV", "7777", "8888", "secret question"):
        assert private not in log, private


# ---------- CSV import ----------


def test_a_csv_becomes_an_approval_card_and_saves_nothing(env):
    csv_bytes = b"symbol,shares,avg_cost\nVTI,10,250\nBND,5,70\n"
    message = assistant.import_message(env.service, "prof-1", csv_bytes)
    card = message["proposals"][0]
    assert card["lines"] == ["Add VTI: 10 shares at $250.00", "Add BND: 5 shares at $70.00"]
    assert card["status"] == "pending" and card["title"] == "Import 2 holdings from your file"
    assert WAITING_NOTE in message["content"] and saved(env) == []


@pytest.mark.parametrize("data", [
    b"", b"symbol,shares\nVTI,1\n", b"symbol,shares,avg_cost\nVTI,-1,1\n",
    b"\xff\xfe\x00bad", b"x" * 40_000,
])
def test_a_bad_csv_is_refused_with_a_message_and_makes_no_proposal(env, data):
    with pytest.raises(PortfolioError):
        assistant.import_message(env.service, "prof-1", data)
    assert len(env.service.registry) == 0 and saved(env) == []


# ---------- a goal card in the chat goes to the goal store ----------


def test_a_goal_card_is_approved_by_the_goal_store_not_the_portfolio(env, monkeypatch, tmp_path):
    from src.core.goals import GoalStore
    from src.tools.approval_desk import ApprovalDesk
    from src.tools.goal_service import GoalService, describe

    goals = GoalService(GoalStore(tmp_path / "g.db"), env.service.registry)
    desk = ApprovalDesk(env.service.registry, {"portfolio": env.service, "goals": goals})
    monkeypatch.setattr(assistant, "get_approval_desk", lambda: desk)
    proposal = goals.propose_save("prof-1", "House", 50_000, 10, 0, 300, 6)
    env.orch.answer.return_value = Response(
        f"I've prepared your goal.\n\n{WAITING_NOTE}", agents=("goals",), labels=("Goals",),
        proposals=(ProposalView(proposal.id, proposal.title, tuple(describe(proposal))),),
        call_id="abc12345",
    )
    at = ask(env, "Save a House goal")
    assert goals.goals("prof-1") == []
    buttons(at)["Approve"].click().run()
    assert not at.exception
    assert [g.name for g in goals.goals("prof-1")] == ["House"] and saved(env) == []
    assert any("Saved: Save the goal 'House'" in s.value for s in at.success)
