"""The Goals specialist inside the orchestrator: proposals travel to the UI, whole."""

from unittest.mock import MagicMock

from src.agents.goals_agent import WAITING_NOTE, GoalsResponse
from src.core.approval import ProposalView
from src.core.disclaimer import GOALS_DISCLAIMER, PORTFOLIO_DISCLAIMER, with_disclaimer
from src.workflow.orchestrator import AgentAnswer, goals_specialist
from tests.test_orchestrator import agents_route, build, spec

VIEW = ProposalView(
    "g123", "Save the goal 'House': $50,000 by 2036-01-15",
    ("Add 'House': $50,000 by 2036-01-15, $0 saved, $300/month, assumed 6% a year",),
)


def goals_answer():
    text = f"I've prepared your goal.\n\n{WAITING_NOTE}"
    return AgentAnswer("goals", "Goals", with_disclaimer(text, GOALS_DISCLAIMER), [],
                       ["Assumed yearly return: 4% low, 6% base, 8% high"], True,
                       proposals=(VIEW,))


def test_a_goal_proposal_passes_through_a_single_specialist():
    orch, _, llm = build(agents_route("goals"),
                         {"goals": spec("Goals", goals_answer(), GOALS_DISCLAIMER)})
    res = orch.answer("Save a House goal")
    assert res.kind == "answer" and res.proposals == (VIEW,) and res.agents == ("goals",)
    assert res.labels == ("Goals",) and not llm.complete.called
    assert res.answer.count(GOALS_DISCLAIMER) == 1
    assert res.data_notes == ["Assumed yearly return: 4% low, 6% base, 8% high"]


def test_the_waiting_sentence_cannot_be_dropped_when_combined_with_portfolio():
    portfolio = AgentAnswer(
        "portfolio", "Portfolio",
        with_disclaimer("Your portfolio is $2,500.", PORTFOLIO_DISCLAIMER), [], [], True)
    sp = {"goals": spec("Goals", goals_answer(), GOALS_DISCLAIMER),
          "portfolio": spec("Portfolio", portfolio, PORTFOLIO_DISCLAIMER)}
    orch, _, _ = build(agents_route("goals", "portfolio"), sp,
                       "I prepared your goal. Your portfolio is $2,500.")  # note dropped
    res = orch.answer("q")
    assert res.synthesis == "llm" and res.proposals == (VIEW,)
    assert res.answer.count(WAITING_NOTE) == 1
    assert res.answer.count(GOALS_DISCLAIMER) == 1
    assert res.answer.count(PORTFOLIO_DISCLAIMER) == 1


def test_a_blocked_goal_answer_carries_no_proposal():
    bad = AgentAnswer("goals", "Goals", "You should definitely buy more stocks to get there.",
                      [], [], True, proposals=(VIEW,))
    orch, _, _ = build(agents_route("goals"), {"goals": spec("Goals", bad, GOALS_DISCLAIMER)})
    res = orch.answer("q")
    assert res.kind == "declined" and res.proposals == ()


def test_the_adapter_turns_the_agents_response_into_an_agent_answer():
    agent = MagicMock()
    agent.answer.return_value = GoalsResponse(
        "Hello", data_notes=["Assumed yearly return: 4% low, 6% base, 8% high"], grounded=True,
        proposals=[VIEW])
    sp = goals_specialist(agent)
    out = sp.run("q", [{"role": "user", "content": "x"}], "profile", "call42")
    agent.answer.assert_called_once_with("q", [{"role": "user", "content": "x"}], "profile",
                                         call_id="call42")
    assert (out.agent, out.label, out.grounded, out.proposals) == (
        "goals", "Goals", True, (VIEW,))
    assert sp.disclaimer == GOALS_DISCLAIMER
