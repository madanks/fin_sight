"""The Portfolio specialist inside the orchestrator: proposals travel to the UI, whole."""

from unittest.mock import MagicMock

from src.agents.portfolio_agent import WAITING_NOTE, PortfolioResponse
from src.core.approval import ProposalView
from src.core.disclaimer import MARKET_DISCLAIMER, PORTFOLIO_DISCLAIMER, with_disclaimer
from src.workflow.orchestrator import AgentAnswer, portfolio_specialist
from tests.test_orchestrator import ALL, agents_route, build, spec

VIEW = ProposalView(
    "abc123", "Add 10 shares of VTI at $250.00", ("Add VTI: 10 shares at $250.00",)
)


def portfolio_answer(proposals=(VIEW,)):
    text = f"I've prepared adding VTI.\n\n{WAITING_NOTE}"
    return AgentAnswer(
        "portfolio", "Portfolio", with_disclaimer(text, PORTFOLIO_DISCLAIMER), [], [], True,
        proposals=tuple(proposals),
    )


def specialists(**extra):
    return {**ALL, "portfolio": spec("Portfolio", portfolio_answer(), PORTFOLIO_DISCLAIMER),
            **extra}


def test_a_proposal_passes_through_a_single_specialist():
    orch, _, llm = build(agents_route("portfolio"), specialists())
    res = orch.answer("Add 10 shares of VTI")
    assert res.kind == "answer" and res.proposals == (VIEW,) and res.agents == ("portfolio",)
    assert res.labels == ("Portfolio",) and not llm.complete.called
    assert res.answer.count(PORTFOLIO_DISCLAIMER) == 1


def test_proposals_survive_a_combined_answer():
    merged = "Your VTI is worth $2,500 and the price is $359.80."
    orch, _, _ = build(agents_route("portfolio", "market"), specialists(), merged)
    res = orch.answer("Add VTI and what is it trading at?")
    assert res.proposals == (VIEW,) and res.synthesis in ("llm", "fallback")


def test_the_waiting_sentence_cannot_be_dropped_by_the_merge():
    portfolio = AgentAnswer(
        "portfolio", "Portfolio", with_disclaimer(f"Prepared.\n\n{WAITING_NOTE}",
                                                  PORTFOLIO_DISCLAIMER),
        [], [], True, proposals=(VIEW,))
    market = AgentAnswer("market", "Market", with_disclaimer("VTI is $359.80.", MARKET_DISCLAIMER),
                         [], ["VTI · Yahoo Finance · as of 14:02 UTC · live"], True)
    sp = {"portfolio": spec("Portfolio", portfolio, PORTFOLIO_DISCLAIMER),
          "market": spec("Market", market, MARKET_DISCLAIMER)}
    orch, _, _ = build(agents_route("portfolio", "market"), sp,
                       "I prepared the change. VTI is $359.80.")  # the merge dropped the note
    res = orch.answer("q")
    assert res.synthesis == "llm" and res.answer.count(WAITING_NOTE) == 1
    assert res.answer.count(PORTFOLIO_DISCLAIMER) == 1 and res.answer.count(MARKET_DISCLAIMER) == 1


def test_if_the_other_specialist_fails_the_proposal_still_arrives():
    sp = specialists(market=spec("Market", ALL["market"].run(None, None, None, None),
                                 MARKET_DISCLAIMER, boom=True))
    orch, _, _ = build(agents_route("portfolio", "market"), sp)
    res = orch.answer("q")
    assert res.proposals == (VIEW,) and "couldn't answer the Market part" in res.answer


def test_an_answer_blocked_by_the_output_guardrail_carries_no_proposal():
    bad = AgentAnswer("portfolio", "Portfolio", "You should definitely buy more VTI now.", [],
                      [], True, proposals=(VIEW,))
    orch, _, _ = build(agents_route("portfolio"),
                       {"portfolio": spec("Portfolio", bad, PORTFOLIO_DISCLAIMER)})
    res = orch.answer("q")
    assert res.kind == "declined" and res.proposals == ()


def test_the_adapter_turns_the_agents_response_into_an_agent_answer():
    agent = MagicMock()
    agent.answer.return_value = PortfolioResponse(
        "Hello", data_notes=["VTI · Yahoo Finance · live"], grounded=True, proposals=[VIEW])
    sp = portfolio_specialist(agent)
    out = sp.run("q", [{"role": "user", "content": "x"}], "profile", "call42")
    agent.answer.assert_called_once_with("q", [{"role": "user", "content": "x"}], "profile",
                                         call_id="call42")
    assert (out.agent, out.label, out.grounded, out.proposals) == (
        "portfolio", "Portfolio", True, (VIEW,))
    assert sp.disclaimer == PORTFOLIO_DISCLAIMER
    assert out.data_notes == ["VTI · Yahoo Finance · live"]
