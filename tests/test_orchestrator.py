"""Orchestrator: routing outcomes, parallel fan-out, combining checks, failures, call ids."""

import time
from unittest.mock import MagicMock

import pytest
import yaml

from src.agents.market_agent import MarketResponse
from src.agents.qa_agent import QAResponse
from src.core.config import CONFIG_PATH, build_settings
from src.core.disclaimer import (
    MARKET_DISCLAIMER,
    SHORT_DISCLAIMER,
    TAX_DISCLAIMER,
    strip_disclaimers,
    with_disclaimer,
)
from src.core.profile import Profile
from src.rag.citations import renumber_citations
from src.rag.retriever import Source
from src.utils.logging import current_call_id, get_logger, session_context, setup_logging
from src.workflow.orchestrator import (
    ERROR_ANSWER,
    AgentAnswer,
    Orchestrator,
    Specialist,
    market_specialist,
    qa_specialist,
)
from src.workflow.router import Route


def settings():
    return build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})


def src(title, number):
    return Source(title, f"https://example.com/{title}", "Intro", number)


def finance_answer():
    text = "An ETF is a basket of securities that trades like a stock [1]."
    return AgentAnswer(
        "finance_qa", "Finance Q&A", with_disclaimer(text, SHORT_DISCLAIMER),
        [src("etf", 1)], [], True,
    )


def tax_answer():
    text = "Long-term gains are taxed at lower rates [2]."
    return AgentAnswer(
        "tax_education", "Tax Education", with_disclaimer(text, TAX_DISCLAIMER),
        [src("gains", 2)], [], True,
    )


def market_answer():
    text = "VTI trades at $359.80, up 1.2% (as of 14:02 UTC, live)."
    return AgentAnswer(
        "market", "Market", with_disclaimer(text, MARKET_DISCLAIMER), [],
        ["VTI · Yahoo Finance · as of 14:02 UTC · live"], True,
    )


def spec(label, answer, disclaimer, delay=0.0, boom=False, calls=None):
    def run(question, history, profile, call_id):
        if calls is not None:
            calls.append((question, history, profile, call_id, current_call_id()))
        get_logger("test.specialist").info("specialist ran label=%s", label)
        time.sleep(delay)
        if boom:
            raise RuntimeError("secret internals")
        return answer

    return Specialist(label, disclaimer, run)


def build(route, specialists, merged="Combined [1].", llm_error=None):
    router = MagicMock()
    router.route.return_value = route
    llm = MagicMock()
    if llm_error:
        llm.complete.side_effect = llm_error
    else:
        llm.complete.return_value = merged
    return Orchestrator(specialists, settings(), llm=llm, router=router), router, llm


def agents_route(*names, confidence=0.9):
    return Route("agents", tuple(names), confidence)


ALL = {
    "finance_qa": spec("Finance Q&A", finance_answer(), SHORT_DISCLAIMER),
    "tax_education": spec("Tax Education", tax_answer(), TAX_DISCLAIMER),
    "market": spec("Market", market_answer(), MARKET_DISCLAIMER),
}


# ---------- no specialist needed ----------


@pytest.mark.parametrize("kind", ["clarify", "out_of_scope"])
def test_clarifying_and_out_of_scope_replies_come_from_the_router(kind):
    calls = []
    specialists = {"market": spec("Market", market_answer(), MARKET_DISCLAIMER, calls=calls)}
    orch, _, llm = build(Route(kind, message="Which stock?", confidence=0.2), specialists)
    res = orch.answer("hmm")
    assert res.kind == kind and res.answer == "Which stock?"
    assert res.agents == () and res.sources == [] and not calls and not llm.complete.called
    assert len(res.call_id) == 8


# ---------- one specialist ----------


def test_one_specialist_passes_through_unchanged_with_no_extra_model_call():
    orch, _, llm = build(agents_route("finance_qa"), ALL)
    res = orch.answer("What is an ETF?")
    part = finance_answer()
    assert res.kind == "answer" and res.answer == part.answer
    assert res.agents == ("finance_qa",) and res.labels == ("Finance Q&A",)
    assert res.sources == part.sources and res.grounded and res.synthesis is None
    assert not llm.complete.called


def test_market_data_notes_are_returned_for_one_specialist():
    orch, _, _ = build(agents_route("market"), ALL)
    assert orch.answer("VTI?").data_notes == ["VTI · Yahoo Finance · as of 14:02 UTC · live"]


def test_question_history_and_profile_reach_the_router_and_specialist():
    calls = []
    specialists = {"market": spec("Market", market_answer(), MARKET_DISCLAIMER, calls=calls)}
    orch, router, _ = build(agents_route("market"), specialists)
    profile = Profile(id="p1", name="Sam", level="beginner", goals=[], risk="conservative")
    history = [{"role": "user", "content": "hi"}]
    res = orch.answer("and Apple?", history, profile)
    assert router.route.call_args.args == ("and Apple?", history)
    question, hist, prof, call_id, _ = calls[0]
    assert (question, hist, prof) == ("and Apple?", history, profile) and call_id == res.call_id


# ---------- two specialists ----------


def test_two_specialists_run_in_parallel_and_share_the_call_id():
    calls = []
    specialists = {
        "finance_qa": spec("Finance Q&A", finance_answer(), SHORT_DISCLAIMER, 0.3, calls=calls),
        "market": spec("Market", market_answer(), MARKET_DISCLAIMER, 0.3, calls=calls),
    }
    orch, _, _ = build(agents_route("finance_qa", "market"), specialists, "Both [1].")
    start = time.perf_counter()
    res = orch.answer("What is an ETF and what is VTI at?")
    assert time.perf_counter() - start < 0.55  # about 0.3 s, not 0.6 s
    assert len(calls) == 2
    assert {c[3] for c in calls} == {res.call_id}  # the id passed to each specialist
    assert {c[4] for c in calls} == {res.call_id}  # and active inside each worker thread


def test_combined_answer_has_one_model_call_labels_sources_notes_and_disclaimers():
    orch, _, llm = build(
        agents_route("tax_education", "market"), ALL,
        "Long-term gains get lower rates [1], and VTI trades at $359.80.",
    )
    res = orch.answer("Explain capital gains tax and what VTI is at")
    assert llm.complete.call_count == 1 and res.synthesis == "llm"
    assert res.labels == ("Tax Education", "Market")
    assert [s.title for s in res.sources] == ["gains"] and res.sources[0].number == 1
    assert res.data_notes == ["VTI · Yahoo Finance · as of 14:02 UTC · live"]
    assert TAX_DISCLAIMER in res.answer and MARKET_DISCLAIMER in res.answer
    assert SHORT_DISCLAIMER not in res.answer.replace(TAX_DISCLAIMER, "").replace(
        MARKET_DISCLAIMER, ""
    )
    assert res.answer.count(TAX_DISCLAIMER) == 1  # one set, not one per specialist


def test_two_cited_answers_get_one_shared_numbering():
    orch, _, llm = build(
        agents_route("finance_qa", "tax_education"), ALL,
        "ETFs are baskets [1]; long-term gains are taxed less [2].",
    )
    res = orch.answer("What is an ETF and how are gains taxed?")
    sent = llm.complete.call_args.args[0][1]["content"]
    assert "[1]" in sent and "[2]" in sent and sent.count("[1]") == 1  # tax's [2] stays [2]
    assert [(s.number, s.title) for s in res.sources] == [(1, "etf"), (2, "gains")]
    assert res.synthesis == "llm"


def test_numbers_clash_is_resolved_when_both_parts_used_the_same_marker():
    a = AgentAnswer("finance_qa", "Finance Q&A", "ETF basics [1].", [src("etf", 1)], [], True)
    b = AgentAnswer("tax_education", "Tax Education", "Gains tax [1].", [src("gains", 1)], [], True)
    specialists = {
        "finance_qa": spec("Finance Q&A", a, SHORT_DISCLAIMER),
        "tax_education": spec("Tax Education", b, TAX_DISCLAIMER),
    }
    orch, _, llm = build(
        agents_route("finance_qa", "tax_education"), specialists, "Basics [1] and tax [2]."
    )
    res = orch.answer("both")
    sent = llm.complete.call_args.args[0][1]["content"]
    assert "ETF basics [1]" in sent and "Gains tax [2]" in sent
    assert [(s.number, s.title) for s in res.sources] == [(1, "etf"), (2, "gains")]


def test_only_passages_the_combined_answer_cites_are_returned():
    a = AgentAnswer("finance_qa", "Finance Q&A", "A [1]. B [2].", [src("a1", 1), src("a2", 2)],
                    [], True)
    b = AgentAnswer("tax_education", "Tax Education", "G [1].", [src("g", 1)], [], True)
    specialists = {
        "finance_qa": spec("Finance Q&A", a, SHORT_DISCLAIMER),
        "tax_education": spec("Tax Education", b, TAX_DISCLAIMER),
    }
    orch, _, _ = build(agents_route("finance_qa", "tax_education"), specialists, "A [1], G [3].")
    res = orch.answer("q")
    assert res.synthesis == "llm"
    assert [(s.number, s.title) for s in res.sources] == [(1, "a1"), (3, "g")]


def test_the_combine_prompt_gets_the_profile_but_never_the_name():
    profile = Profile(id="p1", name="Sam Secret", level="beginner", goals=[], risk="moderate")
    orch, _, llm = build(agents_route("finance_qa", "market"), ALL, "Basket [1]. VTI $359.80.")
    orch.answer("q", profile=profile)
    system = llm.complete.call_args.args[0][0]["content"]
    assert "beginner" in system and "Sam Secret" not in system


# ---------- the combined answer is checked ----------


@pytest.mark.parametrize(
    "merged",
    [
        "VTI trades at $500.00 and ETFs are baskets [1].",   # a figure that was never given
        "VTI is up 9.9% and ETFs are baskets [1].",           # an invented percentage
        "ETFs are baskets [7] and VTI is $359.80.",            # a citation to nothing
        "ETFs are baskets and VTI is $359.80.",                # every citation dropped
        "",                                                    # empty
    ],
)
def test_a_bad_combined_answer_falls_back_to_the_plain_join(merged):
    orch, _, _ = build(agents_route("finance_qa", "market"), ALL, merged)
    res = orch.answer("q")
    assert res.synthesis == "fallback"
    assert "**Finance Q&A**" in res.answer and "**Market**" in res.answer
    assert "$359.80" in res.answer and "[1]" in res.answer
    assert [s.title for s in res.sources] == ["etf"]


def test_a_failed_combine_call_falls_back_to_the_plain_join_and_is_logged(caplog):
    import logging

    orch, _, _ = build(
        agents_route("finance_qa", "market"), ALL, llm_error=RuntimeError("boom details")
    )
    with caplog.at_level(logging.ERROR, logger="finsight"):
        res = orch.answer("q")
    assert res.synthesis == "fallback" and "boom" not in res.answer
    assert any(r.exc_info for r in caplog.records)


def test_figures_with_commas_and_spacing_still_match_the_originals():
    a = AgentAnswer("market", "Market", "It is $1,200.50 today.", [], ["n"], True)
    b = AgentAnswer("finance_qa", "Finance Q&A", "Basics [1].", [src("etf", 1)], [], True)
    specialists = {
        "market": spec("Market", a, MARKET_DISCLAIMER),
        "finance_qa": spec("Finance Q&A", b, SHORT_DISCLAIMER),
    }
    orch, _, _ = build(agents_route("market", "finance_qa"), specialists, "At $1200.50 [1].")
    assert orch.answer("q").synthesis == "llm"


# ---------- failures ----------


def test_if_one_of_two_fails_the_other_answers_with_a_note():
    failed = AgentAnswer("market", "Market", ERROR_ANSWER, error=ERROR_ANSWER)
    specialists = {
        "finance_qa": ALL["finance_qa"],
        "market": spec("Market", failed, MARKET_DISCLAIMER),
    }
    orch, _, llm = build(agents_route("finance_qa", "market"), specialists)
    res = orch.answer("q")
    assert res.kind == "answer" and res.error is None and res.grounded
    assert "ETF is a basket" in res.answer and "couldn't answer the Market part" in res.answer
    assert not llm.complete.called and res.sources == finance_answer().sources


def test_a_crashing_specialist_is_contained(caplog):
    import logging

    specialists = {
        "finance_qa": ALL["finance_qa"],
        "market": spec("Market", market_answer(), MARKET_DISCLAIMER, boom=True),
    }
    orch, _, _ = build(agents_route("finance_qa", "market"), specialists)
    with caplog.at_level(logging.ERROR, logger="finsight"):
        res = orch.answer("q")
    assert "secret internals" not in res.answer and "couldn't answer the Market" in res.answer
    assert any(r.exc_info for r in caplog.records)


def test_if_everything_fails_the_response_is_a_friendly_error():
    specialists = {"market": spec("Market", market_answer(), MARKET_DISCLAIMER, boom=True)}
    orch, _, _ = build(agents_route("market"), specialists)
    res = orch.answer("q")
    assert res.kind == "error" and res.answer == ERROR_ANSWER and res.error
    assert res.call_id


def test_the_orchestrator_never_raises_even_if_the_router_does():
    orch, router, _ = build(agents_route("market"), ALL)
    router.route.side_effect = RuntimeError("router exploded")
    res = orch.answer("q")
    assert res.kind == "error" and res.answer == ERROR_ANSWER and res.call_id


def test_a_route_to_an_unavailable_specialist_is_an_error():
    specialists = {"market": ALL["market"]}
    orch, _, _ = build(agents_route("tax_education"), specialists)
    assert orch.answer("q").kind == "error"


def test_at_least_one_specialist_is_required():
    with pytest.raises(ValueError):
        Orchestrator({}, settings(), llm=MagicMock(), router=MagicMock())


# ---------- adapters to the real agents ----------


def test_qa_adapter_passes_the_call_id_and_maps_the_response():
    agent = MagicMock()
    agent.spec.disclaimer = TAX_DISCLAIMER
    agent.answer.return_value = QAResponse(
        "Answer [1].", [src("a", 1)], True, None, "tax_education"
    )
    sp = qa_specialist("tax_education", "Tax Education", agent)
    out = sp.run("q", [{"role": "user", "content": "x"}], None, "abcd1234")
    assert agent.answer.call_args.kwargs["call_id"] == "abcd1234"
    assert (out.agent, out.label, out.grounded) == ("tax_education", "Tax Education", True)
    assert out.sources[0].title == "a" and sp.disclaimer == TAX_DISCLAIMER


def test_market_adapter_passes_the_call_id_and_data_notes():
    agent = MagicMock()
    agent.answer.return_value = MarketResponse("VTI $1.", ["note"], [], True)
    out = market_specialist(agent).run("q", None, None, "abcd1234")
    assert agent.answer.call_args.kwargs["call_id"] == "abcd1234"
    assert out.data_notes == ["note"] and out.grounded and out.label == "Market"


# ---------- helpers ----------


def test_strip_disclaimers_removes_each_standard_line():
    for d in (SHORT_DISCLAIMER, TAX_DISCLAIMER, MARKET_DISCLAIMER):
        assert strip_disclaimers(with_disclaimer("Body.", d)) == "Body."
    assert strip_disclaimers("No disclaimer here.") == "No disclaimer here."


def test_renumber_citations_maps_drops_and_dedupes():
    assert renumber_citations("A [2] B [3, 2] C [9].", {2: 1, 3: 4}) == "A [1] B [4, 1] C."
    assert renumber_citations("Same [1, 2].", {1: 5, 2: 5}) == "Same [5]."


# ---------- one call id in the logs, privacy ----------


def test_a_fan_out_question_traces_under_one_call_id_and_logs_no_question_text(tmp_path):
    from src.utils.log_trace import trace

    log_file = tmp_path / "t.log"
    setup_logging("INFO", log_file)
    orch, _, _ = build(agents_route("finance_qa", "market"), ALL, "Basket [1]. VTI $359.80.")
    with session_context("sessorch"):
        res = orch.answer("A private question about my savings")
    lines = list(trace(res.call_id, log_file))
    text = "\n".join(lines)
    assert text.count("specialist ran") == 2  # both worker threads logged under this call id
    assert all("sessorch" in ln for ln in lines)  # and under the session id
    for marker in ("question received", "fan out agents=finance_qa,market",
                   "specialist done agent=finance_qa", "specialist done agent=market",
                   "answered kind=answer agents=finance_qa,market"):
        assert marker in text
    assert "private question" not in log_file.read_text()
    assert current_call_id() == "-"


# ---------- the real agents reuse a call id when given one ----------


def test_real_agents_use_the_given_call_id_and_make_their_own_otherwise():
    from src.agents.market_agent import MarketAgent
    from src.agents.qa_agent import FINANCE_QA, QAAgent
    from src.core.llm import ToolRun
    from src.core.tooling import ToolRegistry
    from src.rag.retriever import Retrieval

    llm = MagicMock()
    llm.complete_with_tools.return_value = ToolRun("Which ticker?", [])
    market = MarketAgent(settings(), llm=llm, registry=ToolRegistry())
    retriever = MagicMock()
    retriever.retrieve.return_value = Retrieval([])
    qa = QAAgent(FINANCE_QA, settings(), llm=MagicMock(), retriever=retriever)

    assert market.answer("which?", call_id="fixed001").call_id == "fixed001"
    assert qa.answer("what?", call_id="fixed002").call_id == "fixed002"
    assert market.answer("which?").call_id not in ("fixed001", "")
    assert qa.answer("what?").call_id not in ("fixed002", "")


def test_a_list_marker_in_the_originals_allows_its_members_to_be_cited_alone():
    a = AgentAnswer("finance_qa", "Finance Q&A", "Basics [1, 2].", [src("a", 1), src("b", 2)],
                    [], True)
    b = AgentAnswer("market", "Market", "VTI is $1.00.", [], ["n"], True)
    specialists = {
        "finance_qa": spec("Finance Q&A", a, SHORT_DISCLAIMER),
        "market": spec("Market", b, MARKET_DISCLAIMER),
    }
    orch, _, _ = build(agents_route("finance_qa", "market"), specialists, "One [1] two [2]. $1.00")
    res = orch.answer("q")
    assert res.synthesis == "llm" and [s.number for s in res.sources] == [1, 2]
    orch, _, _ = build(agents_route("finance_qa", "market"), specialists, "Ghost [3]. $1.00")
    assert orch.answer("q").synthesis == "fallback"


def test_a_combined_answer_that_drops_a_whole_part_is_rejected():
    # The market part's figures are gone ("no information on Tesla"): join instead.
    orch, _, _ = build(
        agents_route("tax_education", "market"), ALL,
        "Long-term gains get lower rates [1]. There is no information on prices.",
    )
    res = orch.answer("q")
    assert res.synthesis == "fallback" and "$359.80" in res.answer
    # And the reverse: the cited part is dropped but the price kept.
    orch, _, _ = build(
        agents_route("tax_education", "market"), ALL, "VTI trades at $359.80 right now."
    )
    assert orch.answer("q").synthesis == "fallback"


def test_a_part_with_nothing_checkable_is_not_blocked():
    plain = AgentAnswer("finance_qa", "Finance Q&A", "I found nothing on that.", [], [], False)
    specialists = {
        "finance_qa": spec("Finance Q&A", plain, SHORT_DISCLAIMER),
        "market": ALL["market"],
    }
    orch, _, _ = build(agents_route("finance_qa", "market"), specialists, "Nothing found. $359.80")
    assert orch.answer("q").synthesis == "llm"
