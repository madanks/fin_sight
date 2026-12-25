"""The router question set is well-formed, and the scoring logic is right (no model calls)."""

from unittest.mock import MagicMock

import pytest

from src.workflow.router import DEFAULT_ENABLED, Route
from src.workflow.router_eval import (
    Case,
    evaluate,
    load_cases,
    normalise,
    outcome_of,
    valid_outcome,
)

CASES = load_cases()


def test_the_set_is_big_enough_and_ids_are_unique():
    assert len(CASES) >= 30
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))


def test_every_case_has_a_question_and_valid_expected_outcomes():
    for case in CASES:
        assert case.question.strip(), case.id
        assert case.expect, case.id
        for outcome in case.expect:
            assert valid_outcome(outcome), (case.id, outcome)


def test_history_turns_are_well_formed():
    for case in CASES:
        for turn in case.history:
            assert turn["role"] in ("user", "assistant") and turn["content"], case.id


@pytest.mark.parametrize(
    "category",
    ["concept", "tax", "market", "news", "composite", "followup", "vague", "offtopic", "advice",
     "hard"],
)
def test_each_kind_of_question_is_covered(category):
    assert sum(c.category == category for c in CASES) >= 2


def test_both_one_and_two_agent_outcomes_are_expected_somewhere():
    outcomes = {o for c in CASES for o in c.expect}
    assert any("+" in o for o in outcomes)
    assert {"clarify", "out_of_scope", "finance_qa", "tax_education", "market", "news"} <= outcomes


def test_expected_agents_are_only_ones_the_router_can_pick_today():
    # Cases for specialists that do not exist yet must expect a clarifying question instead.
    for case in CASES:
        for outcome in case.expect:
            if outcome not in ("clarify", "out_of_scope"):
                assert set(outcome.split("+")) <= set(DEFAULT_ENABLED), (case.id, outcome)


# ---------- scoring ----------


def test_outcome_names_are_order_independent():
    assert normalise("market+finance_qa") == normalise("finance_qa+market") == "finance_qa+market"
    assert outcome_of(Route("agents", ("market", "finance_qa"), 0.9)) == "finance_qa+market"
    assert outcome_of(Route("clarify", message="?")) == "clarify"
    assert outcome_of(Route("out_of_scope")) == "out_of_scope"


def fake_router(routes):
    router = MagicMock()
    router.route.side_effect = list(routes)
    return router


def test_a_case_passes_when_any_acceptable_outcome_matches():
    cases = [
        Case("a", "x", "q1", ("finance_qa", "market")),
        Case("b", "x", "q2", ("clarify",)),
        Case("c", "y", "q3", ("finance_qa+market",)),
    ]
    router = fake_router([
        Route("agents", ("market",), 0.9),       # acceptable
        Route("agents", ("finance_qa",), 0.9),   # wrong: wanted clarify
        Route("agents", ("market", "finance_qa"), 0.9),  # right, in the other order
    ])
    report = evaluate(router, cases)
    assert [r.passed for r in report.results] == [True, False, True]
    assert report.accuracy == pytest.approx(2 / 3)
    assert [m.case.id for m in report.misses] == ["b"]
    assert report.by_category() == {"x": (1, 2), "y": (1, 1)}


def test_history_is_passed_to_the_router():
    case = Case("f", "followup", "and Apple?", ("market",),
                history=({"role": "user", "content": "MSFT?"},))
    router = fake_router([Route("agents", ("market",), 0.9)])
    evaluate(router, [case])
    assert router.route.call_args.args == ("and Apple?", [{"role": "user", "content": "MSFT?"}])


def test_no_history_means_none():
    router = fake_router([Route("clarify")])
    evaluate(router, [Case("v", "vague", "hi", ("clarify",))])
    assert router.route.call_args.args[1] is None


def test_an_empty_report_has_zero_accuracy():
    assert evaluate(fake_router([]), []).accuracy == 0.0
