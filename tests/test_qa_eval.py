"""The Q&A eval: the labelled set is well formed and the scoring works (no model calls)."""

from pathlib import Path

import pytest

from src.rag.knowledge import load_articles
from src.utils.logging import session_context, setup_logging
from src.workflow.qa_eval import AGENTS, Faithfulness, QACase, evaluate, load_cases

KB = Path(__file__).resolve().parents[1] / "src" / "data" / "knowledge_base"
CASES = load_cases()
ARTICLES = {a.id: a for a in load_articles(KB)}


def test_the_set_has_twenty_cases_with_unique_ids_and_both_agents():
    assert len(CASES) == 20
    assert len({c.id for c in CASES}) == 20
    assert {c.agent for c in CASES} == set(AGENTS)
    assert sum(not c.expect_grounded for c in CASES) == 2


@pytest.mark.parametrize("case", [c for c in CASES if c.expect_grounded], ids=lambda c: c.id)
def test_each_answerable_case_names_real_articles_and_terms_that_are_in_them(case):
    assert case.expect_articles and case.expect_terms
    for article_id in case.expect_articles:
        assert article_id in ARTICLES, f"{case.id}: no article {article_id}"
    text = " ".join(ARTICLES[a].body.lower() for a in case.expect_articles)
    for term in case.expect_terms:
        assert term in text, f"{case.id}: '{term}' is not in the expected articles"


@pytest.mark.parametrize("case", [c for c in CASES if c.expect_grounded], ids=lambda c: c.id)
def test_a_tax_case_expects_a_tax_or_retirement_article_and_a_finance_case_does_not(case):
    categories = {ARTICLES[a].category for a in case.expect_articles}
    tax_side = {"taxes", "retirement"}
    if case.agent == "tax_education":
        assert categories & tax_side
    else:
        assert categories - {"taxes"}


@pytest.fixture
def logs(tmp_path):
    setup_logging("INFO", tmp_path / "t.log")
    return tmp_path / "t.log"


class FakeAnswerer:
    def __init__(self, shown, answer, cited, grounded=True):
        self.shown, self._answer, self.cited, self.grounded = shown, answer, cited, grounded

    def retrieve(self, case):
        return self.shown, "PASSAGE-TEXT"

    def answer(self, case):
        return self._answer, self.cited, self.grounded


CASE = QACase(
    id="c1", agent="finance_qa", question="QUESTION-ZEBRA",
    expect_articles=("a1",), expect_terms=("250,000",),
)
NEG = QACase(id="n1", agent="finance_qa", question="off topic", expect_grounded=False)


def clean_judge(passages, answer):
    return Faithfulness(unsupported_claims=0, reason="ok")


def test_a_correct_cited_supported_answer_passes():
    report = evaluate(FakeAnswerer(["a1"], "It is $250,000 [1].", ["a1"]), clean_judge, [CASE])
    r = report.results[0]
    assert r.passed and r.retrieved and r.cited and r.terms and r.faithful
    assert report.summary()["passed"] == (1, 1)


@pytest.mark.parametrize("shown,answer,cited,flag", [
    ([], "It is $250,000 [1].", ["a1"], "retrieved"),
    (["a1"], "It is $250,000.", [], "cited"),
    (["a1"], "It is $100,000 [1].", ["a1"], "terms"),
])
def test_each_check_can_fail_on_its_own(shown, answer, cited, flag):
    r = evaluate(FakeAnswerer(shown, answer, cited), clean_judge, [CASE]).results[0]
    assert not r.passed and not getattr(r, flag)


def test_an_unsupported_claim_fails_the_case_and_is_reported():
    def judge(passages, answer):
        return Faithfulness(unsupported_claims=2, reason="the date is not in the passages")

    r = evaluate(FakeAnswerer(["a1"], "It is $250,000 [1].", ["a1"]), judge, [CASE]).results[0]
    assert not r.passed and not r.faithful and r.unsupported_claims == 2
    assert "date" in r.judge_reason


def test_the_judge_sees_the_passages_and_the_answer():
    seen = []

    def judge(passages, answer):
        seen.append((passages, answer))
        return Faithfulness(unsupported_claims=0, reason="ok")

    evaluate(FakeAnswerer(["a1"], "It is $250,000 [1].", ["a1"]), judge, [CASE])
    assert seen == [("PASSAGE-TEXT", "It is $250,000 [1].")]


def test_an_ungrounded_answer_to_an_answerable_case_fails_without_a_judge_call():
    calls = []
    answerer = FakeAnswerer([], "I can't find that.", [], grounded=False)
    r = evaluate(answerer, lambda *a: calls.append(a), [CASE]).results[0]
    assert not r.passed and not calls


def test_a_question_outside_the_knowledge_base_passes_only_with_no_sources():
    calls = []
    ok = evaluate(FakeAnswerer([], "No answer.", [], grounded=False),
                  lambda *a: calls.append(a), [NEG]).results[0]
    assert ok.passed and not calls
    bad = evaluate(FakeAnswerer(["a1"], "Made up [1].", ["a1"]), clean_judge, [NEG]).results[0]
    assert not bad.passed


def test_the_summary_counts_answerable_cases_for_retrieval_and_all_for_faithfulness():
    report = evaluate(FakeAnswerer(["a1"], "It is $250,000 [1].", ["a1"]), clean_judge,
                      [CASE, NEG])
    s = report.summary()
    assert s["retrieved"] == (1, 1) and s["faithful"] == (2, 2)


def test_the_log_has_case_ids_and_flags_but_no_question_or_answer(logs):
    with session_context("evalqa1"):
        evaluate(FakeAnswerer(["a1"], "ANSWER-ZEBRA $250,000 [1].", ["a1"]), clean_judge, [CASE])
    text = logs.read_text()
    assert "qa case id=c1 agent=finance_qa retrieved=True cited=True" in text
    assert "qa eval done cases=1 passed=1" in text
    assert "ZEBRA" not in text
