"""Score the Q&A specialists on a labelled question set.

Used by ``scripts/eval_qa.py`` (real model) and by tests (fakes). For each case it checks:

- retrieved:  one of the expected articles is among the passages the specialist was shown
- cited:      the answer cites one of the expected articles
- terms:      every expected term appears in the answer (a rough fact check)
- faithful:   a judge model finds no claim in the answer that the passages do not support

A case passes when all four hold. Questions the knowledge base cannot answer
(``expect_grounded: false``) pass when the answer has no sources.

Logging: one INFO line per case with the case id and the four flags, and a summary line.
Answers, passages and questions are never logged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, Field

from src.utils.logging import get_logger

log = get_logger(__name__)

CASES_PATH = Path(__file__).resolve().parents[2] / "tests" / "data" / "qa_cases.yaml"
AGENTS = ("finance_qa", "tax_education")

JUDGE_PROMPT = """You check whether an answer is supported by the passages it was written from.

Count the factual claims in the answer that the passages do NOT support: a number, a rule, a
name or a statement that does not appear in the passages or cannot be worked out from them.
General wording, a citation marker like [1], a disclaimer line and an offer to explain more are
not claims. Be strict about numbers and rules. Answer with the count and a short reason that
names the unsupported claim (no quotation of more than a few words)."""


class Faithfulness(BaseModel):
    unsupported_claims: int = Field(ge=0, description="Claims the passages do not support")
    reason: str = Field(description="One short sentence")


@dataclass(frozen=True)
class QACase:
    id: str
    agent: str
    question: str
    expect_articles: tuple[str, ...] = ()
    expect_terms: tuple[str, ...] = ()
    expect_grounded: bool = True
    note: str = ""


@dataclass(frozen=True)
class QAResult:
    case: QACase
    answer: str
    cited_articles: tuple[str, ...]
    retrieved: bool
    cited: bool
    terms: bool
    faithful: bool
    unsupported_claims: int
    judge_reason: str
    grounded: bool
    passed: bool
    seconds: float


@dataclass
class QAReport:
    results: list[QAResult] = field(default_factory=list)

    def _rate(self, flag: str, answerable_only: bool = True) -> tuple[int, int]:
        rows = [r for r in self.results if r.case.expect_grounded or not answerable_only]
        return sum(getattr(r, flag) for r in rows), len(rows)

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def accuracy(self) -> float:
        return self.passed / len(self.results) if self.results else 0.0

    def summary(self) -> dict[str, tuple[int, int]]:
        """metric -> (passed, total), over the answerable cases (and all cases for ``passed``)."""
        return {
            "retrieved": self._rate("retrieved"),
            "cited": self._rate("cited"),
            "terms": self._rate("terms"),
            "faithful": self._rate("faithful", answerable_only=False),
            "passed": (self.passed, len(self.results)),
        }

    @property
    def misses(self) -> list[QAResult]:
        return [r for r in self.results if not r.passed]


class Answerer(Protocol):
    """What the eval needs from a specialist and its retriever."""

    def retrieve(self, case: QACase) -> tuple[list[str], str]:
        """(article ids of the passages shown, the passage text shown)."""

    def answer(self, case: QACase) -> tuple[str, list[str], bool]:
        """(answer text, article ids of the cited sources, grounded)."""


def load_cases(path: Path = CASES_PATH) -> list[QACase]:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        QACase(
            id=c["id"],
            agent=c["agent"],
            question=c["question"],
            expect_articles=tuple(c.get("expect_articles") or ()),
            expect_terms=tuple(str(t).lower() for t in c.get("expect_terms") or ()),
            expect_grounded=c.get("expect_grounded", True),
            note=c.get("note", ""),
        )
        for c in raw["cases"]
    ]


def evaluate(answerer: Answerer, judge, cases: list[QACase]) -> QAReport:
    """Run every case. ``judge(passages, answer)`` returns a ``Faithfulness``."""
    report = QAReport()
    for case in cases:
        start = time.perf_counter()
        shown_ids, passages = answerer.retrieve(case)
        answer, cited_ids, grounded = answerer.answer(case)

        if case.expect_grounded:
            retrieved = any(a in shown_ids for a in case.expect_articles)
            cited = any(a in cited_ids for a in case.expect_articles)
            terms = all(t in answer.lower() for t in case.expect_terms)
            verdict = judge(passages, answer) if grounded else Faithfulness(
                unsupported_claims=0, reason="no passages, fixed answer"
            )
            faithful = verdict.unsupported_claims == 0
            passed = retrieved and cited and terms and faithful and grounded
        else:
            # Nothing to retrieve or cite: the answer must carry no sources.
            retrieved = cited = terms = True
            verdict = Faithfulness(unsupported_claims=0, reason="no sources expected")
            faithful = True
            passed = not cited_ids

        result = QAResult(
            case=case, answer=answer, cited_articles=tuple(cited_ids), retrieved=retrieved,
            cited=cited, terms=terms, faithful=faithful,
            unsupported_claims=verdict.unsupported_claims, judge_reason=verdict.reason,
            grounded=grounded, passed=passed, seconds=time.perf_counter() - start,
        )
        report.results.append(result)
        log.info(
            "qa case id=%s agent=%s retrieved=%s cited=%s terms=%s faithful=%s unsupported=%d "
            "passed=%s duration_ms=%d",
            case.id, case.agent, retrieved, cited, terms, faithful,
            verdict.unsupported_claims, passed, result.seconds * 1000,
        )
    s = report.summary()
    log.info(
        "qa eval done cases=%d passed=%d retrieved=%d/%d cited=%d/%d terms=%d/%d faithful=%d/%d",
        len(cases), report.passed, *s["retrieved"], *s["cited"], *s["terms"], *s["faithful"],
    )
    return report
