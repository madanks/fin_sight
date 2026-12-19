"""Score the router against a labelled question set.

Used by ``scripts/eval_router.py`` (real model) and by tests (fake router). A case passes
when the router's outcome is one of the case's acceptable outcomes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.workflow.router import AGENT_DESCRIPTIONS, Route

CASES_PATH = Path(__file__).resolve().parents[2] / "tests" / "data" / "router_cases.yaml"
SPECIAL_OUTCOMES = ("clarify", "out_of_scope")


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    question: str
    expect: tuple[str, ...]
    history: tuple[dict[str, str], ...] = ()
    note: str = ""


@dataclass(frozen=True)
class Result:
    case: Case
    outcome: str
    confidence: float
    passed: bool


@dataclass
class Report:
    results: list[Result] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def misses(self) -> list[Result]:
        return [r for r in self.results if not r.passed]

    def by_category(self) -> dict[str, tuple[int, int]]:
        """category -> (passed, total)."""
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in self.results:
            counts[r.case.category][0] += r.passed
            counts[r.case.category][1] += 1
        return {k: (v[0], v[1]) for k, v in counts.items()}


def normalise(outcome: str) -> str:
    """'market+finance_qa' and 'finance_qa+market' are the same outcome."""
    return "+".join(sorted(outcome.split("+")))


def outcome_of(route: Route) -> str:
    return "+".join(sorted(route.agents)) if route.kind == "agents" else route.kind


def load_cases(path: Path = CASES_PATH) -> list[Case]:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        Case(
            id=c["id"],
            category=c["category"],
            question=c["question"],
            expect=tuple(normalise(e) for e in c["expect"]),
            history=tuple(c.get("history") or ()),
            note=c.get("note", ""),
        )
        for c in raw["cases"]
    ]


def valid_outcome(outcome: str) -> bool:
    return outcome in SPECIAL_OUTCOMES or all(p in AGENT_DESCRIPTIONS for p in outcome.split("+"))


def evaluate(router, cases: list[Case]) -> Report:
    """Run every case through ``router.route`` (it never raises) and score it."""
    report = Report()
    for case in cases:
        route = router.route(case.question, list(case.history) or None)
        outcome = outcome_of(route)
        report.results.append(
            Result(case, outcome, route.confidence, outcome in case.expect)
        )
    return report
