"""Score the Q&A specialists on the labelled question set and save the results.

    python scripts/eval_qa.py                # all cases, target 85%
    python scripts/eval_qa.py -v --target 0.9

Uses the real model and the real index: 20 questions, each with one retrieval, one answer and
one judge call (about three minutes and a few cents). Results are saved to
``docs/eval/qa_results.json``. Exit code 1 if the pass rate is below the target.
Every call is logged under session id "eval-qa" (``python scripts/trace_logs.py eval-qa``).

Run it with the LangSmith keys blank if you do not want traces sent:
    LANGSMITH_API_KEY="" LANGCHAIN_API_KEY="" python scripts/eval_qa.py
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.qa_agent import finance_qa, tax_education  # noqa: E402
from src.core.config import get_settings  # noqa: E402
from src.core.llm import LLMClient  # noqa: E402
from src.rag.retriever import Retriever  # noqa: E402
from src.utils.logging import session_context, setup_logging  # noqa: E402
from src.workflow.qa_eval import (  # noqa: E402
    CASES_PATH,
    JUDGE_PROMPT,
    Faithfulness,
    QACase,
    evaluate,
    load_cases,
)

RESULTS_PATH = Path(__file__).resolve().parents[1] / "docs" / "eval" / "qa_results.json"


class RealAnswerer:
    def __init__(self, settings, llm: LLMClient):
        self._settings = settings
        self._retriever = Retriever(settings, llm=llm)
        self._agents = {
            "finance_qa": finance_qa(settings=settings, llm=llm, retriever=self._retriever),
            "tax_education": tax_education(settings=settings, llm=llm, retriever=self._retriever),
        }

    def retrieve(self, case: QACase):
        agent = self._agents[case.agent]
        retrieval = self._retriever.retrieve(case.question, list(agent.spec.categories), None)
        if not retrieval:
            return [], ""
        return [h.chunk.article_id for h in retrieval.hits], retrieval.context

    def answer(self, case: QACase):
        response = self._agents[case.agent].answer(case.question)
        ids = list(dict.fromkeys(_article_id(self._settings, s.title) for s in response.sources))
        return response.answer, ids, response.grounded


_TITLES: dict[str, str] = {}


def _article_id(settings, title: str) -> str:
    """Map a cited source title back to its article id."""
    if not _TITLES:
        from src.rag.knowledge import load_articles

        for a in load_articles(settings.rag.knowledge_dir):
            _TITLES[a.title] = a.id
    return _TITLES.get(title, title)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--target", type=float, default=0.85)
    parser.add_argument("--no-save", action="store_true", help="do not write the results file")
    parser.add_argument("-v", "--verbose", action="store_true", help="show every case")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level, settings.storage.data_dir / "logs" / "finsight.log")
    llm = LLMClient(settings)

    def judge(passages: str, answer: str) -> Faithfulness:
        messages = [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"Passages:\n{passages}\n\nAnswer:\n{answer}"},
        ]
        return llm.complete_structured(messages, Faithfulness)

    cases = load_cases(args.cases)
    with session_context("eval-qa"):
        report = evaluate(RealAnswerer(settings, llm), judge, cases)

    for r in report.results:
        if args.verbose or not r.passed:
            flags = f"retr={int(r.retrieved)} cite={int(r.cited)} terms={int(r.terms)} " \
                    f"faith={int(r.faithful)}"
            print(f"{'ok  ' if r.passed else 'MISS'} {r.case.id:24} {flags}  "
                  f"cited={','.join(r.cited_articles) or '-'}")
            if not r.faithful:
                print(f"       judge: {r.judge_reason}")
    print()
    for name, (ok, total) in report.summary().items():
        print(f"  {name:10} {ok}/{total}")
    print(f"\nPass rate: {report.passed}/{len(report.results)} = {report.accuracy:.0%} "
          f"(target {args.target:.0%})")

    if not args.no_save:
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps({
            "run_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "model": settings.llm.model,
            "judge_model": settings.llm.model,
            "summary": {k: {"passed": a, "total": b} for k, (a, b) in report.summary().items()},
            "cases": [
                {
                    "id": r.case.id, "agent": r.case.agent, "question": r.case.question,
                    "passed": r.passed, "retrieved": r.retrieved, "cited": r.cited,
                    "terms": r.terms, "faithful": r.faithful,
                    "unsupported_claims": r.unsupported_claims, "judge_reason": r.judge_reason,
                    "cited_articles": list(r.cited_articles), "answer": r.answer,
                }
                for r in report.results
            ],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved {RESULTS_PATH.relative_to(RESULTS_PATH.parents[2])}")
    return 0 if report.accuracy >= args.target else 1


if __name__ == "__main__":
    sys.exit(main())
