"""Run the router against the labelled question set and print its accuracy.

    python scripts/eval_router.py              # all cases, target 90%
    python scripts/eval_router.py --target 0.95 -v

Uses the real model (100 short calls, about two minutes and a few cents).
Exit code 1 if accuracy is below the target.
Every routing call is logged under session id "eval", so the run can be traced with
``python scripts/trace_logs.py eval``.
"""

import argparse
from dataclasses import replace
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.config import get_settings  # noqa: E402
from src.utils.logging import session_context, setup_logging  # noqa: E402
from src.workflow.router import Router  # noqa: E402
from src.workflow.router_eval import CASES_PATH, evaluate, load_cases  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--target", type=float, default=0.9)
    parser.add_argument("--router-model", help="route with this model instead of the config's")
    parser.add_argument("-v", "--verbose", action="store_true", help="show every case")
    args = parser.parse_args()

    settings = get_settings()
    if args.router_model:
        settings = replace(settings, router=replace(settings.router, model=args.router_model))
    setup_logging(settings.log_level, settings.storage.data_dir / "logs" / "finsight.log")
    cases = load_cases(args.cases)
    with session_context("eval"):
        report = evaluate(Router(settings), cases)

    for r in report.results:
        if args.verbose or not r.passed:
            mark = "ok  " if r.passed else "MISS"
            print(f"{mark} {r.case.id:26} got {r.outcome:22} {r.confidence:.2f}  "
                  f"want {' | '.join(r.case.expect)}")
    print("\nBy category:")
    for category, (ok, total) in sorted(report.by_category().items()):
        print(f"  {category:10} {ok}/{total}")
    passed = len(report.results) - len(report.misses)
    print(f"\nAccuracy: {passed}/{len(report.results)} = {report.accuracy:.0%} "
          f"(target {args.target:.0%})")
    return 0 if report.accuracy >= args.target else 1


if __name__ == "__main__":
    sys.exit(main())
