"""Check that this Python and setup can run FinSight as designed (no network, no model).

Usage (from the project root, with the Python you will start the app with):
    .venv/bin/python scripts/preflight.py

Exit code 1 if something blocks the app (a missing OpenAI key or no articles). Warnings, such as
yfinance missing from this Python, are printed but do not fail the check.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.config import get_settings  # noqa: E402
from src.core.preflight import ERROR, OK, run_checks  # noqa: E402

MARK = {OK: "ok     ", "warning": "WARNING", ERROR: "ERROR  "}


def main() -> int:
    checks = run_checks(get_settings())
    for c in checks:
        print(f"{MARK[c.status]} {c.name}: {c.detail}")
    failed = any(c.status == ERROR for c in checks)
    print("\nNot ready: fix the errors above." if failed else "\nReady to start the app.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
