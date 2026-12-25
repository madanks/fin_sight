"""Start-up checks: is this Python and this setup able to run FinSight as designed?

The one that matters most before a demo: if ``yfinance`` is missing from the Python that runs
the app, every price silently falls back to Alpha Vantage and its 25 free calls a day, and a
"1Y" chart shows only about 100 daily bars. These checks make that visible at start-up instead.

Privacy: a check reports names and yes/no only. It never holds a key, a path or a user value.
Nothing here calls the network or a model.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.config import PROJECT_ROOT
from src.utils.logging import get_logger

log = get_logger(__name__)

OK, WARNING, ERROR = "ok", "warning", "error"


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # OK, WARNING or ERROR
    detail: str  # one short sentence, safe to show and to log


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def run_checks(
    settings: Any,
    *,
    module_present: Callable[[str], bool] | None = None,
    prefix: str | Path = sys.prefix,
    project_root: Path = PROJECT_ROOT,
) -> list[Check]:
    """Run every check. The keyword arguments let tests pretend to be another setup."""
    module_present = module_present or _module_present
    checks: list[Check] = []

    in_venv = Path(prefix).resolve() == (project_root / ".venv").resolve()
    checks.append(Check(
        "python",
        OK if in_venv else WARNING,
        "running from the project's .venv" if in_venv else
        "not running from the project's .venv; start the app with .venv/bin/python -m streamlit",
    ))

    if module_present("yfinance"):
        checks.append(Check("yfinance", OK, "installed: live prices come from Yahoo Finance"))
    else:
        checks.append(Check(
            "yfinance", WARNING,
            "not installed in this Python: every price falls back to Alpha Vantage "
            "(25 free calls a day, about 100 daily bars). Run: pip install -r requirements.txt",
        ))

    if not settings.mcp.enabled:
        checks.append(Check("mcp", OK, "off in config.yaml: market tools run directly"))
    elif module_present("mcp"):
        checks.append(Check("mcp", OK, "installed: market tools run through the MCP server"))
    else:
        checks.append(Check(
            "mcp", WARNING,
            "not installed in this Python: market tools run directly (the app still works). "
            "Run: pip install -r requirements.txt",
        ))

    secrets = settings.secrets
    checks.append(Check(
        "OPENAI_API_KEY",
        OK if secrets.openai_api_key else ERROR,
        "set" if secrets.openai_api_key else "missing: the assistant cannot answer without it",
    ))
    checks.append(Check(
        "PINECONE_API_KEY",
        OK if secrets.pinecone_api_key else WARNING,
        "set" if secrets.pinecone_api_key else "not set: search uses the local NumPy index",
    ))
    checks.append(Check(
        "ALPHA_VANTAGE_API_KEY",
        OK if secrets.alpha_vantage_api_key else WARNING,
        "set" if secrets.alpha_vantage_api_key else "not set: no backup if yfinance fails",
    ))

    kb = settings.rag.knowledge_dir
    has_articles = kb.is_dir() and any(kb.glob("*.md"))
    checks.append(Check(
        "knowledge base",
        OK if has_articles else ERROR,
        "articles found" if has_articles else "no articles found: Q&A has nothing to read",
    ))
    return checks


def problems(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.status != OK]


def visible_problems(checks: list[Check]) -> list[Check]:
    """What the app shows on screen: blocking errors, and a missing yfinance.

    The other warnings (no Pinecone key, no backup key, another Python) stay in the log and in
    Support info, so the page is not cluttered by things that have a working fallback.
    """
    return [c for c in checks if c.status == ERROR or (c.name == "yfinance" and c.status != OK)]


def summary(checks: list[Check]) -> str:
    """One line for Support info: names and status only."""
    bad = problems(checks)
    if not bad:
        return f"all {len(checks)} start-up checks passed"
    return "; ".join(f"{c.name} {c.status}" for c in bad)


def log_checks(checks: list[Check]) -> None:
    """One log line per check (names and short fixed sentences only)."""
    for c in checks:
        level = {OK: log.info, WARNING: log.warning, ERROR: log.error}[c.status]
        level("preflight check=%s status=%s detail=%s", c.name, c.status, c.detail)
    log.info("preflight done problems=%d of %d", len(problems(checks)), len(checks))
