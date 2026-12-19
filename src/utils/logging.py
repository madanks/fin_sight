"""Application logging.

Every log line looks like::

    2026-12-18 23:55:42 | INFO    | 5b1e07aa | 86300ebe | src.rag.retriever | retrieve ...
                          level      session    call    logger

- The **session id** (first id) identifies one browser session. It stays the
  same for every click and chat message that user makes.
- The **call id** (second id) identifies one call: one chat question, or one
  page run. Every line logged while handling that call, from any module,
  carries the same call id, and every new question gets its own.

Trace either one with the trace tool (it also reads the rotated files)::

    python scripts/trace_logs.py 86300ebe      # one call
    python scripts/trace_logs.py 5b1e07aa      # a whole session

Conventions for log messages (see the README for the longer version):

- Messages are short ``event key=value key=value`` lines, easy to grep.
- DEBUG: detail for diagnosing (cache hits, scores). INFO: things that
  happened (a question answered, a profile created, a provider used).
  WARNING: something failed but the app coped (provider down, stale data
  served, daily limit reached). ERROR / ``log.exception``: a failure the
  user saw.
- Never log secrets (API keys, URLs that contain them), profile names or
  goals, or full user questions. Ids, counts, lengths and timings are fine.
"""

from __future__ import annotations

import logging
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path

_FORMAT = (
    "%(asctime)s | %(levelname)-7s | %(session_id)s | %(call_id)s | %(name)s | %(message)s"
)
NO_ID = "-"
_session_id: ContextVar[str] = ContextVar("session_id", default=NO_ID)
_call_id: ContextVar[str] = ContextVar("call_id", default=NO_ID)

LOG_FILE_MAX_BYTES = 1_000_000
LOG_FILE_BACKUPS = 3  # finsight.log plus three older files, about 4 MB at most


class _IdFilter(logging.Filter):
    """Adds the current session and call ids to every record, whichever library logged it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.session_id = _session_id.get()
        record.call_id = _call_id.get()
        return True


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def current_session_id() -> str:
    return _session_id.get()


def current_call_id() -> str:
    return _call_id.get()


@contextmanager
def session_context(session_id: str) -> Iterator[str]:
    """Tag everything logged inside the block with a session id."""
    token = _session_id.set(session_id)
    try:
        yield session_id
    finally:
        _session_id.reset(token)


@contextmanager
def call_context(call_id: str | None = None, new: bool = False) -> Iterator[str]:
    """Give everything logged inside the block one call id.

    By default a nested block keeps the id of the call it runs inside, so a
    market lookup made while answering a question is traced under that
    question. Pass ``new=True`` to start a separate call (for example one chat
    question inside a page run).
    """
    outer = _call_id.get()
    if call_id is None and outer != NO_ID and not new:
        yield outer
        return
    token = _call_id.set(call_id or new_id())
    try:
        yield _call_id.get()
    finally:
        _call_id.reset(token)


def _has_handler(root: logging.Logger, marker: str) -> bool:
    return any(getattr(h, "_finsight", None) == marker for h in root.handlers)


def setup_logging(level: str = "INFO", log_file: Path | str | None = None) -> None:
    """Configure root logging once; later calls only adjust the level.

    Logs go to stderr and, if ``log_file`` is given, to a rotating file too.
    """
    numeric = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    formatter = logging.Formatter(_FORMAT)

    if not _has_handler(root, "stderr"):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(formatter)
        handler.addFilter(_IdFilter())
        handler._finsight = "stderr"  # type: ignore[attr-defined]
        root.addHandler(handler)

    if log_file is not None and not _has_handler(root, f"file:{log_file}"):
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            path, maxBytes=LOG_FILE_MAX_BYTES, backupCount=LOG_FILE_BACKUPS, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(_IdFilter())
        file_handler._finsight = f"file:{log_file}"  # type: ignore[attr-defined]
        root.addHandler(file_handler)

    root.setLevel(numeric)
    # Keep third-party libraries quiet unless we are debugging.
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "pinecone", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # yfinance logs its own failures at ERROR (with raw HTTP bodies). Our providers log each
    # failure with the session and call ids, so silence the library's duplicate lines.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
