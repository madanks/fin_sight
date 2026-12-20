"""Saved answers for repeated education questions.

A definition question ("What is an ETF?") has the same answer for the same kind of reader
every time, but without a cache each repeat pays for a routing call, an embedding and an
answer: about 3 seconds and a tenth of a cent. This store keeps the finished answer so a
repeat is instant and free.

Rules that keep it safe (the orchestrator enforces who may use it):

- Only answers from the knowledge-base specialists (Finance Q&A, Tax Education) are saved.
  Prices, portfolios and goals change, so they never come from here.
- Only the first message of a chat is saved or served: a follow-up depends on the history.
- The key mixes in the normalised question, the reader's level, risk and goals, the model,
  the specialists' prompts and a signature of the knowledge-base files. Edit an article or a
  prompt and older answers stop matching, so nothing stale is served.
- The key is a hash. The question text is never stored; the saved answer text is, in
  ``<data_dir>/answer_cache.db`` (git-ignored, like every other local store).
- Entries expire (``cache.answers.ttl_hours``) and the table is capped
  (``cache.answers.max_entries``, oldest dropped first).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

log = get_logger(__name__)

_SPACES = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?!.]+$")


def normalise(question: str) -> str:
    """Same question, different spacing, case or end punctuation -> same key."""
    return _TRAILING.sub("", _SPACES.sub(" ", question.strip().casefold()))


def knowledge_signature(knowledge_dir: Path) -> str:
    """A short fingerprint of the knowledge-base files (names, sizes, modified times)."""
    h = hashlib.sha256()
    try:
        for path in sorted(Path(knowledge_dir).rglob("*.md")):
            st = path.stat()
            h.update(f"{path.name}:{st.st_size}:{st.st_mtime_ns};".encode())
    except OSError:
        return "unknown"
    return h.hexdigest()[:16]


def make_key(question: str, profile_parts: list[str], version: str) -> str:
    """Hash of everything that can change the answer. The name is never part of it."""
    material = json.dumps([version, normalise(question), profile_parts], ensure_ascii=True)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class AnswerCache:
    def __init__(self, db_path: Path | str, ttl_hours: float = 24, max_entries: int = 500) -> None:
        self._path = Path(db_path)
        self._ttl = ttl_hours * 3600
        self._max = max_entries
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS answers ("
                "key TEXT PRIMARY KEY, created REAL NOT NULL, payload TEXT NOT NULL)"
            )

    @classmethod
    def from_settings(cls, settings: Any) -> AnswerCache | None:
        cfg = getattr(settings, "answer_cache", None)
        if cfg is None or not cfg.enabled:
            return None
        return cls(settings.storage.data_dir / "answer_cache.db", cfg.ttl_hours, cfg.max_entries)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=5)

    def get(self, key: str) -> dict | None:
        """The saved answer, or None (a miss, an expired entry, or any storage problem)."""
        try:
            with self._lock, self._connect() as conn:
                row = conn.execute(
                    "SELECT created, payload FROM answers WHERE key = ?", (key,)
                ).fetchone()
            if row is None or time.time() - row[0] > self._ttl:
                return None
            return json.loads(row[1])
        except Exception as exc:  # a cache problem must never stop an answer
            log.warning("answer cache read failed error=%s", type(exc).__name__)
            return None

    def put(self, key: str, payload: dict) -> None:
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO answers (key, created, payload) VALUES (?, ?, ?)",
                    (key, time.time(), json.dumps(payload)),
                )
                conn.execute("DELETE FROM answers WHERE created < ?", (time.time() - self._ttl,))
                conn.execute(
                    "DELETE FROM answers WHERE key NOT IN "
                    "(SELECT key FROM answers ORDER BY created DESC LIMIT ?)", (self._max,),
                )
        except Exception as exc:
            log.warning("answer cache write failed error=%s", type(exc).__name__)

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
