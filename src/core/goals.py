"""A user's savings goals, saved per profile in SQLite.

This module only stores and validates. Saved goals change through one door,
``GoalStore.apply_approved``, which accepts nothing but an ``ApprovedProposal`` of kind
``goals`` (see ``approval.py``), so no code path writes a goal a person did not approve.

Privacy: logs hold counts and ids only, never goal names or amounts.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.core.approval import ApprovedProposal
from src.core.config import Settings, get_settings
from src.core.goal_math import (
    MAX_AMOUNT,
    MAX_MONTHLY,
    MAX_YEARS,
    MIN_YEARS,
    GoalMathError,
    check_rate,
)
from src.utils.logging import get_logger

log = get_logger(__name__)

MAX_GOALS = 10
MAX_NAME_CHARS = 40


class GoalError(ValueError):
    """Bad goal data or a failed save. The message is safe to show the user."""


@dataclass(frozen=True)
class Goal:
    name: str
    target_amount: float
    target_date: str  # ISO date, fixed when the goal was set
    current_amount: float = 0.0  # already saved toward it
    monthly_contribution: float = 0.0
    annual_return: float = 6.0  # the assumed yearly return, in percent

    @property
    def key(self) -> str:
        return self.name.lower()

    def months_left(self, today: date | None = None) -> int:
        today = today or date.today()
        end = date.fromisoformat(self.target_date)
        return (end.year - today.year) * 12 + (end.month - today.month) - (end.day < today.day)


def key_of(name: object) -> str:
    return clean_name(name).lower()


def clean_name(name: object) -> str:
    text = " ".join(str(name or "").split())
    if not text:
        raise GoalError("Give the goal a short name, for example 'House deposit'.")
    if len(text) > MAX_NAME_CHARS:
        raise GoalError(f"The goal's name can be at most {MAX_NAME_CHARS} characters.")
    return text


def _number(value: object, what: str) -> float:
    if isinstance(value, bool):
        raise GoalError(f"Enter a number for the {what}.")
    try:
        number = float(str(value).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        raise GoalError(f"Enter a number for the {what}.") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise GoalError(f"Enter a number for the {what}.")
    return number


def add_years(start: date, years: float) -> date:
    """``start`` plus a (possibly fractional) number of years, to the nearest month."""
    months = round(years * 12)
    total = start.year * 12 + (start.month - 1) + months
    year, month = divmod(total, 12)
    day = min(start.day, 28)
    return date(year, month + 1, day)


def clean_goal(
    name: object, target_amount: object, years: object, current_amount: object = 0,
    monthly_contribution: object = 0, annual_return: object = 6.0, today: date | None = None,
) -> Goal:
    """Validate a goal that is due ``years`` from today. Raises ``GoalError``."""
    label = clean_name(name)
    target = _number(target_amount, "target amount")
    horizon = _number(years, "number of years")
    current = _number(current_amount if current_amount not in (None, "") else 0,
                      "amount saved so far")
    monthly = _number(monthly_contribution if monthly_contribution not in (None, "") else 0,
                      "monthly saving")
    rate = _number(annual_return, "assumed yearly return")
    if not 0 < target <= MAX_AMOUNT:
        raise GoalError(f"The target must be more than $0 and at most ${MAX_AMOUNT:,.0f}.")
    if not MIN_YEARS <= horizon <= MAX_YEARS:
        raise GoalError(f"The time frame must be between {MIN_YEARS} and {MAX_YEARS:.0f} years.")
    if not 0 <= current <= MAX_AMOUNT:
        raise GoalError("The amount saved so far must be between $0 and the maximum.")
    if not 0 <= monthly <= MAX_MONTHLY:
        raise GoalError(f"The monthly saving must be between $0 and ${MAX_MONTHLY:,.0f}.")
    try:
        rate = check_rate(rate)
    except GoalMathError as exc:
        raise GoalError(str(exc)) from None
    when = add_years(today or date.today(), horizon)
    return Goal(label, round(target, 2), when.isoformat(), round(current, 2), round(monthly, 2),
                round(rate, 2))


class GoalStore:
    """Goals per profile, in a SQLite file."""

    def __init__(self, db_path: Path | str | None = None, settings: Settings | None = None):
        if db_path is None:
            db_path = (settings or get_settings()).storage.data_dir / "goals.db"
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn = sqlite3.connect(":memory:") if self._path == ":memory:" else None
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS goals (
                    profile_id TEXT NOT NULL,
                    key TEXT NOT NULL,
                    name TEXT NOT NULL,
                    target_amount REAL NOT NULL,
                    target_date TEXT NOT NULL,
                    current_amount REAL NOT NULL,
                    monthly REAL NOT NULL,
                    annual_return REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (profile_id, key)
                )"""
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._memory_conn or sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            if self._memory_conn is None:
                conn.close()

    def list(self, profile_id: str) -> list[Goal]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM goals WHERE profile_id = ? ORDER BY target_date, key", (profile_id,)
            ).fetchall()
        return [_goal(r) for r in rows]

    def get(self, profile_id: str, name: object) -> Goal | None:
        key = key_of(name)
        return next((g for g in self.list(profile_id) if g.key == key), None)

    def apply_approved(self, approved: ApprovedProposal) -> int:
        """Write an approved proposal. The only way goals are ever changed.

        Each change is checked against what is saved right now; if a goal is not as it was
        when the proposal was made nothing is written. All changes are saved together or not
        at all. Returns how many goals were changed.
        """
        if not isinstance(approved, ApprovedProposal):
            raise TypeError("Goals can only be changed by an approved proposal.")
        proposal = approved.proposal
        if proposal.kind != "goals":
            raise GoalError("That approval is not for goals.")
        now = time.time()
        with self._connect() as conn:
            for change in proposal.changes:
                row = conn.execute(
                    "SELECT * FROM goals WHERE profile_id = ? AND key = ?",
                    (proposal.profile_id, change.symbol),
                ).fetchone()
                if (_goal(row) if row else None) != change.before:
                    raise GoalError(
                        "Your goals changed after this suggestion was made. "
                        "Please ask again so it is based on your current goals."
                    )
            total = conn.execute(
                "SELECT COUNT(*) FROM goals WHERE profile_id = ?", (proposal.profile_id,)
            ).fetchone()[0]
            adds = sum(1 for c in proposal.changes if c.before is None and c.after)
            removes = sum(1 for c in proposal.changes if c.before and c.after is None)
            if total + adds - removes > MAX_GOALS:
                raise GoalError(f"You can save at most {MAX_GOALS} goals.")
            for change in proposal.changes:
                if change.after is None:
                    conn.execute("DELETE FROM goals WHERE profile_id = ? AND key = ?",
                                 (proposal.profile_id, change.symbol))
                else:
                    g = change.after
                    conn.execute(
                        "INSERT OR REPLACE INTO goals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (proposal.profile_id, g.key, g.name, g.target_amount, g.target_date,
                         g.current_amount, g.monthly_contribution, g.annual_return, now),
                    )
        log.info("goals saved profile=%s changes=%d", proposal.profile_id, len(proposal.changes))
        return len(proposal.changes)


def _goal(row: sqlite3.Row) -> Goal:
    return Goal(row["name"], row["target_amount"], row["target_date"], row["current_amount"],
                row["monthly"], row["annual_return"])
