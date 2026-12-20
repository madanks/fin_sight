"""A user's holdings: what they own, saved per profile in SQLite.

This module only stores and validates. Changing the saved portfolio goes through one door,
``PortfolioStore.apply_approved``, which accepts nothing but an ``ApprovedProposal`` (see
``approval.py``), so no code path can write a holding that a person did not approve.

Privacy: logs hold counts and ids only, never symbols, share counts or costs.
"""

from __future__ import annotations

import csv
import io
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from src.core.approval import ApprovedProposal
from src.core.config import Settings, get_settings
from src.utils.logging import get_logger
from src.utils.validation import ValidationError, clean_ticker

log = get_logger(__name__)

ASSET_CLASSES = ("stock", "bond", "cash", "other")
MAX_HOLDINGS = 50
MAX_SHARES = 10_000_000
MAX_COST = 10_000_000
MAX_CSV_CHARS = 20_000


class PortfolioError(ValueError):
    """Bad holding data or a failed save. The message is safe to show the user."""


@dataclass(frozen=True)
class Holding:
    symbol: str
    shares: float
    avg_cost: float  # average price paid per share
    asset_class: str = "stock"
    name: str = ""

    @property
    def cost_basis(self) -> float:
        return self.shares * self.avg_cost


def clean_holding(
    symbol: object, shares: object, avg_cost: object, asset_class: object = "stock",
    name: object = "",
) -> Holding:
    """Validate one holding. Raises ``PortfolioError`` with a friendly message."""
    try:
        sym = clean_ticker(symbol)
    except ValidationError as exc:
        raise PortfolioError(str(exc)) from None
    qty, cost = _number(shares, "shares"), _number(avg_cost, "average cost")
    if not 0 < qty <= MAX_SHARES:
        raise PortfolioError(f"Shares must be more than 0 and at most {MAX_SHARES:,}.")
    if not 0 <= cost <= MAX_COST:
        raise PortfolioError(f"The average cost must be between 0 and {MAX_COST:,}.")
    kind = str(asset_class or "stock").strip().lower()
    if kind not in ASSET_CLASSES:
        raise PortfolioError(f"The asset type must be one of: {', '.join(ASSET_CLASSES)}.")
    label = " ".join(str(name or "").split())[:80]
    return Holding(sym, round(qty, 6), round(cost, 4), kind, label)


def _number(value: object, what: str) -> float:
    if isinstance(value, bool):
        raise PortfolioError(f"Enter a number for the {what}.")
    try:
        number = float(str(value).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        raise PortfolioError(f"Enter a number for the {what}.") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise PortfolioError(f"Enter a number for the {what}.")
    return number


def parse_holdings_csv(text: object) -> list[Holding]:
    """Holdings from CSV text with the columns symbol, shares, avg_cost (and optionally
    name and asset_class). Rejects the whole file if any row is bad, saying which row."""
    if not isinstance(text, str) or not text.strip():
        raise PortfolioError("The file is empty.")
    if len(text) > MAX_CSV_CHARS:
        raise PortfolioError("That file is too large to import.")
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    columns = {(c or "").strip().lower() for c in reader.fieldnames or []}
    missing = {"symbol", "shares", "avg_cost"} - columns
    if missing:
        raise PortfolioError(
            "The file needs the columns symbol, shares and avg_cost "
            f"(missing: {', '.join(sorted(missing))})."
        )
    holdings: dict[str, Holding] = {}
    for number, raw in enumerate(reader, start=2):  # row 1 is the header
        row = {(k or "").strip().lower(): v for k, v in raw.items()}
        if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
            continue  # blank line
        try:
            holding = clean_holding(
                row.get("symbol"), row.get("shares"), row.get("avg_cost"),
                row.get("asset_class") or "stock", row.get("name") or "",
            )
        except PortfolioError as exc:
            raise PortfolioError(f"Row {number}: {exc}") from None
        if holding.symbol in holdings:
            raise PortfolioError(f"Row {number}: {holding.symbol} appears twice.")
        holdings[holding.symbol] = holding
    if not holdings:
        raise PortfolioError("The file has no holdings.")
    if len(holdings) > MAX_HOLDINGS:
        raise PortfolioError(f"A portfolio can hold at most {MAX_HOLDINGS} holdings.")
    return list(holdings.values())


class PortfolioStore:
    """Holdings per profile, in a SQLite file."""

    def __init__(self, db_path: Path | str | None = None, settings: Settings | None = None):
        if db_path is None:
            db_path = (settings or get_settings()).storage.data_dir / "portfolio.db"
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn = sqlite3.connect(":memory:") if self._path == ":memory:" else None
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS holdings (
                    profile_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    shares REAL NOT NULL,
                    avg_cost REAL NOT NULL,
                    asset_class TEXT NOT NULL,
                    name TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (profile_id, symbol)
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

    def list(self, profile_id: str) -> list[Holding]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM holdings WHERE profile_id = ? ORDER BY symbol", (profile_id,)
            ).fetchall()
        return [
            Holding(r["symbol"], r["shares"], r["avg_cost"], r["asset_class"], r["name"])
            for r in rows
        ]

    def get(self, profile_id: str, symbol: str) -> Holding | None:
        return next((h for h in self.list(profile_id) if h.symbol == symbol), None)

    def apply_approved(self, approved: ApprovedProposal) -> int:
        """Write an approved proposal. The only way holdings are ever changed.

        Every change is checked against what is saved right now: if the holding is not as it
        was when the proposal was made, nothing is written. All changes are saved together
        or not at all. Returns how many holdings were changed.
        """
        if not isinstance(approved, ApprovedProposal):
            raise TypeError("Holdings can only be changed by an approved proposal.")
        proposal = approved.proposal
        if approved.proposal.kind != "portfolio":
            raise PortfolioError("That approval is not for the portfolio.")
        now = time.time()
        with self._connect() as conn:
            for change in proposal.changes:
                row = conn.execute(
                    "SELECT shares, avg_cost, asset_class FROM holdings "
                    "WHERE profile_id = ? AND symbol = ?",
                    (proposal.profile_id, change.symbol),
                ).fetchone()
                saved = (row["shares"], row["avg_cost"], row["asset_class"]) if row else None
                expected = (
                    (change.before.shares, change.before.avg_cost, change.before.asset_class)
                    if change.before else None
                )
                if saved != expected:
                    raise PortfolioError(
                        "Your portfolio changed after this suggestion was made. "
                        "Please ask again so it is based on the current holdings."
                    )
            total = conn.execute(
                "SELECT COUNT(*) FROM holdings WHERE profile_id = ?", (proposal.profile_id,)
            ).fetchone()[0]
            adds = sum(1 for c in proposal.changes if c.before is None and c.after)
            removes = sum(1 for c in proposal.changes if c.before and c.after is None)
            if total + adds - removes > MAX_HOLDINGS:
                raise PortfolioError(f"A portfolio can hold at most {MAX_HOLDINGS} holdings.")
            for change in proposal.changes:
                if change.after is None:
                    conn.execute(
                        "DELETE FROM holdings WHERE profile_id = ? AND symbol = ?",
                        (proposal.profile_id, change.symbol),
                    )
                else:
                    h = change.after
                    conn.execute(
                        "INSERT OR REPLACE INTO holdings VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (proposal.profile_id, h.symbol, h.shares, h.avg_cost,
                         h.asset_class, h.name, now),
                    )
        log.info(
            "portfolio saved profile=%s changes=%d", proposal.profile_id, len(proposal.changes)
        )
        return len(proposal.changes)

