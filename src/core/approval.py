"""The approval gate: a change to saved data is only ever a *proposal* until a person approves.

How it works
- A specialist can only *propose* (the proposal tools). It has no way to approve: there is no
  approval tool, and approval takes a proposal id that only the UI's Approve button supplies.
- A proposal lives in a registry in the server's memory. The user's browser only ever holds its
  id, so what gets saved is exactly what was proposed, not anything the browser sends back.
- ``approve`` removes the proposal first (so it can be approved once), checks that it belongs
  to the profile asking and has not expired, and hands back an ``ApprovedProposal``. The store
  accepts nothing else.

Privacy: logs hold ids and counts, never symbols, amounts or the proposal's text.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any

from src.utils.logging import get_logger

log = get_logger(__name__)

PROPOSAL_TTL_SECONDS = 30 * 60
MAX_PENDING_PER_PROFILE = 5


class ApprovalError(Exception):
    """Approving or rejecting failed. The message is safe to show the user."""


@dataclass(frozen=True)
class Change:
    """One holding going from ``before`` to ``after`` (None = it did not or will not exist)."""

    symbol: str  # the item's key: a ticker for holdings, the goal's name for goals
    before: Any  # Holding | Goal | None
    after: Any  # Holding | Goal | None

    @property
    def action(self) -> str:
        if self.before is None:
            return "add"
        return "remove" if self.after is None else "update"


@dataclass(frozen=True)
class Proposal:
    id: str
    profile_id: str
    title: str  # e.g. "Add 10 shares of VTI"
    changes: tuple[Change, ...]
    created_at: float
    expires_at: float
    kind: str = "portfolio"  # which store may apply it: "portfolio" or "goals"


_ISSUE_KEY = object()


class ApprovedProposal:
    """A proposal that went through ``ProposalRegistry.approve``. Cannot be built elsewhere."""

    __slots__ = ("proposal",)

    def __init__(self, proposal: Proposal, _key: object = None):
        if _key is not _ISSUE_KEY:
            raise TypeError("An ApprovedProposal can only come from ProposalRegistry.approve.")
        self.proposal = proposal


class ProposalRegistry:
    def __init__(self, clock=time.time, ttl_seconds: float = PROPOSAL_TTL_SECONDS):
        self._clock = clock
        self._ttl = ttl_seconds
        self._pending: dict[str, Proposal] = {}
        self._lock = threading.Lock()

    def create(
        self, profile_id: str, title: str, changes: list[Change], kind: str = "portfolio"
    ) -> Proposal:
        if not changes:
            raise ApprovalError("There is nothing to change.")
        now = self._clock()
        proposal = Proposal(
            secrets.token_hex(8), profile_id, title, tuple(changes), now, now + self._ttl, kind
        )
        with self._lock:
            self._drop_expired(now)
            mine = [p for p in self._pending.values() if p.profile_id == profile_id]
            for old in sorted(mine, key=lambda p: p.created_at)[
                : max(0, len(mine) - MAX_PENDING_PER_PROFILE + 1)
            ]:
                del self._pending[old.id]  # keep only the newest few
            self._pending[proposal.id] = proposal
        log.info("proposal created id=%s profile=%s changes=%d", proposal.id, profile_id,
                 len(changes))
        return proposal

    def pending(self, proposal_id: str, profile_id: str) -> Proposal | None:
        with self._lock:
            self._drop_expired(self._clock())
            found = self._pending.get(proposal_id)
        return found if found and found.profile_id == profile_id else None

    def approve(
        self, proposal_id: str, profile_id: str, kind: str | None = None
    ) -> ApprovedProposal:
        """Take the proposal out of the registry (so it works once) and mark it approved.

        ``kind`` is the store asking: a proposal of another kind is refused *without* being
        taken, so the right store can still apply it.
        """
        proposal = self._take(proposal_id, profile_id, "approve", kind)
        log.info("proposal approved id=%s profile=%s", proposal_id, profile_id)
        return ApprovedProposal(proposal, _ISSUE_KEY)

    def reject(self, proposal_id: str, profile_id: str) -> None:
        self._take(proposal_id, profile_id, "reject")
        log.info("proposal rejected id=%s profile=%s", proposal_id, profile_id)

    def _take(
        self, proposal_id: str, profile_id: str, what: str, kind: str | None = None
    ) -> Proposal:
        with self._lock:
            self._drop_expired(self._clock())
            proposal = self._pending.get(proposal_id) if isinstance(proposal_id, str) else None
            if (
                proposal is None
                or proposal.profile_id != profile_id
                or (kind is not None and proposal.kind != kind)
            ):
                log.warning("proposal not found for %s id=%s", what, proposal_id)
                raise ApprovalError(
                    "That suggestion is no longer available (it may have expired or already "
                    "been handled). Please ask again."
                )
            del self._pending[proposal_id]
        return proposal

    def _drop_expired(self, now: float) -> None:
        for pid in [p.id for p in self._pending.values() if p.expires_at <= now]:
            del self._pending[pid]
            log.info("proposal expired id=%s", pid)

    def __len__(self) -> int:
        with self._lock:
            return len(self._pending)


@dataclass(frozen=True)
class ProposalView:
    """What the UI needs to draw an approval card: an id and plain text, no holdings types."""

    id: str
    title: str
    lines: tuple[str, ...]
