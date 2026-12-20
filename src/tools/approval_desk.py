"""One place the Approve and Reject buttons call, whatever kind of change a card holds.

Portfolio and goal proposals share one registry. The desk looks at the pending proposal's
kind and hands the decision to the service that owns that kind. A kind with no service is
refused without touching the proposal.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.core.approval import ApprovalError, ProposalRegistry

NOT_AVAILABLE = (
    "That suggestion is no longer available (it may have expired or already been handled). "
    "Please ask again."
)


class ApprovalDesk:
    def __init__(
        self, registry: ProposalRegistry, services: dict[str, Callable[[], Any] | Any]
    ):
        self._registry = registry
        self._services = services

    def _service_for(self, proposal_id: str, profile_id: str):
        proposal = self._registry.pending(proposal_id, profile_id)
        service = self._services.get(proposal.kind) if proposal else None
        if service is None:
            raise ApprovalError(NOT_AVAILABLE)
        return service() if callable(service) and not hasattr(service, "approve") else service

    def approve(self, proposal_id: str, profile_id: str):
        return self._service_for(proposal_id, profile_id).approve(proposal_id, profile_id)

    def reject(self, proposal_id: str, profile_id: str) -> None:
        self._service_for(proposal_id, profile_id).reject(proposal_id, profile_id)
