"""Pieces shared by the Assistant and Portfolio tabs: the one portfolio service and CSV cards.

Both tabs must use the same ``PortfolioService`` (and so the same pending proposals): a
proposal made in chat can only be approved by the service that created it.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.core.approval import ProposalView
from src.core.config import get_settings
from src.tools.portfolio_service import PortfolioService, describe
from src.utils.logging import get_logger
from src.web_app.components.approval import proposal_to_dict
from src.workflow.orchestrator import build_portfolio_service

log = get_logger(__name__)

MAX_UPLOAD_BYTES = 100_000


@st.cache_resource
def get_portfolio_service() -> PortfolioService:
    """One portfolio service: the Portfolio specialist, the tab and Approve share it."""
    return build_portfolio_service(get_settings())


def card_for(service: PortfolioService, proposal) -> dict[str, Any]:
    """The stored form of a proposal's approval card (pending)."""
    return proposal_to_dict(ProposalView(proposal.id, proposal.title, tuple(describe(proposal))))


def csv_card(service: PortfolioService, profile_id: str, data: bytes) -> dict[str, Any]:
    """Check an uploaded CSV and return its approval card. Raises ``PortfolioError``."""
    proposal = service.propose_csv(profile_id, data.decode("utf-8", errors="replace"))
    log.info("csv import prepared changes=%d", len(proposal.changes))
    return card_for(service, proposal)
