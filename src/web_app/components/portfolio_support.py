"""Pieces shared by the Assistant and Portfolio tabs: the one portfolio service and CSV cards.

Both tabs must use the same ``PortfolioService`` (and so the same pending proposals): a
proposal made in chat can only be approved by the service that created it.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.core.approval import ProposalView
from src.core.config import get_settings
from src.tools.approval_desk import ApprovalDesk
from src.tools.goal_service import GoalService
from src.tools.portfolio_service import PortfolioService, describe
from src.utils.logging import get_logger
from src.web_app.components.approval import proposal_to_dict
from src.workflow.orchestrator import build_goal_service, build_portfolio_service

log = get_logger(__name__)

MAX_UPLOAD_BYTES = 100_000


@st.cache_resource
def get_portfolio_service() -> PortfolioService:
    """One portfolio service: the Portfolio specialist, the tab and Approve share it."""
    return build_portfolio_service(get_settings())


@st.cache_resource
def get_goal_service() -> GoalService:
    """One goal service, sharing the portfolio service's pending proposals."""
    return build_goal_service(get_settings(), get_portfolio_service().registry)


def get_approval_desk() -> ApprovalDesk:
    """What the Approve and Reject buttons call, for a portfolio or a goal card."""
    portfolio = get_portfolio_service()
    return ApprovalDesk(portfolio.registry, {"portfolio": portfolio, "goals": get_goal_service})


def card_for(service, proposal) -> dict[str, Any]:
    """The stored form of a proposal's approval card (pending)."""
    return proposal_to_dict(ProposalView(proposal.id, proposal.title, tuple(describe(proposal))))


def csv_card(service: PortfolioService, profile_id: str, data: bytes) -> dict[str, Any]:
    """Check an uploaded CSV and return its approval card. Raises ``PortfolioError``."""
    proposal = service.propose_csv(profile_id, data.decode("utf-8", errors="replace"))
    log.info("csv import prepared changes=%d", len(proposal.changes))
    return card_for(service, proposal)
