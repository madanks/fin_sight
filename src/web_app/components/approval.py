"""The approval card: what a proposed change does, with Approve and Reject buttons.

A proposal in the chat is stored as a small dict (id, title, lines, status). The browser never
sends the change back: the buttons only carry the proposal's id, and the server saves exactly
what it holds for that id (see ``src/core/approval.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from src.core.approval import ApprovalError
from src.utils.logging import get_logger

log = get_logger(__name__)

PENDING, APPROVED, REJECTED, FAILED = "pending", "approved", "rejected", "failed"


def proposal_to_dict(view: Any) -> dict[str, Any]:
    return {"id": view.id, "title": view.title, "lines": list(view.lines),
            "status": PENDING, "note": ""}


def decide(proposals: list[dict[str, Any]], proposal_id: str, decision: str, service,
           profile_id: str | None) -> None:
    """Apply the user's choice to one stored proposal and record the outcome on it."""
    item = next((p for p in proposals if p["id"] == proposal_id), None)
    if item is None or item["status"] != PENDING:
        return  # already decided (e.g. a double click): do nothing
    if not profile_id:
        item.update(status=FAILED, note="Choose your profile to approve changes.")
        return
    try:
        if decision == "approve":
            item.update(status=APPROVED, note=service.approve(proposal_id, profile_id).message)
        else:
            service.reject(proposal_id, profile_id)
            item.update(status=REJECTED, note="Rejected. Nothing was changed.")
    except ApprovalError as exc:
        item.update(status=FAILED, note=str(exc))
    except Exception:
        log.exception("deciding a proposal failed")
        item.update(status=FAILED, note="Something went wrong. Nothing was changed.")
    log.info("proposal decision=%s outcome=%s", decision, item["status"])


def render_proposals(
    proposals: list[dict[str, Any]],
    on_decide: Callable[[str, str], None] | None,
    compact_settled: bool = False,
) -> None:
    """Draw the cards. ``compact_settled`` shrinks a decided card to its outcome line."""
    for item in proposals:
        if compact_settled and item["status"] != PENDING:
            _outcome(item)
            continue
        with st.container(border=True):
            st.markdown(f"**{item['title']}**")
            for line in item["lines"]:
                st.markdown(f"- {line}")
            status = item["status"]
            if status == PENDING:
                cols = st.columns(2)
                cols[0].button(
                    "Approve", key=f"approve_{item['id']}", type="primary", width="stretch",
                    icon=":material/check:", on_click=on_decide, args=(item["id"], "approve"),
                    disabled=on_decide is None,
                )
                cols[1].button(
                    "Reject", key=f"reject_{item['id']}", width="stretch",
                    icon=":material/close:", on_click=on_decide, args=(item["id"], "reject"),
                    disabled=on_decide is None,
                )
            else:
                _outcome(item)


def _outcome(item: dict[str, Any]) -> None:
    status = item["status"]
    if status == APPROVED:
        st.success(item["note"], icon=":material/check_circle:")
    elif status == REJECTED:
        st.caption(item["note"])
    else:
        st.warning(item["note"], icon=":material/info:")
