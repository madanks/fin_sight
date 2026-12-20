"""AI Assistant page: one chat that routes each question to the right specialist."""

import streamlit as st

from src.core.config import get_settings
from src.utils.logging import get_logger
from src.core.portfolio import PortfolioError
from src.agents.portfolio_agent import WAITING_NOTE
from src.core.approval import ProposalView
from src.tools.portfolio_service import describe
from src.web_app.components.approval import decide, proposal_to_dict
from src.web_app.components.chat import (
    CHAT_KEY,
    EXAMPLES,
    PENDING_KEY,
    history_for_model,
    message_from_response,
    render_message,
)
from src.web_app.components.layout import render_page_heading
from src.web_app.components.profile_picker import current_profile, get_profile_store
from src.web_app.components.support import remember_answer_call, render_error
from src.tools.portfolio_service import PortfolioService
from src.workflow.orchestrator import Orchestrator, build_orchestrator, build_portfolio_service

log = get_logger(__name__)

TITLE = "AI Assistant"
ICON = ":material/chat:"
EYEBROW = "FINANCE Q&A"
DESCRIPTION = (
    "Ask about investing concepts, how taxes work, or a stock or ETF price. "
    "FinSight sends each question to the right specialist."
)
INPUT_HINT = "Ask about investing, taxes, or a stock or ETF price"
UNAVAILABLE = (
    "The assistant isn't available right now. Please try again in a moment."
)


@st.cache_resource
def get_portfolio_service() -> PortfolioService:
    """One portfolio service: the Portfolio specialist and the Approve button share it."""
    return build_portfolio_service(get_settings())


@st.cache_resource
def get_orchestrator() -> Orchestrator:
    """One orchestrator (and one set of connections) for the whole app."""
    return build_orchestrator(get_settings(), portfolio=get_portfolio_service())


def _on_decide(proposal_id: str, decision: str) -> None:
    """Approve or Reject button: runs before the page redraws, then records the outcome."""
    profile = current_profile(get_profile_store())
    proposals = [
        p for m in st.session_state.get(CHAT_KEY, []) for p in m.get("proposals", [])
    ]
    decide(proposals, proposal_id, decision, get_portfolio_service(),
           profile.id if profile else None)


def _use_example(question: str) -> None:
    st.session_state[PENDING_KEY] = question


def _clear_chat() -> None:
    log.info("chat cleared messages=%d", len(st.session_state.get(CHAT_KEY, [])))
    st.session_state[CHAT_KEY] = []


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    profile = current_profile(get_profile_store())
    messages: list = st.session_state.setdefault(CHAT_KEY, [])

    # Read the new question first, so the examples and the old messages are drawn correctly
    # for this run (the input itself is pinned to the bottom of the page by Streamlit).
    max_chars = get_settings().validation.max_query_chars
    typed = st.chat_input(INPUT_HINT, max_chars=max_chars)
    question = st.session_state.pop(PENDING_KEY, None) or typed

    _render_import(profile, messages)
    if profile:
        st.caption(f"Answers are matched to your {profile.level} level.")
    if messages or question:
        st.button("Clear conversation", icon=":material/delete:", on_click=_clear_chat)
    else:
        st.markdown("**Try one of these**")
        for example in EXAMPLES:
            st.button(example, key=f"example_{example}", on_click=_use_example,
                      args=(example,), width="stretch")

    for message in messages:
        render_message(message, _on_decide)
    if question:
        _ask(question, messages, profile)


MAX_UPLOAD_BYTES = 100_000


def _render_import(profile, messages: list) -> None:
    """Import holdings from a CSV file. It only makes a proposal; the user still approves."""
    with st.expander("Import holdings from a CSV file", icon=":material/upload_file:"):
        if profile is None:
            st.info("Choose or create a profile in the sidebar first: holdings are saved under it.")
            return
        st.caption(
            "Columns: symbol, shares, avg_cost (optional: name, asset_class). "
            "Nothing is saved until you approve it."
        )
        with st.form("portfolio_import", clear_on_submit=True, border=False):
            upload = st.file_uploader("CSV file", type=["csv"])
            submitted = st.form_submit_button("Prepare import")
        if not submitted:
            return
        if upload is None:
            st.warning("Choose a CSV file first.")
            return
        if upload.size > MAX_UPLOAD_BYTES:
            st.error("That file is too large to import.")
            return
        try:
            messages.append(import_message(get_portfolio_service(), profile.id, upload.getvalue()))
        except PortfolioError as exc:
            log.info("csv import refused")
            st.error(str(exc))


def import_message(service: PortfolioService, profile_id: str, data: bytes) -> dict:
    """A chat message holding the approval card for an uploaded CSV (nothing is saved)."""
    proposal = service.propose_csv(profile_id, data.decode("utf-8", errors="replace"))
    log.info("csv import prepared changes=%d", len(proposal.changes))
    view = ProposalView(proposal.id, proposal.title, tuple(describe(proposal)))
    return {
        "role": "assistant", "kind": "answer", "agents": ["portfolio"],
        "labels": ["Portfolio"], "sources": [], "data_notes": [], "warnings": [],
        "content": f"I've prepared the import from your file.\n\n{WAITING_NOTE}",
        "proposals": [proposal_to_dict(view)], "call_id": "",
    }


def _ask(question: str, messages: list, profile) -> None:
    log.info("question submitted chars=%d turns=%d", len(question), len(messages))
    history = history_for_model(messages)
    user_message = {"role": "user", "content": question}
    messages.append(user_message)
    render_message(user_message, _on_decide)

    try:
        orchestrator = get_orchestrator()
    except Exception:
        log.exception("assistant could not start")
        messages.append({"role": "assistant", "content": UNAVAILABLE, "kind": "error"})
        render_error(UNAVAILABLE)
        return

    with st.spinner("Thinking..."):
        response = orchestrator.answer(question, history, profile)
    message = message_from_response(response)
    messages.append(message)
    remember_answer_call(response.call_id)
    log.info("answer shown kind=%s agents=%s answer_call=%s",
             response.kind, ",".join(response.agents) or "-", response.call_id)
    render_message(message, _on_decide)
