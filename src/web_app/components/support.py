"""Support references: let a user capture the ids needed to trace a problem in the logs.

Every failure message and every answer carries "session <id> · call <id>". With those two
ids, `python scripts/trace_logs.py <id>` shows what happened. The ids are random and hold
no user data, so they are safe to show, copy and paste into a bug report.
"""

from collections.abc import Callable

import streamlit as st

from src.utils.logging import current_call_id, current_session_id, get_logger

log = get_logger("finsight.support")

APP_VERSION = "0.1.0"
LAST_CALL_KEY = "last_answer_call_id"
LAST_USAGE_KEY = "last_answer_usage"
STARTUP_KEY = "startup_checks"
NO_ANSWER_YET = "none yet (no question asked)"


def reference(call_id: str | None = None) -> str:
    """'session <id> · call <id>' for the active session and the given (or active) call."""
    return f"session {current_session_id()} · call {call_id or current_call_id()}"


def remember_answer_call(call_id: str) -> None:
    """Remember the call id of the latest answer so the sidebar can offer it."""
    if call_id:
        st.session_state[LAST_CALL_KEY] = call_id


def remember_answer_usage(response) -> None:
    """Remember what the latest answer used (tokens, estimated cost) for the sidebar."""
    if getattr(response, "cached", False):
        st.session_state[LAST_USAGE_KEY] = "saved answer, no model call, $0"
    elif getattr(response, "usage", None) is not None:
        st.session_state[LAST_USAGE_KEY] = response.usage.describe()


def render_error(message: str, call_id: str | None = None) -> None:
    """Show a friendly error plus a copyable reference line to quote when reporting it."""
    st.error(message)
    st.caption("Quote this reference when reporting the problem:")
    st.code(reference(call_id), language=None)


def render_answer_reference(call_id: str) -> None:
    """Small muted reference under an answer, so a wrong or odd answer can be reported."""
    if call_id:
        st.caption(f"Reference: {reference(call_id)}")


def debug_info(version: str = APP_VERSION) -> str:
    """Plain-text block with everything support needs, for 'Copy debug info'."""
    last = st.session_state.get(LAST_CALL_KEY) or NO_ANSWER_YET
    used = st.session_state.get(LAST_USAGE_KEY) or "none yet"
    startup = st.session_state.get(STARTUP_KEY) or "not run"
    return "\n".join(
        [
            f"FinSight v{version}",
            f"session: {current_session_id()}",
            f"page run call: {current_call_id()}",
            f"last answer call: {last}",
            f"last answer usage: {used}",
            f"start-up checks: {startup}",
        ]
    )


def render_debug_expander() -> None:
    """Sidebar expander with a copyable debug block."""
    with st.expander("Support info", icon=":material/support:"):
        st.caption("Copy this into a bug report.")
        st.code(debug_info(), language=None)


def guarded(render: Callable[[], None], what: str) -> None:
    """Run a page; on an unexpected error log it with the ids and show a friendly message.

    Streamlit's own stop/rerun signals are not `Exception`s, so they pass through untouched.
    """
    try:
        render()
    except Exception:
        log.exception("unhandled error in %s", what)
        render_error("Something went wrong on this page. Please try again.")
