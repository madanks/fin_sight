"""FinSight web app entry point.

Run from the project root with:
    streamlit run src/web_app/app.py
"""

import sys
from pathlib import Path

# Streamlit only puts this file's folder on sys.path. Add the project root so
# `from src.… import …` works here and, later, for the agents and RAG code.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from src.core.config import get_settings  # noqa: E402
from src.core.preflight import log_checks, run_checks, summary, visible_problems  # noqa: E402
from src.utils.logging import (  # noqa: E402
    call_context,
    get_logger,
    new_id,
    session_context,
    setup_logging,
)
from src.web_app.components.layout import FAV_PATH, load_styles  # noqa: E402
from src.web_app.components.onboarding import render_onboarding  # noqa: E402
from src.web_app.components.profile_picker import (  # noqa: E402
    current_profile,
    get_profile_store,
    onboarding_skipped,
)
from src.web_app.components.sidebar import render_sidebar  # noqa: E402
from src.web_app.components.support import STARTUP_KEY, guarded  # noqa: E402
from src.web_app.pages import PAGES  # noqa: E402

_settings = get_settings()
setup_logging(_settings.log_level, _settings.storage.data_dir / "logs" / "finsight.log")
log = get_logger("finsight.app")

# Must be the first Streamlit call in the script.
st.set_page_config(
    page_title="FinSight | See Finance Clearly",
    page_icon=str(FAV_PATH) if FAV_PATH.exists() else "📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    # One session id per browser session; every page run (a click, a message) is a call
    # with its own call id. Questions asked inside a run get their own call ids as well.
    new_session = "session_id" not in st.session_state
    if new_session:
        st.session_state["session_id"] = new_id()
    with session_context(st.session_state["session_id"]), call_context():
        if new_session:
            log.info("session started")
            _run_startup_checks()
        _render()


def _run_startup_checks() -> None:
    """Once per browser session: check the setup, log it under the session id, remember it."""
    try:
        checks = run_checks(_settings)
        log_checks(checks)
        st.session_state[STARTUP_KEY] = summary(checks)
        shown = visible_problems(checks)
        st.session_state["startup_problems"] = [(c.name, c.detail) for c in shown]
    except Exception:
        log.exception("start-up checks could not run")
        st.session_state[STARTUP_KEY] = "could not run"


def _render() -> None:
    load_styles()
    selected_title = render_sidebar(PAGES)
    for name, detail in st.session_state.get("startup_problems", []):
        st.warning(f"Setup problem ({name}): {detail}", icon=":material/warning:")
    page = next(p for p in PAGES if p.TITLE == selected_title)

    # A new user (no profile chosen) answers the onboarding questions first.
    store = get_profile_store()
    profile = current_profile(store)
    if profile is None and not onboarding_skipped():
        log.info("page run page=onboarding")
        guarded(lambda: render_onboarding(store), "onboarding")
        return
    log.info("page run page=%r profile=%s", selected_title, profile.id if profile else "none")
    guarded(page.render, f"page {selected_title!r}")


main()
