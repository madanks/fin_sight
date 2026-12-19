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

from src.web_app.components.layout import FAV_PATH, load_styles  # noqa: E402
from src.web_app.components.onboarding import render_onboarding  # noqa: E402
from src.web_app.components.profile_picker import (  # noqa: E402
    current_profile,
    get_profile_store,
    onboarding_skipped,
)
from src.web_app.components.sidebar import render_sidebar  # noqa: E402
from src.web_app.pages import PAGES  # noqa: E402

# Must be the first Streamlit call in the script.
st.set_page_config(
    page_title="FinSight | See Finance Clearly",
    page_icon=str(FAV_PATH) if FAV_PATH.exists() else "📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    load_styles()
    selected_title = render_sidebar(PAGES)
    page = next(p for p in PAGES if p.TITLE == selected_title)

    # A new user (no profile chosen) answers the onboarding questions first.
    store = get_profile_store()
    if current_profile(store) is None and not onboarding_skipped():
        render_onboarding(store)
        return
    page.render()


main()
