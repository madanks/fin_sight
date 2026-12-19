"""Sidebar: branding, profile picker, navigation buttons and the educational disclaimer."""

from collections.abc import Sequence
from types import ModuleType

import streamlit as st

from src.utils.logging import current_session_id
from src.web_app.components.layout import html, logo_html
from src.web_app.components.profile_picker import get_profile_store, render_profile_picker
from src.web_app.components.support import APP_VERSION, render_debug_expander

SESSION_KEY = "selected_page"


def _go_to(title: str) -> None:
    # Runs before the script reruns, so the next pass already sees the change.
    st.session_state[SESSION_KEY] = title


def render_sidebar(pages: Sequence[ModuleType]) -> str:
    """Draw the sidebar and return the title of the page to show."""
    titles = [page.TITLE for page in pages]

    current = st.session_state.get(SESSION_KEY, titles[0])
    if current not in titles:  # e.g. a stale value from an older version
        current = titles[0]

    with st.sidebar:
        # 1. Branding
        logo = logo_html()
        if logo:
            html(logo)
        else:
            html(
                """
                <div class="fs-brand">
                    <div class="fs-brand-mark">F</div>
                    <div>
                        <div class="fs-brand-name">FinSight</div>
                        <div class="fs-brand-tagline">See Finance Clearly.</div>
                    </div>
                </div>
                """
            )

        # 2. Who is using the app (no login: pick a profile or start as a new user)
        render_profile_picker(get_profile_store())

        # 3. Navigation: one button per page, the active one is "primary"
        html('<div class="fs-side-label">WORKSPACE</div>')
        for page in pages:
            st.button(
                page.TITLE,
                key=f"nav_{page.TITLE}",
                icon=page.ICON,
                type="primary" if page.TITLE == current else "secondary",
                width="stretch",
                on_click=_go_to,
                args=(page.TITLE,),
            )

        # 4. Footer with the required educational disclaimer
        html(
            f"""
            <div class="fs-side-footer">
                <strong>FinSight v{APP_VERSION}</strong><br>
                For educational purposes only. Not financial advice.<br>
                Session {current_session_id()}
            </div>
            """
        )
        render_debug_expander()

    return current
