"""Onboarding: a short form that creates a profile for a new user.

Shown instead of the page while no profile is chosen (the sidebar picker's
"New user"). Three questions: experience level, goals and risk comfort.
"""

from __future__ import annotations

import streamlit as st

from src.core.disclaimer import FULL_DISCLAIMER
from src.core.profile import MAX_GOALS, MAX_NAME_CHARS, ProfileError, ProfileStore
from src.utils.logging import get_logger
from src.web_app.components.layout import html, render_page_heading
from src.web_app.components.profile_picker import select_profile, skip_onboarding

log = get_logger(__name__)

LEVEL_TEXT = {
    "beginner": "Beginner: I'm new to investing",
    "intermediate": "Intermediate: I know the basics",
}
RISK_TEXT = {
    "conservative": "Conservative: protect what I have, even if it grows slowly",
    "moderate": "Moderate: a balance of growth and stability",
    "growth": "Growth: accept bigger ups and downs for more long-term growth",
}
COMMON_GOALS = [
    "Build an emergency fund",
    "Pay off debt",
    "Buy a home",
    "Save for retirement",
    "Save for education",
    "Learn how to invest",
    "Grow long-term wealth",
]


def render_onboarding(store: ProfileStore) -> None:
    """Draw the questions; on a valid submit, save the profile and make it active."""
    render_page_heading(
        "WELCOME",
        "Tell us a little about you",
        "Three quick questions so FinSight can explain things at the right level.",
    )
    st.caption(FULL_DISCLAIMER)

    with st.form("onboarding"):
        name = st.text_input(
            "What should we call you?",
            max_chars=MAX_NAME_CHARS,
            placeholder="A first name or nickname",
        )
        level = st.radio(
            "How familiar are you with investing?",
            options=list(LEVEL_TEXT),
            format_func=LEVEL_TEXT.get,
        )
        goals = st.multiselect(
            "What are you working toward? (optional)",
            options=COMMON_GOALS,
            accept_new_options=True,
            max_selections=MAX_GOALS,
            help=f"Pick up to {MAX_GOALS}, or type your own and press Enter.",
        )
        risk = st.radio(
            "How do you feel about your investments going up and down?",
            options=list(RISK_TEXT),
            format_func=RISK_TEXT.get,
            index=1,
        )
        submitted = st.form_submit_button("Save my profile", type="primary")

    html(
        '<div class="fs-page-subtitle">Saved on this computer only. No account needed, '
        "and please don't enter anything private like account numbers.</div>"
    )

    if submitted:
        try:
            profile = store.create(name, level, goals, risk)
        except ProfileError as exc:
            log.info("onboarding rejected reason=%r", str(exc))  # messages hold no user input
            st.error(str(exc))
        else:
            log.info("onboarding completed profile=%s", profile.id)
            select_profile(profile.id)
            st.rerun()

    st.button("Skip for now", on_click=skip_onboarding, key="skip_onboarding")
