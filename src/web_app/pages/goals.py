"""Financial Goals page."""

import streamlit as st

from src.web_app.components.layout import render_page_heading

TITLE = "Financial Goals"
ICON = ":material/track_changes:"
EYEBROW = "GOAL PLANNING"
DESCRIPTION = "Plan toward a target using your time horizon and risk appetite."


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    st.caption("This workspace will be built in a later step.")
