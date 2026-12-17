"""AI Assistant page."""

import streamlit as st

from src.web_app.components.layout import render_page_heading

TITLE = "AI Assistant"
ICON = ":material/chat:"
EYEBROW = "FINANCE Q&A"
DESCRIPTION = (
    "Ask investing, tax, and news questions in plain language. "
    "The router sends each one to the right agent."
)


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    st.caption("This workspace will be built in a later step.")
