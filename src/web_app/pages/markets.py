"""Markets page."""

import streamlit as st

from src.web_app.components.layout import render_page_heading

TITLE = "Markets"
ICON = ":material/trending_up:"
EYEBROW = "MARKET ANALYSIS"
DESCRIPTION = "Explore quotes, price history, and market trends."


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    st.caption("This workspace will be built in a later step.")
