"""Portfolio page."""

import streamlit as st

from src.web_app.components.layout import render_page_heading

TITLE = "Portfolio"
ICON = ":material/pie_chart:"
EYEBROW = "PORTFOLIO ANALYSIS"
DESCRIPTION = "Review holdings, allocation, diversification, and risk."


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    st.caption("This workspace will be built in a later step.")
