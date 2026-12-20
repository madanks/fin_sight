"""Portfolio page: the profile's holdings, their value, allocation and a few plain observations.

All figures come from ``PortfolioService.value`` (Python arithmetic, cached or free prices; the
budgeted backup is never called). Changes are never saved from this page directly: every form
makes a *proposal*, and the Approve button on its card is the only thing that saves.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.core.disclaimer import PORTFOLIO_DISCLAIMER
from src.core.portfolio import ASSET_CLASSES, MAX_COST, MAX_SHARES, PortfolioError
from src.tools.portfolio_analysis import Analysis
from src.utils.logging import get_logger
from src.web_app.components.approval import PENDING, decide, render_proposals
from src.web_app.components.layout import render_page_heading
from src.web_app.components.portfolio_support import (
    MAX_UPLOAD_BYTES,
    card_for,
    get_approval_desk,
    get_portfolio_service,
)
from src.web_app.components.profile_picker import current_profile, get_profile_store
from src.web_app.components.support import render_error

log = get_logger(__name__)

TITLE = "Portfolio"
ICON = ":material/pie_chart:"
EYEBROW = "PORTFOLIO ANALYSIS"
DESCRIPTION = "Review holdings, allocation, diversification, and risk."

CARDS_KEY = "portfolio_cards"  # approval cards waiting for (or showing) a decision
ACTIONS = ("Add shares", "Change a holding", "Remove a holding")
UNAVAILABLE = "Your portfolio isn't available right now. Please try again in a moment."
CLASS_LABELS = {"stock": "Stocks", "bond": "Bonds", "cash": "Cash", "other": "Other"}


def _on_decide(proposal_id: str, decision: str) -> None:
    profile = current_profile(get_profile_store())
    decide(st.session_state.get(CARDS_KEY, []), proposal_id, decision, get_approval_desk(),
           profile.id if profile else None)


def _add_card(card: dict) -> None:
    """Show a new card first; cards that were already decided are dropped."""
    cards = [c for c in st.session_state.get(CARDS_KEY, []) if c["status"] == PENDING]
    st.session_state[CARDS_KEY] = [card, *cards]


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    profile = current_profile(get_profile_store())
    if profile is None:
        st.info(
            "Your portfolio is saved under your profile. Choose or create a profile in the "
            "sidebar to see it."
        )
        st.caption(PORTFOLIO_DISCLAIMER)
        return
    try:
        service = get_portfolio_service()
    except Exception:
        log.exception("portfolio service could not start")
        render_error(UNAVAILABLE)
        st.caption(PORTFOLIO_DISCLAIMER)
        return

    render_proposals(st.session_state.get(CARDS_KEY, []), _on_decide, compact_settled=True)
    try:
        valuation = service.value(profile.id)
    except Exception:
        log.exception("portfolio valuation failed")
        render_error(UNAVAILABLE)
        st.caption(PORTFOLIO_DISCLAIMER)
        return

    analysis = valuation.analysis
    log.info(
        "portfolio shown holdings=%d unpriced=%d", len(analysis.positions), len(analysis.unpriced)
    )
    if not analysis.positions:
        _render_empty(service, profile.id)
    _render_actions(service, profile.id)
    if analysis.positions:
        _render_dashboard(analysis, valuation.data_notes)
    st.caption(PORTFOLIO_DISCLAIMER)


# ---------- the dashboard ----------


def _render_dashboard(analysis: Analysis, data_notes: list[str]) -> None:
    if analysis.unpriced:
        st.warning(
            f"No price was available for {', '.join(analysis.unpriced)}. They are left out of "
            "the totals below."
        )
    # Two by two: four across is too narrow beside the sidebar and cuts the numbers off.
    top_row, bottom_row = st.columns(2), st.columns(2)
    cols = [*top_row, *bottom_row]
    cols[0].metric("Total value", f"${analysis.total_value:,.2f}", border=True)
    delta = None if analysis.gain_percent is None else f"{analysis.gain_percent:+.2f}%"
    cols[1].metric("Total gain", _signed_money(analysis.gain), delta=delta, border=True,
                   help="Compared with what you paid.")
    cols[2].metric("Holdings", len(analysis.positions), border=True)
    top = max((p for p in analysis.positions if p.weight), key=lambda p: p.weight, default=None)
    cols[3].metric("Largest holding", "n/a" if top is None else top.holding.symbol,
                   delta=None if top is None else f"{top.weight * 100:.0f}% of value",
                   delta_color="off", border=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Allocation by type**")
        _allocation_chart(analysis)
    with right:
        st.markdown("**Share of value by holding**")
        _weights_chart(analysis)

    if analysis.observations:
        st.markdown("**Worth noticing**")
        for note in analysis.observations:
            st.markdown(f"- {note}")
        st.caption("These are facts about the numbers above, not recommendations.")

    st.markdown("**Holdings**")
    st.dataframe(_table(analysis), hide_index=True, width="stretch",
                 column_config={
                     "Shares": st.column_config.NumberColumn(format="%.4g"),
                     "Avg cost": st.column_config.NumberColumn(format="dollar"),
                     "Price": st.column_config.NumberColumn(format="dollar"),
                     "Value": st.column_config.NumberColumn(format="dollar"),
                     "Gain": st.column_config.NumberColumn(format="dollar"),
                     "Gain %": st.column_config.NumberColumn(format="%.1f%%"),
                     "Weight %": st.column_config.NumberColumn(format="%.1f%%"),
                 })
    for line in _price_sources(data_notes):
        st.caption(line)


def _price_sources(data_notes: list[str]) -> list[str]:
    """One line per distinct source and age, listing the symbols it covers.

    Notes look like ``"VTI · Yahoo Finance · as of 02:07 UTC · cached"``.
    """
    groups: dict[str, list[str]] = {}
    for note in data_notes:
        symbol, _, rest = note.partition(" · ")
        groups.setdefault(rest, []).append(symbol)
    return [f"Prices: {rest} ({', '.join(symbols)})" for rest, symbols in groups.items()]


def _signed_money(value: float) -> str:
    return f"{'-' if value < 0 else '+'}${abs(value):,.2f}"


def _table(analysis: Analysis) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Symbol": p.holding.symbol,
            "Type": CLASS_LABELS.get(p.holding.asset_class, p.holding.asset_class),
            "Shares": p.holding.shares,
            "Avg cost": p.holding.avg_cost,
            "Price": p.price,
            "Value": p.value,
            "Gain": p.gain,
            "Gain %": p.gain_percent,
            "Weight %": None if p.weight is None else p.weight * 100,
        }
        for p in analysis.positions
    )


def _allocation_chart(analysis: Analysis) -> None:
    if not analysis.allocation:
        st.caption("No priced holdings to chart.")
        return
    frame = pd.DataFrame(
        {"Type": CLASS_LABELS.get(k, k), "Share": v * 100} for k, v in analysis.allocation.items()
    )
    chart = (
        alt.Chart(frame)
        .mark_arc(innerRadius=60)
        .encode(
            theta=alt.Theta("Share:Q"),
            color=alt.Color("Type:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Type:N", alt.Tooltip("Share:Q", format=".1f", title="Share %")],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, width="stretch")


def _weights_chart(analysis: Analysis) -> None:
    rows = [(p.holding.symbol, p.weight * 100) for p in analysis.positions if p.weight]
    if not rows:
        st.caption("No priced holdings to chart.")
        return
    frame = pd.DataFrame(rows, columns=["Symbol", "Share"])
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            y=alt.Y("Symbol:N", sort="-x", title=None),
            x=alt.X("Share:Q", title="% of value"),
            tooltip=["Symbol:N", alt.Tooltip("Share:Q", format=".1f", title="Share %")],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, width="stretch")


# ---------- changing the portfolio (proposals only) ----------


def _render_empty(service, profile_id: str) -> None:
    st.info("Your portfolio is empty. Add a holding, import a CSV file, or start with a sample.")
    if st.button("Load the sample portfolio", icon=":material/dataset:"):
        _propose(lambda: service.propose_sample(profile_id), service)
        st.rerun()


def _propose(make, service) -> None:
    """Run a ``propose_*`` call; show its card, or say why it can't be done."""
    try:
        proposal = make()
    except PortfolioError as exc:
        st.session_state["portfolio_error"] = str(exc)
        return
    st.session_state.pop("portfolio_error", None)
    _add_card(card_for(service, proposal))


def _render_actions(service, profile_id: str) -> None:
    with st.expander("Add, change or remove holdings", icon=":material/edit:"):
        with st.form("portfolio_edit", border=False):
            action = st.radio("What do you want to do?", ACTIONS, horizontal=True)
            cols = st.columns(2)
            symbol = cols[0].text_input("Ticker symbol", max_chars=10,
                                        placeholder="for example VTI")
            kind = cols[1].selectbox(
                "Type", ASSET_CLASSES, format_func=lambda k: CLASS_LABELS[k],
                help="Only used when adding a new holding.",
            )
            cols = st.columns(2)
            shares = cols[0].number_input(
                "Shares", min_value=0.0, max_value=float(MAX_SHARES), value=0.0, step=1.0,
                help="Add: shares to add. Change: the new total. Remove: not used.",
            )
            cost = cols[1].number_input(
                "Average cost per share ($)", min_value=0.0, max_value=float(MAX_COST),
                value=0.0, step=1.0, format="%.2f",
                help="Add: price paid. Change: leave at 0 to keep the saved cost.",
            )
            submitted = st.form_submit_button("Prepare change", type="primary")
        st.caption("Nothing is saved until you approve the change shown above.")
        if submitted:
            make = {
                ACTIONS[0]: lambda: service.propose_add(profile_id, symbol, shares, cost, kind),
                ACTIONS[1]: lambda: service.propose_set(profile_id, symbol, shares, cost or None),
                ACTIONS[2]: lambda: service.propose_remove(profile_id, symbol),
            }[action]
            log.info("portfolio change requested action=%d", ACTIONS.index(action))
            _propose(make, service)
            st.rerun()

        with st.form("portfolio_import", clear_on_submit=True, border=False):
            upload = st.file_uploader(
                "Or import a CSV file (columns: symbol, shares, avg_cost)", type=["csv"]
            )
            imported = st.form_submit_button("Prepare import")
        if imported:
            if upload is None:
                st.warning("Choose a CSV file first.")
            elif upload.size > MAX_UPLOAD_BYTES:
                st.error("That file is too large to import.")
            else:
                _propose(lambda: _csv_proposal(service, profile_id, upload.getvalue()), service)
                st.rerun()
    error = st.session_state.pop("portfolio_error", None)
    if error:
        st.error(error)


def _csv_proposal(service, profile_id: str, data: bytes):
    """The proposal for an uploaded file (its card is built from it by ``_propose``)."""
    return service.propose_csv(profile_id, data.decode("utf-8", errors="replace"))
