"""Markets page: look up a stock or ETF, see its price, change and price history.

No model is involved: the page calls ``MarketData`` directly (cache first, Yahoo Finance, then
Alpha Vantage within its daily budget), so it shows the same numbers, with the same data
labels and warnings, that the assistant would quote.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.core.config import get_settings
from src.core.disclaimer import MARKET_DISCLAIMER
from src.tools.market_data import MarketData, build_market_data
from src.tools.market_tools import history_result
from src.tools.market_types import PERIODS, History, MarketDataError, Quote, source_name
from src.utils.logging import get_logger
from src.utils.validation import ValidationError, clean_ticker
from src.web_app.components.layout import render_page_heading
from src.web_app.components.support import render_error

log = get_logger(__name__)

TITLE = "Markets"
ICON = ":material/trending_up:"
EYEBROW = "MARKET ANALYSIS"
DESCRIPTION = "Look up a stock or ETF: latest price, how it moved, and where the data is from."

QUICK_PICKS = ("VTI", "VOO", "AAPL", "MSFT", "NVDA")
DEFAULT_PERIOD = "1Y"
UNAVAILABLE = "Market data isn't available right now. Please try again in a moment."

LAST_KEY = "markets_last"  # (symbol, period) of the lookup being shown
PERIOD_KEY = "markets_period"  # the period switch (a fixed key, so no click is ever lost)
REQUEST_KEY = "markets_request"  # a quick pick waiting to be looked up


@st.cache_resource
def get_market_data() -> MarketData:
    """One market data layer (cache, providers, daily budget) for the whole app."""
    return build_market_data(get_settings())


def _quick_pick(symbol: str) -> None:
    st.session_state[REQUEST_KEY] = symbol


def _keep_a_period() -> None:
    """Clicking the selected period again would clear it; put the last period back."""
    if st.session_state.get(PERIOD_KEY) is None:
        st.session_state[PERIOD_KEY] = st.session_state.get(LAST_KEY, ("", DEFAULT_PERIOD))[1]


def _money(value: float, currency: str | None) -> str:
    return f"{value:,.2f} {currency}".strip() if currency else f"{value:,.2f}"


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    last_symbol, last_period = st.session_state.get(LAST_KEY, ("", DEFAULT_PERIOD))

    with st.form("market_lookup", border=False):
        cols = st.columns([4, 1], vertical_alignment="bottom")
        typed = cols[0].text_input(
            "Ticker symbol", value=last_symbol, max_chars=10, placeholder="for example VTI or AAPL"
        )
        submitted = cols[1].form_submit_button("Look up", type="primary", width="stretch")
    # Outside the form, so changing the period reloads the chart straight away. It has a fixed
    # key: a changing default would make Streamlit treat it as a new widget and drop a click.
    # Streamlit forgets a widget's state while the page is not drawn, so restore it first.
    if PERIOD_KEY not in st.session_state:
        st.session_state[PERIOD_KEY] = last_period
    period = st.segmented_control(
        "Period", PERIODS, key=PERIOD_KEY, selection_mode="single", on_change=_keep_a_period
    ) or last_period

    st.caption("Quick picks")
    pick_cols = st.columns(len(QUICK_PICKS))
    for col, symbol in zip(pick_cols, QUICK_PICKS, strict=True):
        col.button(symbol, key=f"pick_{symbol}", on_click=_quick_pick, args=(symbol,),
                   width="stretch")

    request = st.session_state.pop(REQUEST_KEY, None)
    if request:
        st.session_state[LAST_KEY] = (request, period)
    elif submitted:
        st.session_state[LAST_KEY] = (typed, period)
    elif LAST_KEY in st.session_state and period != last_period:
        st.session_state[LAST_KEY] = (last_symbol, period)  # only the period changed

    if LAST_KEY not in st.session_state:
        st.info("Enter a ticker symbol, or pick one above, to see its price and history.")
        _footer(None)
        return

    symbol, period = st.session_state[LAST_KEY]
    _show(symbol, period)


def _show(raw_symbol: str, period: str) -> None:
    try:
        market = get_market_data()
    except Exception:
        log.exception("market data could not start")
        render_error(UNAVAILABLE)
        st.caption(MARKET_DISCLAIMER)
        return
    try:
        symbol = clean_ticker(raw_symbol)
    except ValidationError as exc:
        st.error(str(exc))
        _footer(market)
        return

    log.info("markets lookup period=%s", period)
    quote, quote_error = _load(lambda: market.get_quote(symbol))
    history, history_error = _load(lambda: market.get_history(symbol, period))

    if quote is None and history is None:
        st.error(quote_error or history_error or UNAVAILABLE)
        _footer(market)
        return
    if quote is not None:
        _render_quote(quote)
    elif quote_error:
        st.warning(f"No latest price: {quote_error}")
    if history is not None:
        _render_history(history)
    elif history_error:
        st.warning(f"No price history: {history_error}")
    _footer(market)


def _load(fetch):
    """Run one lookup; return (result, None) or (None, a message that is safe to show)."""
    try:
        return fetch(), None
    except (ValidationError, MarketDataError) as exc:
        return None, str(exc)
    except Exception:
        log.exception("markets lookup failed")
        return None, UNAVAILABLE


def _render_quote(quote: Quote) -> None:
    st.subheader(quote.symbol)
    change, pct = quote.change, quote.change_percent
    delta = None if change is None or pct is None else f"{change:+,.2f} ({pct:+.2f}%)"
    st.metric("Latest price", _money(quote.price, quote.currency), delta=delta, border=True)
    _data_label("Quote", quote.source, quote.label, quote.notice)
    if quote.stale:
        st.warning("This price is out of date: the data sources could not be reached.")


def _render_history(history: History) -> None:
    summary = history_result(history) if history.bars else None
    if summary is None:
        st.warning("No price history was returned for that period.")
        return
    frame = pd.DataFrame(
        {"Date": pd.to_datetime([b.date for b in history.bars]),
         "Close": [b.close for b in history.bars]}
    )
    # The price axis fits the data (st.line_chart would start it at zero and flatten the line).
    chart = (
        alt.Chart(frame)
        .mark_line()
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Close:Q", scale=alt.Scale(zero=False), title="Close"),
            tooltip=[alt.Tooltip("Date:T"), alt.Tooltip("Close:Q", format=",.2f")],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")

    pct = summary["change_percent"]
    cols = st.columns(3)
    # A backup source may cover far less than the period asked for: say what the figure covers.
    covers = f"since {summary['first_date']}" if history.limited else f"over {history.period}"
    cols[0].metric(f"Change {covers}", "n/a" if pct is None else f"{pct:+.2f}%")
    cols[1].metric("High", f"{summary['high']['close']:,.2f}", help=summary["high"]["date"])
    cols[2].metric("Low", f"{summary['low']['close']:,.2f}", help=summary["low"]["date"])
    st.caption(
        f"{summary['data_points']} {summary['interval']} closing prices, "
        f"{summary['first_date']} to {summary['last_date']}."
    )
    if summary["warning"]:
        (st.warning if history.stale else st.info)(summary["warning"])
    _data_label("History", history.source, history.label, history.notice)


def _data_label(what: str, source: str, label: str, notice: str | None) -> None:
    st.caption(f"{what}: {source_name(source)} · {label}" + (f". {notice}" if notice else ""))


def _footer(market: MarketData | None) -> None:
    status = market.budget_status() if market is not None else None
    if status is not None:
        st.caption(
            f"Backup source ({source_name(status.provider)}): "
            f"{status.used} of {status.limit} free calls used today. Repeat lookups use the cache."
        )
    st.caption(MARKET_DISCLAIMER)
