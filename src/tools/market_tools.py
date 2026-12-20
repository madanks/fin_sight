"""Market data as tools the model can call.

These are thin wrappers around ``MarketData``: they translate the model's arguments into
calls, do all the arithmetic in Python (the model never computes a change or a high), and
turn failures into ``ToolError`` messages that are safe for the model to read.

Every result says where the data came from and how old it is (``data_as_of``), and carries
the cache/provider ``notice`` and a ``warning`` when the data is old or incomplete, so the
answer can say so instead of passing it off as live.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from src.core.tooling import Tool, ToolError
from src.tools.market_data import MarketData
from src.tools.market_types import History, MarketDataError, Quote, source_name
from src.utils.logging import get_logger
from src.utils.validation import ValidationError

log = get_logger(__name__)

_CAVEAT = (
    "Prices may be delayed or cached; mention data_as_of when you give a figure. "
    "Educational use only, not advice."
)


class QuoteArgs(BaseModel):
    symbol: str = Field(description="Stock or ETF ticker symbol, for example AAPL or VTI.")


class HistoryArgs(BaseModel):
    symbol: str = Field(description="Stock or ETF ticker symbol, for example AAPL or VTI.")
    period: Literal["1M", "6M", "1Y", "5Y"] = Field(
        default="1Y", description="How far back to look: 1 month, 6 months, 1 year or 5 years."
    )


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def _warning(item: Quote | History) -> str | None:
    if item.stale:
        return "These figures are out of date: the data sources could not be reached."
    return None


def quote_result(quote: Quote) -> dict:
    """The model-facing view of a quote: ready-made numbers, no arithmetic left to do."""
    return {
        "symbol": quote.symbol,
        "price": _round(quote.price, 4),
        "currency": quote.currency,
        "previous_close": _round(quote.previous_close, 4),
        "change": _round(quote.change, 4),
        "change_percent": _round(quote.change_percent),
        "source": source_name(quote.source),
        "data_as_of": quote.label,
        "notice": quote.notice,
        "warning": _warning(quote),
        "note": _CAVEAT,
    }


def _interval(bars) -> str:
    """'weekly' or 'daily', read from the bars themselves (a limited 5Y history is daily)."""
    days = sorted(date.fromisoformat(b.date) for b in bars)
    gaps = sorted((b - a).days for a, b in zip(days, days[1:], strict=False))
    return "weekly" if gaps and gaps[len(gaps) // 2] >= 5 else "daily"


def history_result(history: History) -> dict:
    """A summary of a price history (the full series would swamp the model)."""
    bars = history.bars
    high = max(bars, key=lambda b: b.close)
    low = min(bars, key=lambda b: b.close)
    warning = _warning(history)
    if history.limited:
        warning = " ".join(
            filter(None, [warning, f"This source only covers the period from {bars[0].date}."])
        )
    return {
        "symbol": history.symbol,
        "period": history.period,
        "first_date": bars[0].date,
        "first_close": _round(bars[0].close, 4),
        "last_date": bars[-1].date,
        "last_close": _round(bars[-1].close, 4),
        "change_percent": _round(history.change_percent),
        "high": {"date": high.date, "close": _round(high.close, 4)},
        "low": {"date": low.date, "close": _round(low.close, 4)},
        "data_points": len(bars),
        "interval": _interval(bars),
        "source": source_name(history.source),
        "data_as_of": history.label,
        "notice": history.notice,
        "warning": warning,
        "note": _CAVEAT,
    }


def build_market_tools(market: MarketData) -> list[Tool]:
    """The market tools, bound to one ``MarketData`` (so tests can pass a fake-backed one)."""

    def get_stock_quote(args: QuoteArgs) -> dict:
        try:
            return quote_result(market.get_quote(args.symbol))
        except (ValidationError, MarketDataError) as exc:
            raise ToolError(str(exc)) from None

    def get_price_history(args: HistoryArgs) -> dict:
        try:
            return history_result(market.get_history(args.symbol, args.period))
        except (ValidationError, MarketDataError) as exc:
            raise ToolError(str(exc)) from None

    return [
        Tool(
            name="get_stock_quote",
            description=(
                "Get the latest price of a stock or ETF, with the change from the previous "
                "close and how fresh the data is. Use it for any question about a current price."
            ),
            args_model=QuoteArgs,
            run=get_stock_quote,
        ),
        Tool(
            name="get_price_history",
            description=(
                "Summarize a stock or ETF's closing prices over 1M, 6M, 1Y or 5Y: first and "
                "last close, percent change, high and low. Use it for questions about how a "
                "price has moved over time."
            ),
            args_model=HistoryArgs,
            run=get_price_history,
        ),
    ]
