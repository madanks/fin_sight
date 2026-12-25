"""An MCP server that serves the market tools (stdio).

MCP (Model Context Protocol) is a standard way for an app to call tools that live in another
process. This server exposes the same two tools the Market specialist already has,
``get_stock_quote`` and ``get_price_history``, and nothing else. They are the very same
functions from ``market_tools.py`` run against the same ``MarketData``, so the answers are
identical whichever way they are reached, and the cache and the daily Alpha Vantage budget
(both on disk) are shared with the app.

Run it by hand to see it start (the app starts it for you):

    .venv/bin/python -m src.tools.mcp_server

Stdout carries the protocol, so this module must never print. Logs go to stderr and to
``.data/logs/mcp_server.log`` (a separate file, so two processes never rotate one file).

Traceability: the client sends its session id and call id with every request (MCP
``_meta``). The server logs each call under the same two ids, so
``python scripts/trace_logs.py <call id>`` finds the app's lines and the server's lines of
one question together. Only ids that look like ids are accepted.

Privacy: this server's own log lines hold the tool name, ok/failed and timings, never a
price or an error message from a provider (the market data code logs a symbol, as it always
has).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any, Literal

import anyio
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.fastmcp.exceptions import ToolError as McpToolError
from mcp.types import ToolAnnotations
from pydantic import ValidationError as PydanticValidationError

from src.core.config import get_settings
from src.core.tooling import Tool, ToolError, to_text
from src.tools.market_data import MarketData, build_market_data
from src.tools.market_tools import build_market_tools
from src.tools.mcp_assistant import CATEGORIES, AssistantTools
from src.utils.logging import call_context, get_logger, session_context, setup_logging

log = get_logger("src.tools.mcp_server")  # not __name__: run with -m it would say __main__

SERVER_NAME = "finsight"
GENERIC_FAILURE = "The tool failed. Try again later."
_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _id_from(meta: Any, key: str) -> str | None:
    """An id sent by the client, or None if absent or not shaped like an id (no log forging)."""
    value = getattr(meta, key, None) if meta is not None else None
    return value if isinstance(value, str) and _ID.match(value) else None


def _run(name: str, work: Callable[[], str], session_id: str | None,
         call_id: str | None) -> str:
    """Run one tool's work under the caller's ids; return its text or raise a safe MCP error."""
    with session_context(session_id or "mcp"), call_context(call_id, new=call_id is None):
        start = time.perf_counter()

        def took() -> int:
            return int((time.perf_counter() - start) * 1000)

        try:
            text = work()
        except ToolError as exc:
            log.warning("mcp tool call tool=%s ok=false reason=tool_error duration_ms=%d",
                        name, took())
            raise McpToolError(str(exc)) from None
        except Exception:
            log.exception("mcp tool crashed tool=%s", name)
            raise McpToolError(GENERIC_FAILURE) from None
        log.info("mcp tool call tool=%s ok=true duration_ms=%d result_chars=%d",
                 name, took(), len(text))
        return text


def _market_work(tool: Tool, arguments: dict[str, Any]) -> Callable[[], str]:
    def work() -> str:
        try:
            args = tool.args_model.model_validate(arguments)
        except PydanticValidationError:
            raise ToolError("The tool arguments were not valid.") from None
        return to_text(tool.run(args))

    return work


ASK_DESCRIPTION = (
    "Ask FinSight, an educational finance assistant, a question in plain language: how an ETF "
    "or a tax rule works, what a stock or ETF costs right now, how savings grow. It answers "
    "from a curated knowledge base with cited sources and live prices. It teaches; it never "
    "gives personal investment advice, tells you what to buy or sell, or predicts prices, and it "
    "says so when asked. It has no access to anyone's portfolio or goals and saves nothing."
)
SEARCH_DESCRIPTION = (
    "Search FinSight's curated finance-education articles and return the best-matching passages "
    "with title, section, level and a link to the source article, for you to read and cite. "
    "Optionally limit the search to one category."
)


def build_server(market: MarketData, assistant: AssistantTools | None = None) -> FastMCP:
    """The MCP server, bound to one ``MarketData`` (tests pass one backed by fakes).

    With ``assistant`` it also offers ``ask_finsight`` and ``search_knowledge_base``.
    """
    tools = {t.name: t for t in build_market_tools(market)}
    server = FastMCP(
        SERVER_NAME,
        instructions=(
            "FinSight: finance education. Latest prices and price history for stocks and ETFs, "
            "and (when offered) an assistant and a knowledge-base search. Educational use only, "
            "not financial advice."
        ),
    )

    async def call(name: str, work: Callable[[], str], ctx: Context) -> str:
        meta = ctx.request_context.meta
        ids = (_id_from(meta, "session_id"), _id_from(meta, "call_id"))
        # Provider and model calls block, so run them off the event loop (it still answers pings).
        return await anyio.to_thread.run_sync(lambda: _run(name, work, *ids))

    @server.tool(name="get_stock_quote", description=tools["get_stock_quote"].description)
    async def get_stock_quote(symbol: str, ctx: Context) -> str:
        work = _market_work(tools["get_stock_quote"], {"symbol": symbol})
        return await call("get_stock_quote", work, ctx)

    @server.tool(name="get_price_history", description=tools["get_price_history"].description)
    async def get_price_history(
        symbol: str, ctx: Context, period: Literal["1M", "6M", "1Y", "5Y"] = "1Y"
    ) -> str:
        work = _market_work(tools["get_price_history"], {"symbol": symbol, "period": period})
        return await call("get_price_history", work, ctx)

    if assistant is not None:
        read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=True)

        @server.tool(name="ask_finsight", description=ASK_DESCRIPTION, annotations=read_only)
        async def ask_finsight(question: str, ctx: Context) -> str:
            return await call("ask_finsight", lambda: assistant.ask(question), ctx)

        @server.tool(name="search_knowledge_base", description=SEARCH_DESCRIPTION,
                     annotations=read_only)
        async def search_knowledge_base(
            query: str, ctx: Context, category: Literal[CATEGORIES] | None = None  # type: ignore[valid-type]
        ) -> str:
            return await call("search_knowledge_base",
                              lambda: assistant.search(query, category), ctx)

    return server


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.storage.data_dir / "logs" / "mcp_server.log")
    logging.getLogger("mcp").setLevel(logging.WARNING)  # its per-request lines carry no ids
    with session_context("mcp-server"), call_context(new=True):
        log.info("mcp server starting name=%s", SERVER_NAME)
        market = build_market_data(settings)
        assistant = AssistantTools(settings, market) if settings.mcp.assistant_tools else None
        log.info("mcp server tools market=2 assistant=%s", 2 if assistant else 0)
        server = build_server(market, assistant)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
