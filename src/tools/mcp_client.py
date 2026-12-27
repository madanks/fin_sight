"""The app's side of MCP: call the market tools on the MCP server, fall back to direct calls.

The Market specialist's two tools can run in another process through MCP
(``src/tools/mcp_server.py``). This module is the client. Rules:

- **The app never depends on the server.** If it cannot start, does not answer in time or dies,
  the very same tool runs in-process (``transport=direct_fallback``) and the question is
  answered normally. After a failure the client does not try again for ``retry_after_seconds``,
  so a broken server costs one timeout, not one per price.
- **A deliberate "no" is not a failure.** If the server answers "that symbol does not exist" the
  model is told so (a ``ToolError``) and nothing falls back, exactly as with the direct tool.
- **One connection, in a background thread.** The tools run synchronously inside the model's
  tool loop and from several threads, so a small event loop in its own thread owns the
  connection and every call waits for its result there. The server starts lazily on the first
  price, or earlier with ``warm_up()`` so the first question is not slowed down.
- **Same ids on both sides.** Every request carries the session id and call id (MCP ``_meta``),
  so one question's lines in the app log and the server log share them.

Privacy: log lines and trace spans hold the tool name, transport, timings and an exception type
name; never a symbol, a price or an error message from a provider or from the server process.
"""

from __future__ import annotations

import asyncio
import atexit
import dataclasses
import os
import re
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from typing import Any

from src.core.config import PROJECT_ROOT, Settings
from src.core.tooling import Tool, ToolError
from src.core.tracing import span
from src.utils.logging import current_call_id, current_session_id, get_logger

log = get_logger(__name__)

ConnectFactory = Callable[[], AbstractAsyncContextManager]
_FASTMCP_PREFIX = re.compile(r"^Error executing tool \w+: ")
_RESULT_SLACK = 5.0  # seconds the caller waits beyond the call timeout the session enforces


class McpUnavailable(Exception):
    """The server could not be used (not started, too slow, closed). Use the direct tool."""


class McpToolFailure(Exception):
    """The server ran the tool and it said no (unknown symbol, no data). Not a fallback case."""


# The only settings the server needs from the app's environment. The MCP SDK gives a child
# process just a small safe set of variables, so without these a deployment that keeps its
# settings in the environment (no .env file) would give the server a different data folder
# (its own price cache and call counter) and no Alpha Vantage key. The OpenAI and Pinecone keys
# are deliberately not passed: the price tools do not use them.
SERVER_ENV_NAMES = ("FINSIGHT_DATA_DIR", "ALPHA_VANTAGE_API_KEY")


def server_params() -> Any:
    """How to start the server: this Python, from the project folder, with its few settings."""
    from mcp import StdioServerParameters
    from mcp.client.stdio import get_default_environment

    env = get_default_environment()
    env.update({n: os.environ[n] for n in SERVER_ENV_NAMES if os.environ.get(n)})
    return StdioServerParameters(
        command=sys.executable, args=["-m", "src.tools.mcp_server"], cwd=PROJECT_ROOT, env=env
    )


@asynccontextmanager
async def stdio_session() -> AsyncIterator[Any]:
    """Start the server as a child process and say hello. Closing this stops the process."""
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client

    params = server_params()
    # The server logs to its own file, so keep its stderr out of the app's terminal.
    with open(os.devnull, "w") as errlog:
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


class McpMarketClient:
    def __init__(
        self,
        connect: ConnectFactory = stdio_session,
        *,
        start_timeout: float = 15.0,
        call_timeout: float = 30.0,
        retry_after: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._connect = connect
        self._start_timeout = start_timeout
        self._call_timeout = call_timeout
        self._retry_after = retry_after
        self._clock = clock
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any = None
        self._stop: asyncio.Event | None = None
        self._future: Any = None
        self._down_until = 0.0

    @classmethod
    def from_settings(cls, settings: Settings) -> McpMarketClient | None:
        """The client the settings ask for, or None (disabled, or the mcp package is missing)."""
        if not settings.mcp.enabled:
            log.info("mcp off: mcp.enabled is false; market tools run directly")
            return None
        try:
            import mcp  # noqa: F401
        except ImportError:
            log.warning("mcp off: the mcp package is not installed; market tools run directly")
            return None
        m = settings.mcp
        client = cls(
            start_timeout=m.start_timeout_seconds,
            call_timeout=m.call_timeout_seconds,
            retry_after=m.retry_after_seconds,
        )
        atexit.register(client.close)
        return client

    # ---- connection ----

    def warm_up(self) -> None:
        """Start connecting in the background so the first price does not wait for it."""
        threading.Thread(target=self._warm, name="mcp-warm-up", daemon=True).start()

    def _warm(self) -> None:
        try:
            self._open()
        except McpUnavailable:
            pass  # already logged; the first real call falls back

    def _open(self) -> Any:
        with self._lock:
            if self._session is not None:
                return self._session
            wait = self._down_until - self._clock()
            if wait > 0:
                raise McpUnavailable(f"cooling down for {int(wait) + 1}s")
            return self._start_locked()

    def _start_locked(self) -> Any:
        started = time.perf_counter()
        log.info("mcp client connecting")
        ready = threading.Event()
        box: dict[str, Any] = {}
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, name="mcp-client", daemon=True)
        thread.start()

        async def main() -> None:
            self._stop = asyncio.Event()
            try:
                async with self._connect() as session:
                    box["session"] = session
                    ready.set()
                    await self._stop.wait()
            except BaseException as exc:  # noqa: BLE001 - recorded by type name, then re-raised
                box["error"] = type(exc).__name__
                raise
            finally:
                ready.set()
                self._session = None

        future = asyncio.run_coroutine_threadsafe(main(), loop)
        ok = ready.wait(self._start_timeout) and "session" in box
        if not ok:
            reason = box.get("error") or "timeout"
            self._teardown(loop, thread, future)
            self._down_until = self._clock() + self._retry_after
            log.warning("mcp client unavailable reason=%s retry_in_s=%d",
                        reason, int(self._retry_after))
            raise McpUnavailable(reason)
        self._loop, self._thread, self._session = loop, thread, box["session"]
        self._future = future
        log.info("mcp client ready duration_ms=%d", int((time.perf_counter() - started) * 1000))
        return self._session

    def _teardown(self, loop, thread, future) -> None:
        if self._stop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._stop.set)
        try:
            future.result(timeout=5)
        except BaseException:  # noqa: BLE001 - the failure was already recorded
            future.cancel()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)

    def _mark_down(self, reason: str) -> None:
        with self._lock:
            loop, thread, future = self._loop, self._thread, self._future
            self._session = self._loop = self._thread = None
            self._down_until = self._clock() + self._retry_after
        log.warning("mcp client unavailable reason=%s retry_in_s=%d",
                    reason, int(self._retry_after))
        if loop is not None and future is not None:
            threading.Thread(target=self._teardown, args=(loop, thread, future),
                             daemon=True).start()

    def close(self) -> None:
        with self._lock:
            loop, thread, future = self._loop, self._thread, self._future
            self._session = self._loop = self._thread = None
        if loop is not None and future is not None:
            self._teardown(loop, thread, future)
            log.info("mcp client closed")

    # ---- calls ----

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool on the server. Raises McpUnavailable (use the direct tool) or
        McpToolFailure (the server said no)."""
        session = self._open()
        loop = self._loop
        meta = {"session_id": current_session_id(), "call_id": current_call_id()}
        started = time.perf_counter()
        coro = session.call_tool(
            name, arguments, read_timeout_seconds=timedelta(seconds=self._call_timeout),
            meta=meta,
        )
        try:
            result = asyncio.run_coroutine_threadsafe(coro, loop).result(
                timeout=self._call_timeout + _RESULT_SLACK
            )
        except BaseException as exc:  # noqa: BLE001 - any transport problem means "fall back"
            reason = type(exc).__name__
            self._mark_down(reason)
            raise McpUnavailable(reason) from None
        text = "".join(c.text for c in result.content if getattr(c, "type", "") == "text")
        took = int((time.perf_counter() - started) * 1000)
        if result.isError:
            log.warning("mcp client call tool=%s ok=false duration_ms=%d", name, took)
            raise McpToolFailure(_FASTMCP_PREFIX.sub("", text) or "The tool failed.")
        log.info("mcp client call tool=%s ok=true duration_ms=%d result_chars=%d",
                 name, took, len(text))
        return text


def route_through_mcp(tools: list[Tool], client: McpMarketClient) -> list[Tool]:
    """The same tools, but each one asks the MCP server first and falls back to itself."""

    def wrap(tool: Tool) -> Tool:
        def run(args: Any) -> Any:
            with span("mcp.call", "tool", inputs={"tool_name": tool.name}) as sp:
                try:
                    text = client.call(tool.name, args.model_dump())
                except McpToolFailure as exc:
                    sp.set(transport="mcp", ok=False)
                    raise ToolError(str(exc)) from None
                except McpUnavailable as exc:
                    sp.set(transport="direct_fallback", reason=str(exc)[:40])
                    log.warning("mcp fallback tool=%s transport=direct reason=%s",
                                tool.name, str(exc)[:40])
                    return tool.run(args)
                sp.set(transport="mcp", ok=True)
                return text

        return dataclasses.replace(tool, run=run)

    return [wrap(t) for t in tools]
