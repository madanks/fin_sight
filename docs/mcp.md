# MCP server for market data

[← Back to the README](../README.md)

## MCP server

**MCP** (Model Context Protocol) is a standard way for an app to call tools that live in another
process. FinSight exposes its two market tools, `get_stock_quote` and `get_price_history`, as an
MCP server, and the Market specialist reads prices through it. Code: `src/tools/mcp_server.py`
(the server) and `src/tools/mcp_client.py` (the app's side).

```
Market specialist ──tool call──► ToolRegistry ──► MCP client ──stdio──► MCP server (own process)
                                      │                                      │
                                      └── falls back to the same tool ◄──    └── MarketData: cache,
                                          in-process if the server             yfinance, Alpha Vantage
                                          is down or too slow                  and its 25-a-day budget
```

### Why it is built this way

- **The same tools, not new ones.** The server wraps the exact functions in `market_tools.py`
  against the same `MarketData`, so a price is identical whichever way it is reached (checked by
  a test that compares the figures, and live).
- **The cache and the daily Alpha Vantage budget are shared.** Both live on disk (SQLite), so the
  server and the app draw from the same 25 calls a day and the same cached prices. MCP cannot
  bypass the rate limit.
- **The app never depends on the server.** If the server cannot start, does not answer within
  `mcp.call_timeout_seconds` or dies, the same tool runs in-process and the question is answered
  normally. After a failure the client waits `mcp.retry_after_seconds` before trying again, so a
  broken server costs one timeout, not one per price.
- **A deliberate "no" is not a failure.** "That symbol does not exist" comes back from the server
  as a tool error, is shown to the model as usual, and does not trigger the fallback.
- **Only on the real path.** `build_orchestrator` uses MCP when it builds the market data itself.
  A market passed in (tests, or a caller with its own) is used directly, so nothing starts a
  process behind its back. The Markets tab and the Portfolio tab call the data code directly,
  not through MCP.
- **Started early.** The server starts in the background when the assistant is created, so the
  first price question is not slowed by process start-up (about 0.7 s on this machine).

### Settings (`config.yaml`)

```yaml
mcp:
  enabled: true              # false: always use the direct tools
  start_timeout_seconds: 15  # waiting for the server to start and say hello
  call_timeout_seconds: 30   # waiting for one price lookup
  retry_after_seconds: 60    # after a failure, use the direct tools this long before retrying
```

The package is `mcp>=1.9,<2` in `requirements.txt` (version 2 renamed the server class). Without
it, or with `enabled: false`, the tools run directly and the start-up check says so.

### Running the server by hand

```bash
.venv/bin/python -m src.tools.mcp_server
```

It speaks MCP on stdin and stdout and waits, so it prints nothing; any MCP client can connect to
it (it is a standard stdio server). The app starts and stops it for you.

### Traceability

Every request carries the session id and call id (MCP `_meta`). The server logs each call under
the same two ids, to its own file, `.data/logs/mcp_server.log` (a separate file, so two processes
never rotate one file). `python scripts/trace_logs.py <call id>` merges both logs by time:

```
... | e2e-mcp-ok | 62b2df70 | src.agents.market_agent | question received agent=market ...
... | e2e-mcp-ok | 62b2df70 | src.tools.market_data   | market served kind=quote ... origin=live
... | e2e-mcp-ok | 62b2df70 | src.tools.mcp_server    | mcp tool call tool=get_stock_quote ok=true duration_ms=1472
... | e2e-mcp-ok | 62b2df70 | src.tools.mcp_client    | mcp client call tool=get_stock_quote ok=true duration_ms=1486
... | e2e-mcp-ok | 62b2df70 | src.core.tooling        | tool call name=get_stock_quote ok=true duration_ms=1487
```

When it falls back, the log has `mcp fallback tool=get_stock_quote transport=direct reason=...`.
The LangSmith trace gets an `mcp.call` step under the tool step with `transport=mcp` or
`transport=direct_fallback`, so a trace shows which way each price came.

Only ids that look like ids are accepted from the client (letters, digits, `_` and `-`, at most
40 characters), so a request cannot forge a log line.

### Privacy

The server's own log lines hold the tool name, ok or failed, and timings; never a price or a
provider's error message. The client logs and trace steps hold the tool name, transport,
timings and an exception type name. A tool crash shows the model only "The tool failed. Try
again later.", with the details in the log. The server loads its own `.env`, so no key is passed
through the client. The ticker the user typed goes to a process on the same machine, nowhere else.

### Tried and checked

| What | Result |
|---|---|
| Real server process, real Yahoo Finance | A VTI quote and a 1M history came back with the same fields as the direct tool; a bad symbol gave the same message as the direct tool; first quote 2.5 s including start-up, a history 0.15 s |
| Whole app, real model | "What is VTI trading at today?" and a two-part question ("What is an ETF, and what is the latest price of AAPL?") answered correctly; one call id spans the app and server log lines |
| Server forced down | Both questions still answered correctly through the in-process tools; the log shows the fallback and the quiet period |
| Not checked | A third-party MCP client (such as a desktop assistant) connecting to the server, and the LangSmith dashboard view of the `mcp.call` step |
