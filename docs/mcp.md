# MCP server: market data and the FinSight assistant

[← Back to the README](../README.md)

## MCP server

**MCP** (Model Context Protocol) is a standard way for a program to call tools that live in
another process. FinSight has **one MCP server** (`src/tools/mcp_server.py`, started with
`python -m src.tools.mcp_server`) that serves two things:

| For | Tools | Used by |
|---|---|---|
| **Market data** | `get_stock_quote`, `get_price_history` | The app's Market specialist, through the MCP client (`src/tools/mcp_client.py`), and any MCP client |
| **The FinSight assistant** | `ask_finsight`, `search_knowledge_base` | MCP clients such as Claude Desktop (`src/tools/mcp_assistant.py`); the app itself does not use these |

```
Inside the app:
Market specialist ──► ToolRegistry ──► MCP client ──stdio──► ┐
                           │ falls back to the same tool     │
                           └─ in-process if the server is    │
                              down or too slow               │
                                                             ▼
Claude Desktop, or any MCP client ──stdio──────────►  MCP server (own process)
                                                        ├─ get_stock_quote, get_price_history
                                                        │     └─ MarketData: cache, yfinance,
                                                        │        Alpha Vantage and its 25-a-day budget
                                                        └─ ask_finsight, search_knowledge_base
                                                              └─ orchestrator (router, specialists,
                                                                 guardrails) and the retriever
```

The first half of this page explains the market tools and the app's client; the assistant tools
and how to connect Claude Desktop are under
[The assistant as an MCP connector](#the-assistant-as-an-mcp-connector-for-claude-desktop-and-other-mcp-clients).

### Why it is built this way

- **The same tools, not new ones.** For prices the server wraps the exact functions in `market_tools.py`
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
- **One server for both jobs.** The assistant tools run in the same process as the price tools,
  on the same market data, cache, budget, logs and ids, so there is one entry to configure and
  nothing to keep in step. The assistant inside the server is built with the server's own market
  data, so it never starts a second server.

### The assistant as an MCP connector (for Claude Desktop and other MCP clients)

The same server also offers two more tools, so an MCP client such as Claude Desktop can use the
FinSight assistant itself. Code: `src/tools/mcp_assistant.py`.

| Tool | What it does | Cost |
|---|---|---|
| `ask_finsight(question)` | The whole assistant answers: router, Finance Q&A, Tax Education, Market, guardrails and citations. Returns "Answered by ...", the answer with its disclaimer, the cited sources and any price notes | One model call or two, about $0.001 to $0.002 a question |
| `search_knowledge_base(query, category?)` | The best-matching passages from the 105 curated articles, each with title, section, level, category, match score and a link to the source article, for the caller to read and cite | One embedding, a fraction of a cent |
| `get_stock_quote`, `get_price_history` | The two market tools described above | Free (cached, yfinance first) |

`category` is one of `budgeting_saving`, `debt_credit`, `investing_basics`, `markets_economics`,
`planning_goals`, `retirement`, `risk_diversification`, `taxes` (a test fails if an article uses
another one).

Because an outside program is now asking the questions, these rules apply:

- **Education, never advice.** `ask_finsight` goes through the same guardrails as the app. "Should
  I buy Tesla?" gets the fixed decline (instantly, with no model call), and every answer keeps its
  educational disclaimer. A declined question comes back as a normal reply, not as an error.
- **Nothing can be saved.** There is no profile, so the Portfolio and Goals specialists can only
  say "choose a profile". Their approval proposals are never returned, and no tool can approve,
  write or delete anything. Both tools are marked read-only.
- **A spending limit.** `ask_finsight` is limited to `mcp.ask_per_minute` (12) questions a
  minute in this process, so a looping client cannot run up a bill. Searching is not limited.
- **Search is checked too.** A search phrase with a card number, a key or an instruction override
  is declined before anything is sent to the embedding model. Advice-style phrases are searched,
  because the result is only article text.
- **Built on first use.** The assistant and the retriever start on the first call, so the market
  tools start fast and keep working without an OpenAI key. If they cannot start, the client sees
  "FinSight could not answer right now. Try again later.", with the reason in the log.
- **No second server.** The assistant inside the server is built with the server's own market
  data, so it does not start another MCP server.
- **Logs.** Lines hold ids, the agents' names, counts and timings, never the question, the answer
  or a passage. An `mcp ask answered answer_call=... request_call=...` line links the client's
  call id to the assistant's own call id for that question.

#### Connecting Claude Desktop

Add this to `~/Library/Application Support/Claude/claude_desktop_config.json` (inside the
existing `mcpServers` block if there is one), then quit Claude Desktop with Cmd+Q and reopen it:

```json
"finsight": {
  "command": "/Users/madan/FDE-Details/projects/fin_sight/.venv/bin/python",
  "args": ["-m", "src.tools.mcp_server"],
  "env": { "PYTHONPATH": "/Users/madan/FDE-Details/projects/fin_sight" }
}
```

The key (`finsight` here) is only the name Desktop shows; the server needs no API keys passed in
because it reads the project's `.env` itself. Try: "Ask FinSight what an ETF is", "Search the
FinSight knowledge base for how capital gains are taxed", "Use FinSight to get the price of
VTI". Set `mcp.assistant_tools: false` to offer only the two market tools.

### Settings the server inherits

The app starts the server with a small environment: the SDK's safe defaults plus `FINSIGHT_DATA_DIR` and `ALPHA_VANTAGE_API_KEY` when they are set (`server_params()` in `src/tools/mcp_client.py`). That keeps the server's price cache and Alpha Vantage call counter in the app's data folder, and gives the backup provider its key, when the settings come from the environment (as in a container) and not from a `.env` file. The OpenAI and Pinecone keys are not passed.

### Settings (`config.yaml`)

```yaml
mcp:
  enabled: true              # false: always use the direct tools
  start_timeout_seconds: 15  # waiting for the server to start and say hello
  call_timeout_seconds: 30   # waiting for one price lookup
  retry_after_seconds: 60    # after a failure, use the direct tools this long before retrying
  assistant_tools: true      # also offer ask_finsight and search_knowledge_base
  ask_per_minute: 12         # most ask_finsight questions a minute (each costs a model call)
```

The package is `mcp>=1.9,<2` in `requirements.txt` (version 2 renamed the server class). Without
it, or with `enabled: false`, the tools run directly and the start-up check says so.

### Running the server by hand

```bash
.venv/bin/python -m src.tools.mcp_server
```

It speaks MCP on stdin and stdout and waits, so it prints nothing; any MCP client can connect to
it (it is a standard stdio server). The app starts and stops it for you; Claude Desktop starts
its own copy from its config (see below). Set `mcp.assistant_tools: false` to offer only the two
price tools.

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

A call from Claude Desktop carries no FinSight ids, so the server gives it its own (session `mcp`,
a fresh call id), and `mcp ask answered answer_call=... request_call=...` ties the assistant's
own call id to it. When the app's price lookup falls back, the log has `mcp fallback tool=get_stock_quote transport=direct reason=...`.
The LangSmith trace gets an `mcp.call` step under the tool step with `transport=mcp` or
`transport=direct_fallback`, so a trace shows which way each price came.

Only ids that look like ids are accepted from the client (letters, digits, `_` and `-`, at most
40 characters), so a request cannot forge a log line.

### Privacy

The server's own log lines hold the tool name, ok or failed, and timings; never a price, a
provider's error message, a question, an answer or a passage. The client logs and trace steps hold the tool name, transport,
timings and an exception type name. A tool crash shows the model only "The tool failed. Try
again later.", with the details in the log. The server loads its own `.env`, so no key is passed
through the client. The ticker the user typed goes to a process on the same machine, nowhere else.

### Tried and checked

| What | Result |
|---|---|
| Real server process, real Yahoo Finance | A VTI quote and a 1M history came back with the same fields as the direct tool; a bad symbol gave the same message as the direct tool; first quote 2.5 s including start-up, a history 0.15 s |
| Whole app, real model | "What is VTI trading at today?" and a two-part question ("What is an ETF, and what is the latest price of AAPL?") answered correctly; one call id spans the app and server log lines |
| Server forced down | Both questions still answered correctly through the in-process tools; the log shows the fallback and the quiet period |
| Assistant tools, real server process | Four tools listed; "What is an ETF?" answered with sources; a price question answered by Market; "Should I buy Tesla?" declined at once; "Add 10 shares of AAPL to my portfolio" only said to choose a profile; a knowledge search returned six cited passages with links; a card number in a search phrase was declined; an unknown category was refused |
| Not checked | Claude Desktop itself asking a question, and the LangSmith dashboard view of the `mcp.call` step |
