# FinSight: See Finance Clearly

FinSight is an AI finance **education** assistant for beginner investors. It
explains concepts in plain language using a curated knowledge base, shows live
market data, analyzes your saved portfolio, and helps plan savings goals. Every
answer cites its sources and is labelled as education, not advice.

> ⚠️ FinSight is an educational tool. It does not give personalized financial,
> investment or tax advice.

**Status:** 🚧 In progress. See [Project status](#project-status).

## Contents

- [Feature guides and details](#feature-guides-and-details)
- [Architecture](#architecture)
- [AI Assistant tab](docs/tabs/assistant.md#ai-assistant-tab)
- [Portfolio tab](docs/tabs/portfolio.md#portfolio-tab)
- [Markets tab](docs/tabs/markets.md#markets-tab)
- [News specialist](docs/news.md#news-specialist)
- [Financial Goals tab](docs/tabs/goals.md#financial-goals-tab)
- [User profiles (no login)](docs/profiles.md#user-profiles-no-login)
- [Design decisions](#design-decisions)
- [Tool calling](#tool-calling)
- [MCP server](#mcp-server)
- [Workflow and specialists](docs/workflow.md#workflow-and-specialists)
- [Rate limits and caching](#rate-limits-and-caching)
- [Knowledge base](#knowledge-base)
- [Setup](#setup)
- [Logging and tracing](docs/observability.md#logging-and-tracing)
- [Observability: tracing agents with LangSmith](docs/observability.md#observability-tracing-agents-with-langsmith)
- [Cost optimization](docs/cost.md#cost-optimization)
- [Testing](docs/evaluation.md#testing)
- [Evaluation](docs/evaluation.md#evaluation)
- [Project status](#project-status)
- [Disclaimer](#disclaimer)

---

## Feature guides and details

The detail for each tab and each technical area has its own page. This README keeps the
overview, architecture, design decisions, setup and status.

| Page | What it covers |
|---|---|
| [AI Assistant tab](docs/tabs/assistant.md) | The chat: starter questions, labels, sources, data notes, history, errors |
| [Deploying on AWS](docs/deploy.md) | The container, settings, volume, AWS options and safety points |
| [MCP server](docs/mcp.md) | One MCP server for the market tools (used by the app) and the assistant, `ask_finsight` and `search_knowledge_base` (for Claude Desktop), with the client, the fallback and how to connect |
| [Markets tab](docs/tabs/markets.md) | Quote card and chart, the Market specialist and its tools |
| [News specialist](docs/news.md) | Recent headlines for a stock or ETF: cleaning and screening, citations, a plain-words "Why it matters" line, privacy |
| [Portfolio tab](docs/tabs/portfolio.md) | Holdings dashboard, the Portfolio specialist and the approval step |
| [Financial Goals tab](docs/tabs/goals.md) | Goal projections, the Goals specialist, saved goals behind approval |
| [User profiles](docs/profiles.md) | The sidebar picker, onboarding and where the profile is used |
| [Workflow, router and guardrails](docs/workflow.md) | Orchestrator, Router, Guardrails and the safety review |
| [Logging, tracing and observability](docs/observability.md) | Session and call ids, the trace tool, LangSmith tracing |
| [Cost optimization](docs/cost.md) | Every approach, measured cost per question, what was rejected |
| [Testing and evaluation](docs/evaluation.md) | 1001 tests, the router eval, by-hand checks, known gaps |

---

## Architecture

FinSight uses a **router + specialists** design. Every question enters through
one **orchestrator**, which runs the question through a **LangGraph** graph: the
router picks who should answer, one or two specialists run as parallel graph
branches, and a single response comes back. Each specialist has its own tools.
Anything that would save data (add a holding, save a goal) first pauses for the
user to approve it. One MCP server offers the market tools to the Market
specialist and, to outside MCP clients such as Claude Desktop, the whole
assistant (`ask_finsight`, which enters at the input guardrails like any
question) and a knowledge-base search (see [MCP server](#mcp-server)).

```mermaid
flowchart TB
    EXT(["Claude Desktop<br/>other MCP clients"]):::ext
    U(["User · Streamlit tabs"]) --> GI["Guardrails · input<br/>sensitive data · injection<br/>advice · predictions"]:::built
    GI --> O["Orchestrator · LangGraph graph<br/>one call id per question"]:::built
    O --> R["Router<br/>agents · confidence · clarify"]:::built

    subgraph SPEC["Specialists · one, or two in parallel"]
        QA["Finance Q&A"]:::built
        TX["Tax Education"]:::built
        MK["Market"]:::built
        NW["News"]:::built
        PF["Portfolio"]:::built
        GL["Goals"]:::built
    end
    R --> QA
    R --> TX
    R --> MK
    R --> NW
    R --> PF
    R --> GL

    QA --> SY["Synthesis<br/>one answer passes through,<br/>two are combined"]:::built
    TX --> SY
    MK --> SY
    NW --> SY
    PF --> SY
    GL --> SY
    SY --> GO["Guardrails · output<br/>recommendations · leaks"]:::built
    GO --> RESP["Response<br/>answer · labels · sources<br/>data notes · warnings · call id<br/>proposals for approval"]:::built
    RESP --> UO(["Shown to the user"])

    GI -->|declined| FIX["Fixed reply"]:::built
    R -->|"clarify or out of scope"| FIX
    FIX --> RESP

    subgraph DATA["Data and tools"]
        KB[("Knowledge base<br/>Pinecone / NumPy")]:::built
        MCP["MCP server<br/>get_stock_quote · get_price_history<br/>ask_finsight · search_knowledge_base"]:::built
        MT["Market tools"]:::built --> MD["MarketData<br/>cache first"]:::built
        MCP --> MT
        MD --> C[("Cache · SQLite")]:::built
        MD --> YF["yfinance"]:::built
        YF -. backup .-> AV["Alpha Vantage<br/>25 calls/day"]:::built
        NF["Headlines<br/>Yahoo Finance news"]:::built
        OK{"Human OK?<br/>Approve / Reject"}:::built --> DB[("Portfolio and<br/>goals data<br/>SQLite")]:::built
    end
    QA -.-> KB
    TX -.-> KB
    MK -.->|"prices, via MCP client"| MCP
    MK -. "fallback: in-process" .-> MT
    NW -.-> NF
    EXT -->|"ask_finsight"| GI
    EXT -->|"search_knowledge_base"| MCP
    MCP -.-> KB
    PF -.-> OK
    GL -.-> OK

    P[("Profile store<br/>level, risk")]:::built -. shapes answers .-> QA
    P -.-> TX
    LOG[("Logs · session id + call id")]:::built -. traces every step .-> O

    classDef built fill:#e8f5e9,stroke:#4caf50,color:#1b3a1d
    classDef ext fill:#e3f2fd,stroke:#1e88e5,color:#0d2a4a
```

Every box is built (see [Project status](#project-status)). The orchestrator
connects the router and the specialists, gives a routed question one call id, and
combines two answers. Guardrails check each question before the router and each
answer before it is shown. The AI Assistant tab uses all of this. The Portfolio,
Markets and Financial Goals tabs call the services directly, with no model; the
Assistant, Portfolio and Financial Goals tabs all show the Approve / Reject card.

### Layers

| Layer | Folder | Responsibility |
|---|---|---|
| UI | `src/web_app/` | Streamlit app: Assistant, Portfolio, Markets and Goals tabs, sidebar, support references |
| Workflow | `src/workflow/` | Orchestrator (`orchestrator.py`) and its LangGraph graph (`graph.py`), router (`router.py`), router and Q&A evaluation (`router_eval.py`, `qa_eval.py`) |
| Agents | `src/agents/` | Specialists that answer using only their tools and retrieved passages (`qa_agent.py`, `market_agent.py`, `news_agent.py`, `portfolio_agent.py`, `goals_agent.py`) |
| Tools | `src/tools/` | Plain Python functions: market data (quotes, history, cache, call budget), news headlines, portfolio tools, analysis and service, goal tools and service, the approval desk |
| RAG | `src/rag/` | Load articles → chunk by section → embed → vector store → retrieve → check citations |
| Core | `src/core/` | Settings, the OpenAI client (`LLMClient`, including tool calling), tool registry, disclaimers, guardrails, user profiles, the approval gate, the portfolio and goal stores, goal maths, optional LangSmith tracing (`tracing.py`), the per-question token and cost meter (`usage.py`), saved answers (`answer_cache.py`) |
| Utils | `src/utils/` | Input validation, logging with session and call ids, log tracing |
| Data | `src/data/` | 105 curated articles, glossary, sample portfolio |

### Finance Q&A and Tax Education: one class, two specialists

Finance Q&A and Tax Education are **the same `QAAgent` class built twice**
(`src/agents/qa_agent.py`). A small `QASpec` is the only difference:

|  | Finance Q&A (`finance_qa()`) | Tax Education (`tax_education()`) |
|---|---|---|
| Knowledge base | 7 non-tax categories | `taxes` and `retirement` |
| Prompt | Plain-language finance rules | Same rules, plus: never tell users how to file or reduce their own tax; say that limits change yearly and vary by state |
| Disclaimer | Educational only, not financial advice | Adds "not tax advice, check with a qualified tax professional" |
| When nothing matches | Suggests finance topics | Suggests general tax topics and a tax professional |

A new specialist of this kind is just another spec, so fixes to retrieval,
citations or profiles are made once.

### Request flow (Q&A example)

```
question → validate → embed → vector search (top 6, score ≥ 0.30,
                                limited to the specialist's categories,
                                steered by the user's level)
         → no matches? say so (the model is never called)
         → LLM answers ONLY from the numbered passages, citing [n],
           with the user's profile added to its prompt
         → check citations → add the specialist's disclaimer
         → answer + the passages it actually cited
```

### Citations

- Every passage shown to the model is numbered and labelled with its article
  title and section, like `[2] How a 401(k) Works - Contribution limits`.
- After the model answers, each `[n]` is checked against the passages it was
  given. A number it never saw is removed from the text.
- Sources are only the passages the answer cites, shown as title, section and
  the origin URL kept in the article's metadata. Nothing is cited that the
  model did not see.

---

## Design decisions

- **One gateway to OpenAI.** All model calls go through `LLMClient` (retries,
  timeouts, structured replies, embeddings), so agents never touch the SDK
  directly.
- **Answers are grounded or declined.** Specialists answer only from retrieved
  passages or tool results. If nothing relevant is found, they say so instead
  of guessing.
- **The model never does math.** Every number comes from a Python tool.
- **Retrieval can be filtered.** Both stores filter by a list of categories and
  by level (beginner or intermediate). The retriever prefers the user's level,
  promotes much more relevant passages of the other level, and fills from all
  levels when fewer than two good passages exist at the preferred level.
- **A backup vector store.** Pinecone is the main store. If it can't start,
  FinSight switches to a local NumPy index automatically.
- **Parts are passed in from outside.** Agents receive their settings, LLM
  client and store as arguments, so tests run with fakes and never call paid
  APIs.
- **Settings vs secrets.** Settings that aren't secret live in `config.yaml`;
  API keys live only in `.env`.
- **Local app data.** Profiles, the market cache, portfolios and goals live in
  `.data/`, set by `storage.data_dir` in `config.yaml`. It is never committed.
- **Chunks follow the article's structure.** Chunking per `##` section makes
  chunks small, so `top_k` is 6 rather than 4.
- **Cache first, budget second.** Rate limits are treated as a graded
  requirement: every quote goes through the cache, and the paid-for fallback is
  gated by a daily counter.
- **Every failure is traceable.** Each log line has a session id and a call id,
  and errors shown to users carry the same ids (see
  [Logging and tracing](docs/observability.md#logging-and-tracing)). Optional LangSmith traces add the
  step-by-step tree, with counts and timings but never content (see
  [Observability](docs/observability.md#observability-tracing-agents-with-langsmith)).

---

## Tool calling

Specialists that need live data or exact numbers (quotes, portfolio and goal
maths) let the model call tools instead of guessing. Code: `src/core/tooling.py`
and `LLMClient.complete_with_tools` in `src/core/llm.py`.

- A **`Tool`** is a name, a description, a pydantic model for its arguments and
  a plain Python function. The model never does math; the function does.
- The **`ToolRegistry`** turns tools into OpenAI function schemas and runs the
  model's requests. `execute()` never raises: unknown tools, bad JSON, invalid
  arguments and crashes come back as a short result the model can read and
  recover from. Only `ToolError` messages are shown to the model; any other
  exception is logged with its traceback and replaced by a generic message.
- **`complete_with_tools`** loops: the model asks for tools, the registry runs
  them, the results go back as `tool` messages, until the model answers in
  text. After `MAX_TOOL_ROUNDS` (4) rounds the model is told not to call
  tools, so a reply is always produced. The result (`ToolRun`) lists every
  call, so the UI can show which tools were used.
- Every tool call is logged under the caller's call id (`tool call name=…
ok=… duration_ms=…`). Argument values are DEBUG only; output is capped.

---

## MCP server

FinSight runs **one MCP server** (`python -m src.tools.mcp_server`, over stdio) with four tools in
two groups. Details, settings and how to connect Claude Desktop are in
[docs/mcp.md](docs/mcp.md).

| Group | Tools | Who uses them |
|---|---|---|
| Market data | `get_stock_quote`, `get_price_history` | The Market specialist reads prices through the server and falls back to the same tools in-process if it is down |
| The assistant | `ask_finsight`, `search_knowledge_base` | MCP clients such as Claude Desktop: the whole assistant answers with sources, or the article passages are returned for the client to cite |

The assistant tools use the app's guardrails, are read-only (no profile, nothing can be saved or
approved) and `ask_finsight` is limited to 12 questions a minute because each costs a model call.
Set `mcp.assistant_tools: false` in `config.yaml` to offer only the price tools.

---

## Rate limits and caching

Alpha Vantage's free tier allows **25 calls a day** (and about one request a
second), so every price is cached and the daily limit is counted. Code:
`src/tools/market_data.py`, `market_providers.py`, `cache.py`, `budget.py`.

For each request, `MarketData` tries these in order and stops at the first
that works:

1. **Fresh cache.** A quote is fresh for 30 minutes (`market.cache_ttl_minutes`).
   History (1M, 6M, 1Y, 5Y) is fresh for 6 hours, since daily bars change once
   a day. No provider is called. **Exception:** an answer saved from the backup
   (a short history and a daily call spent) is checked against yfinance again
   after 10 minutes, so one outage does not pin the short data for 6 hours.
   That re-check never calls Alpha Vantage; if yfinance still fails, the saved
   answer is kept.
2. **yfinance** (primary, no key, no daily limit).
3. **Alpha Vantage** (backup), only if the daily budget has calls left.
4. **Stale cache.** If every provider fails, the last good data is returned,
   marked as old, with a notice saying so.
5. **A friendly error.** Only when there is nothing cached at all.

Details:

- **Cache:** SQLite file in `.data/`. Reads can ask for fresh-only or
  allow-stale; the Markets tab shows the age of every price.
- **Call budget:** an atomic counter per UTC day (`INSERT … RETURNING`), so two
  sessions can't spend the same call. When the 25 are used, Alpha Vantage is
  skipped and the log says so.
- **Mistyped symbols are free:** if a provider says the symbol does not exist
  (as opposed to being down), the budgeted Alpha Vantage backup is skipped, so
  typos cannot use up the 25 daily calls. Other free providers are still tried.
- **Honest data:** Alpha Vantage's free `compact` history holds about 100 daily
  bars. If that does not cover the period asked for (for example 1Y), the
  result is marked `limited` instead of pretending to be complete.
- **Notices:** a fallback tells the user, for example "Yahoo Finance was
  unavailable. Used Alpha Vantage instead."
- **No secrets in errors or logs:** the Alpha Vantage URL contains the key, so
  it is never logged or shown; only the error type is.

---

## Knowledge base

105 curated Markdown articles from public sources (investor.gov, irs.gov, treasurydirect.gov, finra.org, federalreserve.gov, ncua.gov, etc.).
Each article's metadata header holds its title, category, level (beginner or
intermediate) and the source URL. Articles are split into chunks one `##`
section at a time, so a chunk never spans two headings (622 chunks in total).

| Category | Articles |
|---|---:|
| Budgeting & saving | 10 |
| Debt & credit | 8 |
| Investing basics | 27 |
| Markets & economics | 11 |
| Planning & goals | 7 |
| Retirement | 14 |
| Risk & diversification | 12 |
| Taxes | 16 |

---

## Setup

**Requirements:** Python 3.12, an OpenAI API key, and optionally Pinecone and
Alpha Vantage keys.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env   # then fill in your keys
```

| Key | Needed for |
|---|---|
| `OPENAI_API_KEY` | Required: chat and embeddings |
| `PINECONE_API_KEY` | Optional: without it, the local NumPy index is used |
| `ALPHA_VANTAGE_API_KEY` | Optional: backup market data provider |
| `LANGSMITH_API_KEY` | Optional: trace questions in LangSmith (see [Observability](docs/observability.md#observability-tracing-agents-with-langsmith)) |

### Build the knowledge index (one time)

```bash
python scripts/build_index.py     # re-run after changing articles or chunking
python scripts/build_index.py --query "What is an ETF?"   # test search
```

### Run the app

```bash
streamlit run src/web_app/app.py
```

Run it with the Python that has the requirements installed (the `.venv` above). If
`yfinance` is missing there, every price falls back to Alpha Vantage, which gives
only about 100 daily bars and spends its 25 free calls a day: the Markets tab then
says "Change since <date>" instead of "Change over 1Y", and the log shows
`yfinance failed: ModuleNotFoundError`.

**Check before you start (or present).** This reads the environment only, with no network
and no model call, and prints names and yes/no, never a key:

```bash
.venv/bin/python scripts/preflight.py
```

It checks the Python (the project's `.venv`), `yfinance`, the three API keys and the
knowledge base. A missing OpenAI key or empty knowledge base is an error (exit code 1); a
missing `yfinance` is a warning with its consequence. The app runs the same checks once per
browser session: a missing `yfinance` or a blocking error shows as a banner at the top of
the page, every check is logged under the session id (`preflight check=... status=...`),
and Support info shows a one-line summary. Open the Markets tab once before presenting so
the first price is already cached.

---

## Project status

✅ = done, ⬜ = not done. Rows are in build order, so working top to bottom never needs
something that is not built yet.

| # | Area | Status |
|---:|---|---|
| 1 | Config, logging, validation, `LLMClient` | ✅ Done |
| 2 | Knowledge base (105 articles) | ✅ Done |
| 3 | RAG pipeline (chunker, Pinecone/NumPy, retriever) | ✅ Done |
| 4 | Section-level chunks and citations | ✅ Done |
| 5 | Finance Q&A and Tax Education specialists (`QAAgent`) | ✅ Done |
| 6 | User profiles: store, sidebar picker, onboarding form | ✅ Done |
| 7 | Profile used in prompts and in level-based retrieval | ✅ Done |
| 8 | Market data: cache, daily call budget, yfinance + Alpha Vantage | ✅ Done |
| 9 | Logging with session and call ids, trace tool, support references | ✅ Done |
| 10 | Tool calling in `LLMClient` (registry, safe executor, round limit) | ✅ Done |
| 11 | Market tools for the model (quote, price history) | ✅ Done |
| 12 | Market specialist (`MarketAgent`) | ✅ Done |
| 13 | Router (routes, clarifying questions, composite limit) | ✅ Done |
| 14 | Router test set (149 questions) and accuracy script (148/149 on the latest runs) | ✅ Done |
| 15 | Orchestrator: route, run one or two specialists, combine, one call id | ✅ Done |
| 16 | Guardrails: shared input and output checks | ✅ Done |
| 17 | AI Assistant tab | ✅ Done |
| 18 | Markets tab (the watchlist was not built) | ✅ Done |
| 19 | Portfolio specialist and the approval step; CSV import | ✅ Done |
| 20 | Portfolio tab with dashboard | ✅ Done |
| 21 | Goals specialist (low/base/high projections, saved goals behind approval) | ✅ Done |
| 22 | Financial Goals tab | ✅ Done |
| 23 | Cost optimization: usage meter, saved answers, router model setting | ✅ Done |
| 24 | MCP integration: the market tools and the assistant served by an MCP server (Claude Desktop connector), with a direct fallback for prices | ✅ Done |
| 25 | Safety review: disclaimers on every screen, advice-refusal checks across all tabs | ✅ Done |
| 26 | Observability: LangSmith tracing | ✅ Done |
| 27 | News specialist (`NewsAgent`): recent headlines for a stock or ETF, dated, cited, with a plain-words "Why it matters" line, never cached | ✅ Done |
| 29 | LangGraph pipeline: guard, saved answer, route, `Send` fan-out, assemble, finish; optional saved chat state | ✅ Done |
| 28 | Q&A answer eval: 20 labelled questions scored on retrieval, citation, terms and faithfulness (20/20) | ✅ Done |

---

## Disclaimer

FinSight explains financial concepts and shows illustrative calculations. It
does not know your full situation and cannot recommend specific investments.
For decisions about your money, consider speaking with a licensed financial
professional.
