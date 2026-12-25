# Logging, tracing and observability

[← Back to the README](../README.md)

## Logging and tracing

Logs go to the terminal and to a rotating file, `.data/logs/finsight.log`
(1 MB per file, 3 older files kept, git-ignored). The level comes from
`app.log_level` in `config.yaml`; use `DEBUG` to see cache hits, retrieval
scores and every provider call.

At the start of each browser session the app also logs its start-up checks, one line each
(`preflight check=yfinance status=ok ...`) under that session id, so
`python scripts/trace_logs.py <session id>` shows whether the setup was healthy. The lines hold
check names and fixed sentences only, never keys or paths.

When the market tools run through the [MCP server](mcp.md), the server writes its own log,
`.data/logs/mcp_server.log`, under the same ids; `python scripts/trace_logs.py <id>` merges the two.

Every line carries two ids:

- **Session id**: one per browser session, the same for every click and chat
  message that user makes. It is shown at the bottom of the sidebar.
- **Call id**: one per call, meaning each chat question and each page run.
  Every line logged while handling it, from any module, carries the same call
  id. Answers expose it as `QAResponse.call_id`.

```
time                    | level | session  | call     | logger              | message
2026-12-18 23:59:56,203 | INFO  | c5d0022c | c435bbea | src.agents.qa_agent | question received agent=finance_qa chars=29 ...
2026-12-18 23:59:58,797 | INFO  | c5d0022c | c435bbea | src.rag.retriever   | retrieve store=pinecone level=beginner hits=6 best=0.76 ...
2026-12-19 00:00:01,268 | INFO  | c5d0022c | c435bbea | src.core.llm        | llm complete model=gpt-4.1-mini duration_ms=2470 prompt_tokens=990 ...
2026-12-19 00:00:01,269 | INFO  | c5d0022c | c435bbea | src.agents.qa_agent | answered agent=finance_qa grounded=True sources=3 duration_ms=5066
```

Trace either id (the tool also reads the rotated log files and keeps
tracebacks with their lines):

```bash
python scripts/trace_logs.py c435bbea   # one question, end to end
python scripts/trace_logs.py c5d0022c   # everything in one user's session
grep -E "WARNING|ERROR" .data/logs/finsight.log   # what went wrong
```

### Capturing the ids when something fails

Users can copy the ids without any technical steps
(`src/web_app/components/support.py`):

- Every error message shows a copyable line: `session <id> · call <id>`.
- Every answer shows a small `Reference: session … · call …` caption.
- The sidebar has a **Support info** expander with the session id, the current
  page-run call id, the last answer's call id and the app version.
- Each page is wrapped in `guarded()`: an unexpected exception is logged with
  `log.exception` under the active ids, and the user sees a friendly message
  plus the reference line, never a traceback.

The ids are random and hold no user data, so they are safe to share.

Conventions for new code:

- Get a logger with `get_logger(__name__)`. Write short `event key=value` lines.
- **DEBUG** for detail (cache hits, scores); **INFO** for things that happened
  (question answered, provider used, profile created); **WARNING** when
  something failed but the app coped (provider down, stale data served, daily
  limit reached); **ERROR** / `log.exception` for failures the user saw.
- Wrap each user-facing operation in `call_context()` so its lines share a call
  id (`call_context(new=True)` for a separate call such as one chat question).
  The app sets the session id with `session_context()`.
- **Never log** API keys or URLs that contain them, profile names or goals, or
  full user questions (only lengths and ids; a short preview is DEBUG only).
  Tests check this.

## Observability: tracing agents with LangSmith

Logs say *that* something happened; a **trace** shows *how a question flowed*. With
[LangSmith](https://docs.smith.langchain.com/) on, each question becomes one trace: a tree of
steps with timings, token counts and errors. Code: `src/core/tracing.py`.

```
question                          one per chat question
├─ router                         who was chosen, confidence, fallback?
│  └─ llm.complete_structured     model, tokens, duration
├─ specialist (finance_qa)        grounded? sources, failed?
│  ├─ retrieve                    hits, best score, level, categories
│  │  └─ llm.embed
│  └─ llm.complete                tokens, model
├─ specialist (market)
│  ├─ llm.complete_with_tools     one per tool round
│  ├─ tool.get_stock_quote        ok / error reason, duration, result size
│  └─ llm.complete_with_tools
└─ synthesis                      llm or fallback (two specialists only)
```

Use it to find the slow step, see which route a question took, see a tool fail or a model call
retry, count tokens and cost per step, and compare a bad answer with a good one.

**Off unless you ask for it.** It runs only when `observability.enabled` is true in
`config.yaml` (it is) *and* `LANGSMITH_API_KEY` is in `.env`. Without a key nothing is sent or
imported. `observability.project` (default `finsight`) names the LangSmith project.

**Only metadata leaves the machine.** A trace never holds what a person typed or the model wrote:

| Sent | Never sent |
|---|---|
| Session id, call id, app version | Questions, answers, chat history |
| Step names, specialists, route, confidence | Retrieved passages, article text |
| Counts and lengths | Tool arguments and results (only argument *names*) |
| Model name, token counts | Profile name, goals, holdings, symbols |
| Retrieval scores, tool ok / error reason, durations | API keys, URLs, error messages |

This is enforced twice: call sites pass only counts and names, and a filter (`scrub`, installed
through the SDK's `hide_inputs`, `hide_outputs` and `hide_metadata`) drops content-like keys
(`question`, `answer`, `prompt`, `symbol`, `url`, ...) and any text over 64 characters. Errors
are recorded by type name only, because provider messages can echo the request.

**Tracing never breaks the app.** SDK calls are guarded; if LangSmith is down, one warning is
logged and the question is answered normally.

**Logs and traces match.** Each trace carries the session id and call id, so a call id from
Support info can be searched in LangSmith, and the log line `trace started run=<id>` shows the
run id for `python scripts/trace_logs.py <call id>`.

**LangGraph and tracing.** The graph's own spans (`guard`, `route`, `specialist`, `assemble`,
`finish`) join the same trace and go through the same filter, so they carry names, counts and
timings only. Two tests (`tests/test_graph.py`) send a question, an answer and a chat history
with marker text to a local stand-in for LangSmith and check that none of it arrives. If the
app's tracing is off but `LANGSMITH_TRACING` is set in the shell, the graph is run with tracing
disabled, because LangGraph would otherwise send its full state with the SDK's default client; a
test sets that variable and checks that nothing is sent.

To add a step, use `@traced("name", inputs=..., outputs=...)` or `with span("name") as sp:
sp.set(count=n)`, passing counts and names only.
