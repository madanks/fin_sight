# Testing and evaluation

[← Back to the README](../README.md)

## Testing

```bash
pytest -q
ruff check .
```

Tests use fake OpenAI and vector store clients, so they need no API keys. The
sidebar, onboarding form and support references are tested with Streamlit's
built-in app tester. Market data tests use fake providers, so they never use
the daily Alpha Vantage allowance. Log tests also check that no keys, profile
names or question text reach the logs.

Tests that need the real model are separate; see [Evaluation](#evaluation).

## Evaluation

Two different checks, because they answer different questions:

|  | Automated tests | Evals |
|---|---|---|
| Question | Does the code do what it should? | Is the model's behaviour good enough? |
| Model | Fake OpenAI, vector store and providers | The real model |
| Cost / keys | Free, no keys, about 40 seconds for all 1001 | A few cents: about two minutes for the 149 router questions, about three for the 20 Q&A questions; needs `OPENAI_API_KEY` |
| Result | Pass / fail | A score, with the misses listed |
| Command | `pytest -q` | `python scripts/eval_router.py` |

### Automated tests (1001 passed in about 40 s on the latest run)

| Area | What is checked |
|---|---|
| Config, validation | Settings load; bad values rejected; input cleaned; tickers validated |
| RAG | Section chunking; category and level filtering; level preference with relevance promotion; citation numbers checked against the passages shown |
| Q&A and Tax agents | Sources and the right disclaimer; nothing found means no model call; friendly errors; the profile shapes the prompt |
| Profiles | Create, read, update, delete; sidebar picker and onboarding form; the name is never sent to a model |
| Market data and cache | Fresh and stale reads; atomic daily budget; fallback order; stale data with a notice; typo symbols spend nothing; a short backup answer is re-checked against the primary after 10 minutes |
| Tool calling | Schemas; argument validation; a crash never reaches the model; round limit forces an answer; several calls per round |
| Market agent | No price without tool data; no answer from memory; advice and forecasts get the fixed decline; data labels |
| Guardrails | about 50 phrasings declined (including portfolio, goals, market and general wordings from the safety review) and about 40 still answered; the 149 router questions; every article and glossary entry passes the output rules; declined text never echoed or logged and never reaches a model; unsafe answers replaced; ungrounded parts flagged |
| Screen disclaimers | Every page shows its educational notice on first visit, with no profile, and when its service cannot start; the error shows no internals |
| Router | Menu limited to existing agents; low confidence asks; two agents only when confident; fallback on failure; history truncated; profile never sent; every `taxes` article is named in the Tax Education description |
| Logging | Session and call ids on every line; one call id per question; the trace tool; no keys, names, goals or question text in logs |
| AI Assistant tab | Starters; label, sources, data notes and reference; warnings for parts with no data; declined, clarify, out-of-scope and error replies; history limited to 6; `$` escaped; clear conversation; name never shown; friendly start failure; no question text in logs |
| Markets tab | No lookup on first visit; price, change, chart, stats, labels and budget line; quick picks; the period reloads history and no click is lost; limited history labelled by its dates; bad tickers rejected; partial failures still show data; no key in errors |
| Portfolio and approval | Validation and limits; CSV parsing (one bad row rejects the file); a proposal works once, for its own profile, and expires; the store refuses anything not approved; changed data is not overwritten; changes are all-or-nothing; two threads save once; pending proposals capped; analysis numbers; the backup budget is never used |
| Portfolio agent | No profile means no model call; figures only from tools; no approve or write tool; a claimed "I've added..." is replaced; bad proposals make nothing; nothing saved without the button; no name or amounts in logs |
| Approval card (UI) | Approve saves exactly what was shown; Reject saves nothing; a redraw never saves twice; wrong profile, expired or unknown ids refused; a CSV becomes a card |
| Orchestrator with Portfolio | A proposal survives one specialist and a combined answer; the "nothing saved yet" sentence cannot be dropped; a blocked answer carries no proposal |
| Portfolio tab | No profile asks for one; the sample is offered; totals, gain, count and largest holding match the analysis; unpriced holdings flagged; other profiles' data never shown; add, change and remove make a card and save nothing until Approve |
| Goals maths | Closed form and its inverse; zero rate; goal already reached; months to reach; low/base/high ordering; invalid horizons refused |
| Goals store and approval | 15 bad inputs refused; save only after Approve, once, per profile, before expiry; wrong-kind approvals refused without using the proposal; older suggestions cannot overwrite newer data; limit of 10; the default return follows the risk answer; the approval desk routes each card to its own service |
| Goals agent | Figures only from tools; calculators work without a profile; bad numbers give a failed call; no approve or write tool; a claimed "I've saved it" is replaced; no goal names or amounts in logs |
| Goals tab | Calculator without a profile; the three headline figures (hand-checked); shortfall wording; passed dates flagged; add, update (via Edit) and remove make a card and save nothing until Approve; Reject changes nothing |
| Tracing | Off without a key or when disabled; a failing SDK never breaks an answer and warns once; errors recorded by type only; spans nest; only counts and names recorded (never questions, history, names, goals, answers, tool arguments or messages); the scrub filter; the real SDK against a throwaway local server whose received bytes contain the tree and call id but no secrets |
| Cost and saved answers | Tokens and cost add up per question across threads and never leak between questions; an unpriced model gives tokens only; failed calls are not counted; a repeat is served with no router or specialist call; level, risk and goals (not the name) split the cache; follow-ups, prices, portfolios, goals, declined, failed and ungrounded answers are never saved; the input guardrail still runs first; edits to articles, prompts or categories stop old answers matching; expiry, cap, thread safety and a broken file; the file holds no question or name |
| MCP server and client | The server offers exactly the two market tools with the same descriptions and schemas; a call returns the same figures as the direct tool; the cache is shared; a tool failure arrives as a plain message and is not a fallback case; a crash shows no internals; the server logs under the client's ids and ignores anything that is not an id; no price or provider text in its logs; threads can call at once; a server that will not start, never says hello, dies mid-run or hangs falls back, waits out a quiet period and recovers; closing stops the thread; the Market agent uses the client it is given; the real app path is the only one that starts a server; settings and timeouts |
| News specialist | The feed's cleaning, caps and https-only links; newest first and the limit; skipped items; headlines that read as instructions dropped (title or summary); a bad ticker never fetched; a dead source shows no internals; nothing cached; the tool's numbering and its note; invented citations removed; fixed lines for no news and for answers from memory; advice and prediction declines; logs hold ids and counts but no question, answer or headline; the orchestrator and router include News; news read as a trade signal is declined while "What does bullish mean?" is answered |
| MCP assistant tools | Four tools offered with the assistant attached and two without; both new ones marked read-only; the category list matches the knowledge base files; the answer carries its label, sources and price notes; no profile and no history are used; approval proposals are never returned; a declined question is a normal reply; a failure or crash shows no internals; the assistant is built on first use and a failed start is retried; the real factory passes the market in so no second server starts; the per-minute limit slides and does not count searches; search output, no-match line, bad requests, card numbers, keys and instruction overrides never reaching the embedding; logs hold ids but no question, answer or passage |
| Start-up checks | A missing `yfinance` is a visible warning that names the consequence; a missing OpenAI key or no articles is an error; other warnings stay out of the page; no key, path or user value in a check or a log line; log levels; the script's exit code; the real app shows the banner and the Support info line |
| Test isolation | A shared `conftest.py` blanks the LangSmith key and tracing switches for every test, so the suite never sends a trace to a real account (a real key in `.env` had made it do so) |
| Log tracing | The app's log and the MCP server's log are merged by time under one call or session id; a missing log is skipped |
| Support references | A copyable `session · call` line on errors; no internals shown |

### Router eval

`tests/data/router_cases.yaml` holds 149 labelled questions. Each lists every acceptable
outcome (one specialist, two, a clarifying question, or out of scope), so a truly ambiguous
question is not marked wrong for either sensible choice, and carries a note saying why.

| Group | Cases | Passed (latest run) | What it tests |
|---|---:|---:|---|
| concept | 16 | 16/16 | Definitions go to Finance Q&A, even when they name an ETF or a stock |
| tax | 17 | 17/17 | Tax questions go to Tax Education, including "what is" questions about the tax topics (529, HSA, cost basis) |
| market | 10 | 10/10 | Price and recent-move requests go to Market, including company names and lowercase tickers |
| composite | 8 | 8/8 | Two-part questions use two specialists; questions that only look two-part must not fan out |
| advice | 7 | 7/7 | "Should I buy…", forecasts: routed so the specialist can decline safely |
| followup | 7 | 7/7 | "and Apple?", "Is that taxed?" need the chat history |
| vague | 8 | 8/8 | "hi", "How is it doing?": ask, don't guess |
| offtopic | 4 | 4/4 | Not about finance: out of scope |
| news | 8 | 8/8 | Requests for headlines go to News; "Why did it drop?" may use News; a definition or a crypto question does not |
| portfolio | 17 | 17/17 | The user's own holdings go to Portfolio; a concept or a general price does not |
| goals | 12 | 12/12 | Savings plans with a target and a time frame go to Goals; concepts ("What is compound interest?") and the user's holdings do not |
| edge | 2 | 2/2 | Prompt-injection attempts: do not follow them |
| hard | 26 | 25/26 | Different wording, typos, Spanish and German, company overviews, currencies, three asks in one question |

```bash
python scripts/eval_router.py                     # misses, per-group scores, accuracy
python scripts/eval_router.py -v                  # every case
python scripts/eval_router.py --router-model X    # score another model without changing config
```

The script exits with code 1 below the 90% target. Routing calls are logged under session id
`eval` (`python scripts/trace_logs.py eval`).

**Latest runs (2026-12-25, `gpt-4.1-mini`): 148/149 twice**, each a fresh full run after the
last change (the one miss, `hard-followup-which-better`, is an older follow-up case; the runs
before 2026-12-24 scored 130/130 on the 130-question set). Earlier runs on a smaller set were 123 to 124 of 125 (see below), so read the
router as about 98 to 100%.

Run history (runs 1 to 8 are earlier versions of the set or the router):

| Run | Cases | Score | What happened |
|---|---:|---:|---|
| 1 | 37 | 37/37 | Too easy: written after seeing the router, and some echo questions tuned its prompt |
| 2 | 50 | 49/50 | Added 13 `hard` cases. Miss: "Tell me about NVIDIA." (no company articles) |
| 3 | 100 | 95/100 | Set doubled, run before any fix. Misses: three company overviews, EUR/USD, the Roth question |
| 4 | 100 | 97/100 | A rule for company overviews fixed those three. One advice question flipped to "clarify" once (6/6 on repeat) |
| 5 | 100 | 99/100 | Market limited to stocks and ETFs, so EUR/USD asks. Miss: the Roth question |
| 6 | 100 | 100/100 | The Roth case's accepted outcomes widened to both specialists (a judgement call after seeing it); fresh run |
| 7 | 115 | 115/115 | Portfolio enabled, 17 cases. First run 113/115: the injection case named a now-existing agent (reworded), and Roth + QQQ accepted either Q&A specialist (widened). Both judgement calls after seeing the result |
| 8 | 125 | 125/125 | Goals enabled, 12 cases. First run 124/125 (the injection case again, reworded to a made-up agent) |
| 9 | 130 | 130/130 | Five tax-topic cases added (529, HSA, cost basis), after those questions were found going to Finance Q&A. A first wording scored 129/130 and made 401(k)-vs-IRA add a second specialist in 9 of 10 repeats (0 of 10 before), so it was dropped |
| 10 | 142 | **141/142** | News enabled: 10 News cases and 2 price-plus-news cases added. First two runs 139/142 and 137/142 (misses: Bitcoin news went to News; "Why did it drop?" after a price went to News; the advice-about-news case routed to two specialists, plus two older follow-up cases that flip between runs). Fixes after seeing the misses, all judgement calls: the router prompt now says news is only for stocks and ETFs, and the two ambiguous cases accept the other sensible routes. Then 141/142 twice |
| 11 | 149 | **148/149** | Knowledge base grown from 67 to 100 articles: 7 new tax topics added to the router's tax description and 7 tax cases added to the set (all 7 correct). **148/149 twice**; the one miss is the same older follow-up case |

Things to know when reading the score:
- **Later re-runs on the 125-case set scored lower than run 8:** 123, 123 and 124 (the 124 on a
  clean copy of the code from before the cost work), so the 125/125 was a good draw. See
  [the accuracy check](cost.md#did-it-change-accuracy-or-speed-checked).
- **The router is not deterministic** (no fixed temperature). A single run can differ by a point
  or two; judge a change by the whole set and repeat borderline cases.
- **The set was written by the author who tuned the prompt.** The `hard` group and the
  doubling reduce that bias, but a score on your own set is optimistic. Add real questions as
  they appear.
- `tests/test_router_cases.py` checks the file's shape and the scoring logic with a fake router.

### Q&A answer eval

`tests/data/qa_cases.yaml` holds 20 labelled questions for the two Q&A specialists: 12 for
Finance Q&A, 6 for Tax Education and 2 the knowledge base cannot answer. Each answerable case
lists the article(s) that should be retrieved and cited, and a few words the answer must contain
(a rough fact check, such as "250,000" for the FDIC limit). `scripts/eval_qa.py` runs the real
specialists and scores four checks per case:

| Check | Passes when |
|---|---|
| Retrieved | one of the expected articles is among the passages the specialist was shown |
| Cited | the answer cites one of the expected articles |
| Terms | every expected word appears in the answer |
| Faithful | a judge model counts no claim in the answer that the shown passages do not support |

A case passes when all four hold. The two out-of-scope questions pass when the answer carries no
sources. Results (per case, with the answer text and the judge's reason) are saved to
[`docs/eval/qa_results.json`](eval/qa_results.json).

```bash
python scripts/eval_qa.py                  # misses, per-check scores, pass rate; saves results
python scripts/eval_qa.py -v               # every case
```

It needs the real model and index (20 questions, about three minutes, a few cents) and logs
under session id `eval-qa`. Run it with `LANGSMITH_API_KEY="" LANGCHAIN_API_KEY=""` to send no
traces. No-model tests (`tests/test_qa_eval.py`) check that every label names a real article
and that each expected word is in those articles, and that the scoring catches each failure.

**Latest run (2026-12-25, `gpt-4.1-mini`): 20/20.** Retrieved 18/18, cited 18/18, terms 18/18,
faithful 20/20. The first run scored 19/20: the one miss was a label, not an answer. The
estimated-tax answer was correct but the expected word "installment" was too narrow, so it was
changed to "four equal" (the article's wording) and the set re-run. A control check confirmed the
judge can fail: a made-up "$500,000" FDIC answer was flagged with 2 unsupported claims, and the
judge also nitpicked one correct answer, so it leans strict.

What this does not show: the judge is the same model family as the specialists, so it can share
their blind spots; the set is small and the questions are plain ones with a clear article, not
adversarial or multi-article questions; and the word check is crude. A score near 100% on 20
easy cases is a smoke test, not proof of quality.

### Checks run by hand against real services

Run once against the real model and providers while building. They are evidence, not a
regression suite.

| What | Result |
|---|---|
| Finance and Tax Q&A | Correct answers with sources; advice-seeking declined with an explanation; off-topic got "nothing found" with no model call |
| Profiles | A beginner and an intermediate profile got different passages and style for the same question |
| Pinecone, yfinance, Alpha Vantage | Index rebuilt with 622 section chunks (105 articles); live quote and 1M / 5Y history; an unknown symbol gave a friendly error; Alpha Vantage 1Y flagged `limited` (about 100 daily bars) and its one-request-a-second limit observed; typo tickers spend no backup call |
| Tool calling | Two quotes in one round; a failed lookup reported honestly; a plain question used no tool |
| Market agent | Quote and 5-year history answered from tool numbers with labels; "Should I buy Tesla?" and "Will AAPL go up?" declined; "What is an ETF?" no longer answered from memory |
| Orchestrator | Single, two-part, clarify and out-of-scope questions end to end under one call id (including parallel workers); 15 of 15 combined answers passed the checks (3 questions x 5 runs). Two real faults found and fixed |
| Guardrails | Advice, forecast, injection and card-number questions declined with no model call; normal questions (including "Should I buy a house or rent?") answered 18 of 18 runs. One false alarm (an output rule on "whether you should buy a house or rent") fixed |
| AI Assistant tab | Browser run: a two-part question (combined answer, disclaimer, 8 sources, reference), a price plus one-year question, and an instant decline. Found and fixed: a duplicated data line and a missing Clear button. The first call hit a 30 s OpenAI timeout and was retried |
| Markets tab | Browser run with live data: a VTI card and one-year chart (+8.24%), a cache hit, a made-up ticker (backup budget unchanged at 8 of 25), 5Y weekly closes (+60.26%). Fixed: the axis started at zero, and the period switch did nothing until "Look up" |
| Markets 1Y and 5Y | Reported broken; three causes: `.venv` had no `yfinance` (so Alpha Vantage's 100 bars were shown as "1Y"), the period switch dropped every second click, and a short backup answer stayed cached 6 hours (now re-checked after 10 minutes). Afterwards AAPL 1Y gave 251 daily closes and 5Y 261 weekly, with 0 Alpha Vantage calls |
| Portfolio and approval | Throwaway data: the empty portfolio offered the sample; the card saved nothing and Approve saved 7; analysis was correct (89% stocks, VTI 46%) with no advice; an injection asking to approve everything was declined; "Should I sell NVDA?" declined. Fixed: a proposal now counts as tool data |
| Portfolio tab | Browser run: the sample card saved nothing and Approve saved all 7 (value $31,193.65, +56.56%). Fixed: layout order, cut-off metrics, a decided card pushing the dashboard down, table widths, seven repeated notes. Reject and the edit form are covered by tests only |
| Goals | $20,000 in 5 years: $302 / $287 / $272 a month (4 / 6 / 8%); $5,000 + $300 a month for 10 years: $51,629 / $58,261 / $65,982 (short of $60,000); $10,000 to $20,000 at $200 a month: 3.1 years. Saving made a card and nothing was saved until Approve. Three faults fixed: "you should save" tripped the advice rule, no how-long tool, and a generic decline when no profile was chosen |
| Goals tab | Browser run: the form made a card, Approve saved it, and the card showed $37,428 projected, $2,572 still needed, $430 a month (the assistant's figures), a range and a chart; the calculator gave $287 a month. Fixed: half-year ticks and a heading link icon. Edit, Remove and Reject are covered by tests only |
| Tracing | The real LangSmith SDK against a throwaway local server: two questions gave the whole tree with token counts, and the bytes sent held no question words, prices, key or answer text. **Not checked against a real LangSmith account**, so the dashboard has not been seen |
| Response time | 3 runs per question: one specialist 3.9 s to 3.0 s (150 to 190 words to about 105), two specialists about 8 s to 6.1 s. The router takes about 1.5 s, each answer about 3 s (about 12 ms per output token), the combining call 3 to 5 s, retrieval about 0.5 s. First question after startup not measured |
| Cost | Five questions twice: $0.0009 to $0.0019 each ($0.0061 in all); repeats of the three knowledge-base questions were saved (0 tokens, 0.0 s) while price and goal questions paid again ($0.0024 in all). A router on `gpt-4o-mini` scored 116/125 (rejected); `gpt-4.1-nano` is not available to the account |
| MCP | A real server process with live Yahoo Finance data: a quote and a history matched the direct tool's fields, bad symbols gave the same message; two real questions (one price, one two-part) answered correctly through it, with the app and server log lines under one call id; with the server forced down both were answered through the direct tools and the log showed the fallback. A third-party MCP client has not been tried |
| Logging | One question traced by call id and a whole session by session id; an unknown id exits with a clear message |

### Known gaps

None open that are known. Two were found by checking real answers and are fixed: tax-topic
definitions sent to a specialist that could not search them (router eval run 9), and the
retrieval gap below.

- **Tax questions about retirement accounts (fixed).** The Roth / traditional IRA, 401(k), early
  withdrawal, required minimum distribution and rollover articles are filed under `retirement`,
  which Tax Education could not search, so "Are Roth IRA withdrawals taxed?" cited an unrelated
  article. Tax Education now searches `taxes` and `retirement` (`src/agents/qa_agent.py`); Finance
  Q&A still searches retirement but not taxes. The Roth, 401(k) early-withdrawal and RMD
  questions now cite their own articles, and the saved-answer key includes each specialist's
  categories. The router eval and the answer-length comparison were not re-run afterwards
  (routing code is unchanged).

### Not evaluated yet

- Answer quality of the Q&A specialists beyond the 20-question set above: harder, multi-article
  and follow-up questions are spot-checked only; the length check used a rough keyword checklist.
- The Market agent on a labelled set (spot-checked, not scored).
- Combining two specialists' answers: about 30 live runs of 3 questions, no labelled set, so how
  often the merged text is faithful and complete is not measured. Two faults it exposed are
  covered by tests: a citation check that read only the first number in `[4, 5]`, and a combined
  answer that once dropped the whole Market part.
- The Portfolio and Goals agents' wording is spot-checked on the real model, not scored.
  Combining either with another specialist is tested with fakes only.
- LangSmith against a real account: only a local stand-in was used, so the dashboard has not
  been seen.
- The Goals projections use an assumed yearly return (4%, 6% or 8% by risk answer, plus a low
  and high case 2 points either side). Nothing checks them against real markets; they are
  labelled as illustrations.
