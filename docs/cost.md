# Cost optimization

[← Back to the README](../README.md)

## Cost optimization

A question costs about a tenth of a cent (one specialist) to two tenths (two specialists) on
`gpt-4.1-mini`. The work here made cost visible, cut the waste that can be cut safely, and
recorded what was tried and rejected.

### Every approach, at a glance

**A. Avoid the model call**

| # | Approach | Saves |
|--:|---|---|
| 1 | **Guardrails run first, in plain code.** Card numbers, injections, "should I buy" and forecasts get a fixed reply before the router ([Guardrails](workflow.md#guardrails)) | Router, specialist and embedding calls for declined questions |
| 2 | **Clarify and out-of-scope come straight from the router**, with no specialist ([Orchestrator](workflow.md#orchestrator)) | The whole specialist step |
| 3 | **Nothing found means no model call**: a fixed "no information" reply ([Request flow](../README.md#request-flow-qa-example)) | The answer call |
| 4 | **Saved answers for repeats** of a knowledge-base question ([rules](#rules-that-keep-saved-answers-safe)) | Router, embedding and answer: 3.5 to 6.3 s and about $0.001 down to 0 |
| 5 | **Market data is cached first**: 30 minutes for quotes, 6 hours for history ([Rate limits](../README.md#rate-limits-and-caching)) | Provider calls and the Alpha Vantage budget |
| 6 | **The model never does maths**; totals, gains, projections and price changes are Python ([Tool calling](../README.md#tool-calling)) | Reasoning tokens, retries, wrong numbers |

**B. Make each call smaller**

| # | Approach | Saves |
|--:|---|---|
| 7 | **Shorter answers**: about 100 words per specialist, 150 combined (was 150 to 190) | Output tokens, which cost four times input: 0.9 s on one specialist, 1.8 s on two |
| 8 | **Limited retrieval**: top 6 section-sized passages above a 0.30 score, filtered by category and level ([Knowledge base](../README.md#knowledge-base)) | Input tokens |
| 9 | **Trimmed history**: 6 messages to specialists; 4, cut to 200 characters, to the router, which never sees the profile ([Router](workflow.md#router)) | Input tokens on long chats |
| 10 | **Capped tool output**: price history is summarised, any result is cut at 8,000 characters | Input tokens per tool round |
| 11 | **A short structured routing reply** of about 25 output tokens | Output tokens on every question |
| 12 | **Hard limits**: 1,200 output tokens, 4 tool rounds, retries only for temporary errors (at most 3) | Runaway loops |

**C. Make fewer calls**

| # | Approach | Saves |
|--:|---|---|
| 13 | **One specialist passes through unchanged**, with no polish call ([Orchestrator](workflow.md#orchestrator)) | One call on most questions |
| 14 | **Fan-out only for clearly two-part questions** (confidence 0.75 or more, at most 2 specialists), then one combining call ([Router](workflow.md#router)) | Extra specialist and rewrite calls |
| 15 | **Mistyped tickers cost nothing**: the budgeted backup is skipped | Alpha Vantage calls (25 a day) |
| 16 | **The Portfolio and Goals tabs use no model** and cached or free prices ([Portfolio tab](tabs/portfolio.md#portfolio-tab)) | A model call per dashboard view |

**D. Measure, then decide**

| # | Approach | Gives |
|--:|---|---|
| 17 | **Per-question usage meter** in the log, on the response and in Support info | One number for what an answer cost |
| 18 | **Tokens and model name on every LangSmith step** ([Observability](observability.md#observability-tracing-agents-with-langsmith)) | Cost per step |
| 19 | **`router.model` and `--router-model`** | A cheaper router can be scored without changing config |
| 20 | **Rejected after measuring**: `gpt-4o-mini` routing, `gpt-4.1-nano`, a shorter router prompt, fewer passages ([below](#tried-and-not-kept)) | Cost was not bought with correctness |
| 21 | **Timed before and after** each change, three runs per question | Claims that are numbers |

### Seeing the cost

Every model call reports its tokens to the question it belongs to (`src/core/usage.py`), and
worker threads share one tally.

- The log gets one line per question: `usage calls=3 input_tokens=1618 output_tokens=135
  embed_tokens=0 cost_usd=0.000863`.
- `Response.usage` holds it, and sidebar **Support info** shows the last answer's:
  `last answer usage: 1,618 in / 135 out tokens, about $0.0009`, or `saved answer, no model
  call, $0`.
- Prices are list prices in `config.yaml` (`pricing:`, dollars per million tokens). Dollars are
  an **estimate**: an unpriced model still counts tokens, and cached-input discounts are not
  applied.

### Where the tokens go

Measured on the real model, first ask, no cache:

| Question | Tokens in / out | About | Time |
|---|---|---:|---:|
| "What is an ETF?" (Finance Q&A) | 1,618 / 135 | $0.0009 | 3.5 s |
| Capital gains (Tax Education) | 1,701 / 185 | $0.0010 | 4.2 s |
| ETF and capital gains (two specialists) | 2,917 / 468 | $0.0019 | 6.3 s |
| Latest price of VTI (Market) | 2,063 / 104 | $0.0010 | 5.2 s |
| Monthly saving for a $20,000 goal (Goals) | 2,955 / 112 | $0.0014 | 4.0 s |

The router prompt is about 900 input tokens on every question, over half of a one-specialist
question's input. Output tokens cost four times as much as input.

### What was done

1. **Shorter answers:** about 100 words per specialist and 150 combined.
2. **Saved answers for repeats** (`src/core/answer_cache.py`, `cache.answers` in `config.yaml`):
   no router, embedding or answer call, so 0 tokens and about 0.0 s. The five questions above
   cost $0.0061 once and $0.0024 asked again, because only the price and goal questions pay again.
3. **A router model setting** (`router.model`, default off), so a cheaper router could be measured.

### Rules that keep saved answers safe

- **Only Finance Q&A and Tax Education answers are saved** (including the two combined).
  Prices, portfolios and goals are never saved or served.
- **Only the first message of a chat** is saved or served; a follow-up depends on the conversation.
- **The key is a hash** of the question (case, spacing and end punctuation ignored), the reader's
  level, risk and goals, the model, the prompts, each specialist's categories and a fingerprint
  of the knowledge-base files. The profile **name** is not part of it. Edit an article, prompt or
  category and old answers stop matching.
- **Only grounded, clean answers are saved**: not declined, clarifying, failed or "ungrounded".
- **Guardrails still run first**, and a saved answer passes the output check again.
- **Nothing private is stored.** `.data/answer_cache.db` (git-ignored) holds the hash and the
  answer text and sources, never the question or the name. Entries expire after 24 hours; the
  table is capped at 500 rows.
- **A cache problem is a miss, not an error.**

### Tried and not kept

| Idea | Result | Decision |
|---|---|---|
| `gpt-4.1-nano` for routing | Not available to this account. The first run's 35% was the router's fallback after failed calls, so it says nothing about the model | Not measured |
| `gpt-4o-mini` for routing | Router eval **116/125 (93%)** against 125/125. It would save about $0.00025 a question but sends nine questions to the wrong place | Rejected: correctness before cost |
| Shorter router prompt | Not tried: tuned over eight eval rounds, and the saving is about $0.0001 a question | Left as it is |
| Fewer retrieved passages (`top_k` 6 to 4) | Not tried: risks missing the right section and its citation | Left as it is |

### Did it change accuracy or speed? (checked)

**1. Router eval.** After the cost work, three full runs on the 125-case set gave 123, 123 and
124 (the 124 on a clean copy of the code from before the tracing and cost work, same day). The
misses moved between runs, and the two cases from the first run passed 7 of 8 repeats. The
router code only gained a tracing wrapper and a `model=None` argument, so this is run-to-run
noise, not a regression; read the router as about 98 to 99%.

**2. Old against new answer length.** The same 15 knowledge-base questions, each asked twice
with the old and the new prompts (saved answers off, same model). The key points each answer
should contain were written down before any output was seen, so coverage is a rough score, not
a quality grade.

| | Old prompts | New prompts |
|---|---:|---:|
| Key points covered (14 questions that worked in both) | 73 / 78 | 73 / 78 |
| Average words | 138 | 103 |
| Average time per answer | 4.5 s | 3.9 s |
| Average cost per answer | $0.0011 | $0.0010 |
| Two-specialist answers: words / time | 207 / 10.0 s | 153 / 7.7 s |
| Combined answers that fell back to labelled sections | 1 of 6 | 0 of 6 |

- **No key points were lost**, and citations stayed (3.5 marks per answer before, 3.2 after).
- **Two old-prompt answers were blocked** by the output rule on "What is a bond and how are
  dividends taxed?"; the new prompts answered it both times. Two runs each is a hint, not a
  measurement.
- **Combined answers improved:** the old combining prompt once gave a 417-word answer that fell
  back to labelled sections; the new one gave 159 words.
- **A pre-existing gap was found and fixed.** "What is a 529 plan?" said "I don't have
  information" under both versions: the 529 article is filed under `taxes`, which only Tax
  Education can search, but the router sent definitions to Finance Q&A. HSAs, cost basis and
  education or health savings accounts had the same problem. The router's descriptions now name
  each tax topic (router eval run 9), and `tests/test_router_coverage.py` fails if a tax article
  is added without being named. A related retrieval gap (Roth) is under
  [Known gaps](evaluation.md#known-gaps).
- **Limits:** 30 answers per prompt, a pattern checklist by the same author, one model.

### Not measured

- The real bill: dollars come from list prices, and the provider's usage page is the truth.
- The saved-answer hit rate with real users.
