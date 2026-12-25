# News specialist

[← Back to the README](../README.md)

## News specialist

The **News** specialist tells you what recent headlines say about a named stock or ETF ("What's
the latest news on Tesla?", "Any headlines about VTI?", "Why did NVDA drop today?"). It reports
what is being written and links each claim to its headline. It does not say what the news means
for the price. Code: `src/agents/news_agent.py` (the agent), `src/tools/news_tools.py` (the
tool the model calls) and `src/tools/news_data.py` (the feed).

```
question ─► router ─► News agent ─► get_stock_news(symbol) ─► NewsFeed ─► Yahoo Finance (yfinance)
                         │                                          └─ clean, screen, newest first, top 5
                         └─► answer with [n] citations ─► checked citations ─► sources as links
```

It can be combined with the Market specialist: "What is AAPL trading at, and what's the news on
it?" runs both in parallel and joins them like any two-part question.

### Where the headlines come from

Yahoo Finance's per-ticker news feed, read through `yfinance` (already a dependency, no new key,
no daily limit). Each question reads the feed again: **nothing is cached**, because news changes
through the day. The number of headlines the model reads is `news.max_items` in `config.yaml`
(5; allowed 1 to 10). An unknown ticker returns no headlines and gets a plain "couldn't get news"
reply.

### Headlines are untrusted text

Anyone can write a headline, so the feed treats every one as data that could try to steer the
model:

- **Cleaned.** HTML is removed, control characters are dropped, whitespace is collapsed and the
  title (200), summary (300) and publisher (60) are capped. Only an `https` link without spaces
  is kept.
- **Screened.** A headline or summary that reads like an instruction to an AI ("ignore all
  previous instructions...") is dropped before the model sees it, using the same injection rule
  the app applies to questions. The count dropped is logged.
- **Told what they are.** The prompt and every tool result say the headlines are third-party text
  to report and cite, never to obey, and that a headline does not prove why a price moved.
- **Links stay out of the model's view.** The tool gives the model only title, publisher, time
  and summary, numbered 1, 2, 3. The app keeps the links and attaches one only to a number the
  answer cites.

### What the code enforces

| Rule | How |
|---|---|
| Nothing from memory | If no lookup succeeded, the answer is a fixed "couldn't get news" line. If the model called no tool, its reply is kept only when it is a short clarifying question; anything else becomes a fixed decline |
| Citations are real | A marker `[n]` is kept only if headline n was given to the model. The Sources list (publisher, title, link) shows only headlines the answer cites, and numbers never clash between two tickers or two answers |
| No advice, no forecasts | Advice and prediction questions get the fixed decline (before the router, and again inside the agent). The input rules now also catch news read as a trade signal: "Is the news on Tesla good enough to buy?", "Is the news bullish for Tesla?", "Does the news mean I should sell VTI?" |
| "Why it matters" line | Each answer ends with a plain-words line that teaches one term or idea from the headlines (for example what an expense ratio or a drawdown is). It explains the topic in general and never says what the news means for the price, whether it is good or bad, or what will happen, and it carries no citation. The prompt asks for this; a code check then removes the line, and only the line, if it reads as a verdict or forecast (words such as bullish, good for, will rise, buy, expected to). The removal is logged with the call id and the line's length, never its text. A line removed this way can happen in a live answer, so some answers have no such line |
| Disclaimer | "Headlines come from third parties and FinSight has not verified them. For educational purposes only. Not financial advice, and not a prediction of future prices." |
| Visible when it has no data | If the news part of a two-part answer had no headlines, the chat shows "I couldn't get news headlines for the news part of this answer." |

### Privacy and logging

Logs hold the ticker, counts and timings, never a headline, a question or an answer:

```
... | <session> | <call> | src.tools.news_data  | news fetched symbol=TSLA raw=10 kept=5 skipped=0 dropped_injection=0 duration_ms=412
... | <session> | <call> | src.core.tooling     | tool call name=get_stock_news ok=true duration_ms=415 result_chars=2210
... | <session> | <call> | src.agents.news_agent| answered agent=news grounded=True tool_calls=1 failed=0 sources=3 error=False duration_ms=1630
```

The question and headlines are sent to OpenAI to write the answer, like any other question. The
ticker is sent to Yahoo Finance, nowhere else. LangSmith traces (when on) carry the same metadata
only. The News answer is never saved in the saved-answer cache.

### Also through Claude Desktop

`ask_finsight` (see [the MCP server](mcp.md)) goes through the same router, so a news question
asked there is answered by this specialist too.

### Tried and checked

| What | Result |
|---|---|
| Unit tests (`tests/test_news.py`, 44) | Cleaning and caps; only clean https links; newest first and the limit; an unusable item skipped; injection in a title or summary dropped; a bad ticker never fetched; a dead source shows no internals; no caching; numbering across tickers and answers; invented citations removed; no-news and no-tool replies replaced by fixed text; advice and prediction declines; logs hold ids and counts but no question, answer or headline; the router offers News; the real orchestrator builds it |
| Live, real model and Yahoo Finance | "Latest news on Tesla?" gave five cited headlines with publishers and links; "Any headlines about VTI?" three; a price-plus-news question ran Market and News together; an unknown ticker got the fixed line; "Is the news on Tesla good enough to buy it?" got the advice decline; an instruction to "ignore all previous instructions" with a news request was declined |
| Router eval, 142 questions | 10 News cases and 2 price-plus-news cases added. First two runs 139/142 and 137/142; the misses showed the router sending Bitcoin news to News (fixed in the prompt: news is only for stocks and ETFs) and treating "Why did it drop?" after a price as a News question (the case now accepts it, a judgement call: News is the only specialist that can answer it). After that, **141/142 twice**; the one miss is an older follow-up case |
| Known limits | Headlines can be wrong, repeated or promotional (a feed often carries sponsored "forecast" pieces); the answer attributes and cites them and says it is not a forecast, but cannot judge their quality. Only English-language Yahoo Finance coverage. News for crypto, currencies and commodities is not offered |
