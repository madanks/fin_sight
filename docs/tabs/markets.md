# Markets tab

[← Back to the README](../../README.md)

## Markets tab

Look up a stock or ETF without chatting (`src/web_app/pages/markets.py`). It calls
`MarketData` directly, so it shows the same numbers, data labels and warnings the
assistant would quote, and it shares the same cache and daily budget.

- **Ticker box** (Enter or "Look up"), **quick picks** (VTI, VOO, AAPL, MSFT,
  NVDA) and a **period** switch (1M, 6M, 1Y, 5Y) that reloads the chart at once.
  The last lookup and period are kept when you leave the tab and come back.
- **Latest price card** with the day's change, and a **price chart** whose axis
  fits the data (not forced to start at zero).
- **Period stats:** change over the period, high and low (with their dates), and
  how many daily or weekly closes the chart holds. These come from the same code
  the assistant's tools use, so the two never disagree.
- **Data labels** under the card and the chart: source, time, live or cached, and
  any notice (for example "Yahoo Finance was unavailable; used Alpha Vantage").
  Old data gets a warning. When the backup source answered and its history covers
  less than the period (it holds about 100 daily bars), the change is labelled
  "Change since <first date>", not "Change over 1Y", and the interval (daily or
  weekly) is read from the data.
- **Backup budget line:** "8 of 25 free calls used today", so the rate limit is
  visible. A mistyped ticker costs no backup call.
- **Failures:** a bad ticker or an unknown symbol gives one clear message; if only
  the quote or only the history fails, the other is still shown; an unexpected
  error shows a friendly message and no internals.
- The educational disclaimer is at the bottom.

The tab shows prices only. For what is being reported about a ticker, ask the assistant ("What's
the news on VTI?"): the [News specialist](../news.md) answers with cited headlines.

**Not built:** the watchlist that row 18 first listed. Saving a watchlist is saving
data, so it waited for the approval step (row 19). That step now exists, but the
watchlist itself has not been built.

## Market specialist

`MarketAgent` (`src/agents/market_agent.py`) answers price questions with the
two market tools. Its rules are enforced in code, not only in the prompt:

- **No prices from memory.** If no tool call succeeded and the answer states a
  dollar figure, the answer is replaced with "I couldn't get market data for
  that right now, so I won't guess at a price."
- **No answers from memory.** If the model calls no tool at all, its reply is
  kept only when it is a short clarifying question with no figures ("Which
  ticker do you mean?"). Anything else (a definition, an opinion, a forecast)
  is replaced with a fixed decline: one for buy/sell questions, one for
  predictions, one generic. Buy/sell and prediction questions always get their
  fixed decline, even if the model's reply is phrased as a question. The decline
  points to the Q&A assistant for other topics. The log records the kind and
  length, never the replaced text.
- **Data labels.** `MarketResponse.data_notes` lists the source and age of every
  successful lookup (`AAPL · Yahoo Finance · as of 14:02 UTC · live`, plus any
  fallback notice or out-of-date warning) so the UI always shows them.
- **No advice or predictions.** The prompt forbids buy/sell/hold, "cheap" or
  "expensive", and forecasts; the market disclaimer says the same. "Should I buy
  Tesla?" is declined with an offer to show the price instead.
- Uses the user's profile for depth and tone (the name is never sent), logs
  under its own call id per question, and returns a friendly error (with the
  call id) if anything fails.

## Market tools for the model

`src/tools/market_tools.py` wraps `MarketData` as two tools for the Market
specialist: `get_stock_quote(symbol)` and `get_price_history(symbol, period)`.

- The model reaches these tools through an [MCP server](../mcp.md) when it is running, and
  through the same functions in-process when it is not; the answer is the same either way.
- All arithmetic (change, percent change, high, low) is done in Python; history
  is sent as a summary, never as hundreds of bars.
- Every result carries `data_as_of`, the source name, any fallback `notice`, and
  a `warning` when the data is out of date or only partly covers the period.
- Bad tickers and market failures become `ToolError` messages the model can
  relay ("No market data found for ZZZZQ. Check that the symbol is correct.").
