"""Market specialist: explains prices and price moves using live market tools.

Flow: validate the question -> let the model call the market tools (quote, price
history) -> check the answer -> add a data label and the disclaimer.

Rules this agent enforces in code, not just in the prompt:
- Every figure must come from a tool. If no tool call succeeded, an answer that states
  a dollar figure is replaced with a safe message (the model may not quote prices from
  memory).
- The data source and age of every successful lookup is returned in ``data_notes``, so
  the UI can always show "Yahoo Finance · as of 14:02 UTC · live", with any warning.
- If the model answers without calling any tool, the reply is kept only when it is a short
  clarifying question (for example "Which ticker do you mean?"). Anything else is replaced
  with a fixed decline (advice and prediction questions always get theirs), so the model
  can never answer from memory (definitions, opinions, forecasts) by not calling a tool.
- No buy/sell advice and no predictions (prompt rule; the disclaimer says so too).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace

from src.core.config import Settings, get_settings
from src.core.disclaimer import MARKET_DISCLAIMER, with_disclaimer
from src.core.llm import LLMClient
from src.core.profile import Profile, profile_prompt_section
from src.core.tooling import ToolRegistry, ToolResult
from src.tools.market_data import MarketData, build_market_data
from src.tools.market_tools import build_market_tools
from src.utils.logging import call_context, get_logger
from src.utils.validation import ValidationError, clean_query

log = get_logger(__name__)

NAME = "market"

MARKET_PROMPT = """You are FinSight's market assistant. You explain what prices and price
moves are, using market data tools, for people who are learning to invest.

Rules:
- Use the tools for every price, change or past move. Never state a price or a percentage
  from memory. If a tool fails, say plainly that you couldn't get the data and do not guess.
- Use only the numbers the tools return. Do not do your own arithmetic on them; the tools
  already give changes, percentages, highs and lows.
- Always say how fresh the data is (the data_as_of value). If a result has a warning or a
  notice, mention it in plain words.
- Explain what the numbers mean in plain language and define jargon briefly.
- Never tell the user to buy, sell or hold anything, never say a price is cheap, expensive
  or "a good entry", and never predict where a price is going. Past moves do not show
  future results; say so when you discuss a move.
- If the user asks about a company or fund but gives no clear ticker, ask which ticker
  they mean. If they ask something that is not about prices, say you only cover prices
  and price moves.
- Keep answers short: one or two sentences with the figures, then a line on what it means."""

NO_DATA_ANSWER = (
    "I couldn't get market data for that right now, so I won't guess at a price. "
    "Check the ticker symbol, or try again in a bit."
)
ERROR_ANSWER = "Sorry, something went wrong while looking that up. Please try again in a moment."

# Fixed replies for a turn where no tool was called and the model did not just ask a question.
DECLINE_ADVICE = (
    "I can't tell you whether to buy, sell or hold anything. I can show you a stock or ETF's "
    "latest price and how it has moved, which may help you think it through. "
    "Give me a ticker and I'll look it up."
)
DECLINE_PREDICTION = (
    "I can't predict where a price will go, and past moves don't show future results. "
    "I can show you the latest price and how it has moved over time. "
    "Give me a ticker and I'll look it up."
)
DECLINE_GENERIC = (
    "I only cover stock and ETF prices and how they have moved. Other finance topics are "
    "covered by FinSight's Q&A assistant. Give me a ticker and I'll look up its latest price."
)

MAX_QUESTION_CHARS = 250
_ADVICE_WORDS = re.compile(
    r"\b(should i|buy|sell|hold|worth buying|good (buy|investment)|invest in)\b", re.I
)
_PREDICTION_WORDS = re.compile(
    r"\b(will|going to|predict|forecast|tomorrow|next (week|month|year)|go (up|down))\b", re.I
)

# A dollar figure such as "$337.76" or "$ 1,200".
_PRICE_CLAIM = re.compile(r"\$\s?\d")


@dataclass(frozen=True)
class MarketResponse:
    answer: str
    data_notes: list[str] = field(default_factory=list)  # source and age of each lookup
    tool_calls: list[ToolResult] = field(default_factory=list)
    grounded: bool = False  # True when at least one tool call succeeded
    error: str | None = None  # user-safe message for invalid input or a failure
    agent: str = NAME
    call_id: str = ""  # id of this call in the logs


class MarketAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        market: MarketData | None = None,
        registry: ToolRegistry | None = None,
    ):
        self._settings = settings or get_settings()
        self._llm = llm or LLMClient(self._settings)
        if registry is None:
            registry = ToolRegistry(
                build_market_tools(market or build_market_data(self._settings))
            )
        self._registry = registry

    def answer(
        self,
        question: object,
        history: list[dict[str, str]] | None = None,
        profile: Profile | None = None,
        call_id: str | None = None,
    ) -> MarketResponse:
        """Answer a market question.

        Every question is its own call with a new call id, unless an orchestrator passes
        its own so that a routed question traces as one call.
        """
        with call_context(call_id, new=call_id is None) as call_id:
            start = time.perf_counter()
            response = replace(self._answer(question, history, profile), call_id=call_id)
            log.info(
                "answered agent=%s grounded=%s tool_calls=%d failed=%d error=%s duration_ms=%d",
                NAME, response.grounded, len(response.tool_calls),
                sum(not c.ok for c in response.tool_calls), bool(response.error),
                (time.perf_counter() - start) * 1000,
            )
            return response

    def _answer(
        self,
        question: object,
        history: list[dict[str, str]] | None,
        profile: Profile | None,
    ) -> MarketResponse:
        try:
            query = clean_query(question, self._settings.validation.max_query_chars)
        except ValidationError as exc:
            log.info("question rejected agent=%s reason=%r", NAME, str(exc))
            return MarketResponse(answer=str(exc), error=str(exc))

        # Only the length is logged at INFO: questions can contain personal details.
        log.info(
            "question received agent=%s chars=%d turns=%d profile=%s",
            NAME, len(query.text), len(history or []), profile.id if profile else "none",
        )
        log.debug("question preview agent=%s text=%r", NAME, query.text[:80])

        system = MARKET_PROMPT
        if profile is not None:
            system = f"{system}\n\n{profile_prompt_section(profile)}"
        messages = [
            {"role": "system", "content": system},
            *(history or []),
            {"role": "user", "content": query.text},
        ]
        try:
            run = self._llm.complete_with_tools(messages, self._registry)
        except Exception:
            log.exception("agent failed agent=%s", NAME)
            return MarketResponse(answer=ERROR_ANSWER, error=ERROR_ANSWER)

        good = [c for c in run.calls if c.ok]
        answer = run.answer
        if not run.calls:
            answer = _without_tools(query.text, answer)
        elif not good and _PRICE_CLAIM.search(answer):
            log.warning("price stated without tool data agent=%s; answer replaced", NAME)
            answer = NO_DATA_ANSWER
        elif not answer:
            answer = NO_DATA_ANSWER
        return MarketResponse(
            answer=with_disclaimer(answer, MARKET_DISCLAIMER),
            data_notes=[note for call in good if (note := _data_note(call))],
            tool_calls=run.calls,
            grounded=bool(good),
        )


def is_clarifying_question(text: str) -> bool:
    """A short question with no figures in it (so it cannot carry an answer from memory)."""
    text = text.strip()
    return (
        0 < len(text) <= MAX_QUESTION_CHARS
        and text.endswith("?")
        and not re.search(r"[\d$%]", text)
    )


def _without_tools(question: str, reply: str) -> str:
    """The reply to use when the model called no tool: a clarifying question, or a decline.

    Advice and prediction questions always get the fixed decline, even if the model's reply
    looks like a question: "Tesla is a great buy, don't you think?" must not get through.
    """
    if _ADVICE_WORDS.search(question):
        kind, text = "advice", DECLINE_ADVICE
    elif _PREDICTION_WORDS.search(question):
        kind, text = "prediction", DECLINE_PREDICTION
    elif is_clarifying_question(reply):
        log.info("no tool called agent=%s; kept clarifying question", NAME)
        return reply.strip()
    else:
        kind, text = "generic", DECLINE_GENERIC
    log.warning(
        "no tool called agent=%s; reply replaced with a fixed decline kind=%s reply_chars=%d",
        NAME, kind, len(reply),
    )
    return text


def _data_note(call: ToolResult) -> str | None:
    """'AAPL · Yahoo Finance · as of 14:02 UTC · live' (plus any warning) for one lookup."""
    try:
        data = json.loads(call.content)
    except ValueError:
        return None
    if not isinstance(data, dict) or "data_as_of" not in data:
        return None
    parts = [data.get("symbol"), data.get("source"), data.get("data_as_of")]
    note = " · ".join(str(p) for p in parts if p)
    extra = " ".join(str(data[k]) for k in ("notice", "warning") if data.get(k))
    return f"{note}. {extra}" if extra else note
