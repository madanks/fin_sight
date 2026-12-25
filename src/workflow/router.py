"""Router: decides which specialist(s) should handle a question.

The model picks from a short menu and reports how confident it is. Code then applies the
rules that must always hold, whatever the model said:
- only specialists that exist (are enabled) can be chosen, with no duplicates;
- low confidence means a clarifying question, not a guess;
- two specialists run only when the model is clearly confident the question has two parts;
- at most ``router.max_agents`` specialists per question;
- if the routing call itself fails, fall back to Finance Q&A (which answers from sources or
  says it has nothing), and say so in the log.

The router never sees the user's profile, and logs only lengths, agent names and timings.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from src.core.config import Settings, get_settings
from src.core.llm import LLMClient
from src.core.tracing import traced
from src.utils.logging import call_context, get_logger
from src.utils.validation import ValidationError, clean_query

log = get_logger(__name__)

AgentName = Literal["finance_qa", "tax_education", "market", "news", "portfolio", "goals"]

AGENT_DESCRIPTIONS: dict[str, str] = {
    "finance_qa": (
        "General finance education: what a concept, term or product is (ETF, bond, index "
        "fund, compound interest, diversification, risk), budgeting, saving, investing "
        "basics, retirement accounts, debt. It has no articles on 529 plans, HSAs, cost basis or "
        "any other tax topic listed under tax_education."
    ),
    "tax_education": (
        "How taxes work in general, and what these tax topics ARE (it holds the only articles on "
        "them): capital gains and losses, cost basis, how dividends are taxed, tax brackets and "
        "marginal rates, deductions vs credits, the standard deduction vs itemizing, the child "
        "tax credit and the earned income tax credit, paycheck withholding (Form W-4), estimated "
        "tax payments, payroll taxes (Social Security and Medicare), tax on interest income, "
        "tax-loss harvesting and the wash sale rule, 529 education savings plans and HSAs "
        "(health savings accounts)."
    ),
    "market": (
        "Live market data for stocks and ETFs only: the current price of a named stock or "
        "ETF, or how its price has moved over a period (1 month to 5 years). It does not cover "
        "currencies, exchange rates, crypto or commodities. It does not cover news."
    ),
    "news": (
        "Recent news headlines about a named stock or ETF: what is being reported about a "
        "company or fund lately, what is in the news, the latest on it. Not its price or price "
        "moves (that is market), and not company profiles."
    ),
    "portfolio": (
        "The user's OWN saved holdings: what their portfolio is worth, their gains, allocation "
        "and diversification, and adding, changing or removing one of their holdings or "
        "loading the sample portfolio. Not the price of a stock in general (that is market)."
    ),
    "goals": (
        "Savings goals and plans with a target amount and a time frame: how much to save each "
        "month, how long it takes to reach a target, whether a plan reaches it, and saving or "
        "removing a goal. Not a general explanation of saving or investing concepts."
    ),
}

DEFAULT_ENABLED = ("finance_qa", "tax_education", "market", "news", "portfolio", "goals")

DEFAULT_CLARIFY = (
    "Could you tell me a little more about what you'd like to know? For example a finance "
    "concept, how a tax works, or the price or recent news of a stock or ETF."
)
OUT_OF_SCOPE_MESSAGE = (
    "I can help with finance education: investing and saving concepts, how taxes work, and "
    "stock and ETF prices and news. That question looks like it's about something else."
)
MAX_CLARIFY_CHARS = 250
MAX_HISTORY_CHARS = 200


class RouteChoice(BaseModel):
    """What the model returns (a structured reply)."""

    agents: list[AgentName] = Field(
        description="Specialists that should answer, most relevant first. Empty if none fit."
    )
    confidence: float = Field(description="0 to 1: how sure you are about this routing.")
    clarifying_question: str | None = Field(
        description="One short question to ask the user if the request is too unclear, else null."
    )
    out_of_scope: bool = Field(
        description="True if the message is not about personal finance or investing at all."
    )


@dataclass(frozen=True)
class Route:
    kind: Literal["agents", "clarify", "out_of_scope"]
    agents: tuple[str, ...] = ()
    confidence: float = 0.0
    message: str | None = None  # the clarifying question or the out-of-scope notice
    fallback: bool = False  # True if the routing call failed and a default was used


def build_prompt(enabled: tuple[str, ...], max_agents: int) -> str:
    menu = "\n".join(f"- {name}: {AGENT_DESCRIPTIONS[name]}" for name in enabled)
    return f"""You route questions for FinSight, a finance education assistant. Choose which
specialist(s) should answer the user's latest message.

Specialists:
{menu}

Rules:
- Definitions and "what is / how does X work" questions about investing terms go to
  finance_qa, even when they mention a product like an ETF or a stock. Only a request for a
  current price or recent price move goes to market, and a request for news or headlines
  goes to news. The exception is a topic listed under
  tax_education (529 plans, HSAs, cost basis, brackets, and so on): a "what is" question about
  one of those goes to tax_education, because finance_qa has no articles on it.
- A question about taxes goes to tax_education. A general money question with a tax angle
  goes to the one that fits the main point.
- Pick two specialists only when the message clearly asks two different things that need
  different specialists (for example a definition AND a price). Never more than {max_agents}.
- Use the recent conversation to resolve follow-ups such as "and Microsoft?" or "why?".
- A message that refers to something unnamed ("it", "that one", "this stock") when the recent
  conversation does not say what it is must get a clarifying question, never a guess.
- Questions asking for advice ("should I buy...") or forecasts go to the specialist whose
  topic they name (market for a named ticker, otherwise finance_qa); they decline safely.
- Questions about what is being reported on a named stock or ETF ("what's the news on
  Tesla?", "any headlines about VTI?", "what's going on with Apple lately?") go to news. "Why
  did NVDA drop today?" goes to news, because the numbers alone do not say why; add market
  only when the message also asks for the price or the size of the move.
- A request to "tell me about" or explain what a company does, with no ask for its price,
  how its price has moved, or its news, is not covered by any specialist (no company profiles
  are available). Return no agents and ask whether they want
  its current price, how it has moved, its recent news, or a finance concept explained.
- Prices and news for currencies, exchange rates, crypto and commodities are not available.
  Return no agents and a clarifying question that says prices and news are available for
  stocks and ETFs.
- If the request is too vague to route (a bare greeting, "help", "tell me more" with no
  context), return no agents and one short clarifying question.
- If it is not about personal finance or investing at all, return no agents and set
  out_of_scope to true.
- confidence is 0 to 1. Use below 0.6 when you are really not sure."""


class Router:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        enabled: tuple[str, ...] = DEFAULT_ENABLED,
    ):
        unknown = set(enabled) - set(AGENT_DESCRIPTIONS)
        if unknown:
            raise ValueError(f"Unknown specialists: {sorted(unknown)}")
        if not enabled:
            raise ValueError("The router needs at least one specialist.")
        self._settings = settings or get_settings()
        self._llm = llm or LLMClient(self._settings)
        self._enabled = tuple(enabled)

    @traced(
        "router", "chain",
        inputs=lambda self, question, history=None: {
            "question_chars": len(question) if isinstance(question, str) else 0,
            "history_turns": len(history or []), "enabled": list(self._enabled),
        },
        outputs=lambda r: {
            "kind": r.kind, "agents": list(r.agents), "confidence": round(r.confidence, 2),
            "fallback": r.fallback,
        },
    )
    def route(self, question: object, history: list[dict[str, str]] | None = None) -> Route:
        """Decide who answers. Never raises: a failed routing call falls back to finance_qa."""
        with call_context():
            start = time.perf_counter()
            route = self._route(question, history)
            log.info(
                "routed kind=%s agents=%s confidence=%.2f fallback=%s duration_ms=%d",
                route.kind, ",".join(route.agents) or "-", route.confidence, route.fallback,
                (time.perf_counter() - start) * 1000,
            )
            return route

    def _route(self, question: object, history: list[dict[str, str]] | None) -> Route:
        cfg = self._settings.router
        try:
            query = clean_query(question, self._settings.validation.max_query_chars)
        except ValidationError as exc:
            log.info("question rejected for routing reason=%r", str(exc))
            return Route("clarify", message=str(exc))

        messages = [
            {"role": "system", "content": build_prompt(self._enabled, cfg.max_agents)},
            {"role": "user", "content": _user_message(query.text, history, cfg.history_turns)},
        ]
        try:
            choice = self._llm.complete_structured(messages, RouteChoice, model=cfg.model)
        except Exception:
            log.exception("router failed; falling back to finance_qa")
            return Route("agents", ("finance_qa",), 0.0, fallback=True)

        confidence = min(1.0, max(0.0, float(choice.confidence)))
        agents = list(dict.fromkeys(a for a in choice.agents if a in self._enabled))
        dropped = len(choice.agents) - len(agents)
        if dropped:
            log.warning("router chose unavailable or repeated agents dropped=%d", dropped)
        log.debug(
            "router raw agents=%s confidence=%.2f out_of_scope=%s",
            choice.agents, confidence, choice.out_of_scope,
        )

        if not agents:
            if choice.out_of_scope:
                return Route("out_of_scope", confidence=confidence, message=OUT_OF_SCOPE_MESSAGE)
            return Route("clarify", confidence=confidence, message=_clarify(choice))
        if confidence < cfg.min_confidence:
            return Route("clarify", confidence=confidence, message=_clarify(choice))

        agents = agents[: cfg.max_agents]
        if len(agents) > 1 and confidence < cfg.composite_confidence:
            log.info("not confident enough for two agents; using %s only", agents[0])
            agents = agents[:1]
        return Route("agents", tuple(agents), confidence)


def _clarify(choice: RouteChoice) -> str:
    """The model's clarifying question if it is a short question, else the default."""
    text = (choice.clarifying_question or "").strip()
    if text and text.endswith("?") and len(text) <= MAX_CLARIFY_CHARS:
        return text
    return DEFAULT_CLARIFY


def _user_message(question: str, history: list[dict[str, str]] | None, turns: int) -> str:
    recent = [m for m in (history or []) if m.get("content")][-turns:] if turns > 0 else []
    if not recent:
        return f"Latest message: {question}"
    lines = [f"{m['role']}: {m['content'][:MAX_HISTORY_CHARS]}" for m in recent]
    return "Recent conversation:\n" + "\n".join(lines) + f"\n\nLatest message: {question}"
