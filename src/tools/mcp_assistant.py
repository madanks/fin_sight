"""The FinSight assistant as two MCP tools, for MCP clients such as Claude Desktop.

- ``ask_finsight(question)``: the whole assistant answers (router, Finance Q&A, Tax Education,
  Market, guardrails, citations) and returns its answer with the sources it cited.
- ``search_knowledge_base(query, category)``: the curated articles' best-matching passages, with
  title, section and link, for the caller to read and cite itself.

Safety rules, because an outside program is now asking the questions:

- **Education, never advice.** The questions go through the same guardrails as the app: advice,
  forecasts, prompt injections and card numbers get the same fixed reply, and the answer keeps
  its educational disclaimer.
- **Nothing can be saved.** There is no profile, so the Portfolio and Goals specialists can only
  say "choose a profile". Their proposals (the approval step) are never returned, and no tool
  here can approve, write or delete anything.
- **A spending limit.** ``ask_finsight`` calls the language model (about $0.001 to $0.002 a
  question), so it is limited to ``mcp.ask_per_minute`` questions a minute in this process; a
  looping client cannot run up a bill. Searching costs one embedding (a fraction of a cent) and
  is not limited.
- **Privacy.** Log lines hold ids, counts, the agents' names and timings, never the question,
  the answer or a passage. The search query is checked for card numbers, keys and instruction
  overrides before it is sent to the embedding model.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from src.core.config import Settings
from src.core.guardrails import check_input
from src.core.tooling import ToolError
from src.utils.logging import current_call_id, get_logger

log = get_logger(__name__)

# Every `category:` in the knowledge base. A test fails if an article uses another one.
CATEGORIES = (
    "budgeting_saving", "debt_credit", "investing_basics", "markets_economics",
    "planning_goals", "retirement", "risk_diversification", "taxes",
)
UNAVAILABLE = "FinSight could not answer right now. Try again later."
TOO_MANY = "Too many questions in the last minute. Wait a moment and ask again."
NOTE = "Educational content, not personal financial advice."
_BLOCKING_RULES = {"sensitive_data", "injection"}


class RateLimit:
    """At most ``max_calls`` in any ``window`` seconds (a sliding window)."""

    def __init__(self, max_calls: int, window: float = 60.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._max, self._window, self._clock = max_calls, window, clock
        self._times: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            now = self._clock()
            while self._times and now - self._times[0] >= self._window:
                self._times.popleft()
            if len(self._times) >= self._max:
                return False
            self._times.append(now)
            return True


class AssistantTools:
    """The two tools. The orchestrator and the retriever are built on first use, so the market
    tools start fast and keep working without an OpenAI key."""

    def __init__(
        self,
        settings: Settings,
        market: Any,
        orchestrator_factory: Callable[[], Any] | None = None,
        retriever_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._market = market
        self._orchestrator_factory = orchestrator_factory or self._build_orchestrator
        self._retriever_factory = retriever_factory or self._build_retriever
        self._orchestrator: Any = None
        self._retriever: Any = None
        self._lock = threading.Lock()
        self._limit = RateLimit(settings.mcp.ask_per_minute)

    # ---- lazy parts ----

    def _build_orchestrator(self) -> Any:
        from src.workflow.orchestrator import build_orchestrator

        # The market is passed in, so this orchestrator does not start another MCP server.
        # One-off questions from other programs: no chat state is saved for them.
        return build_orchestrator(self._settings, market=self._market, save_chat_state=False)

    def _build_retriever(self) -> Any:
        from src.rag.retriever import Retriever

        return Retriever(self._settings)

    def _get(self, name: str, factory: Callable[[], Any]) -> Any:
        with self._lock:
            if getattr(self, name) is None:
                try:
                    setattr(self, name, factory())
                except Exception:
                    log.exception("mcp assistant could not start part=%s", name.strip("_"))
                    raise ToolError(UNAVAILABLE) from None
            return getattr(self, name)

    # ---- tools ----

    def ask(self, question: str) -> str:
        if not self._limit.allow():
            log.warning("mcp ask refused reason=rate_limit")
            raise ToolError(TOO_MANY)
        orchestrator = self._get("_orchestrator", self._orchestrator_factory)
        started = time.perf_counter()
        response = orchestrator.answer(question, history=None, profile=None)
        log.info(
            "mcp ask answered answer_call=%s request_call=%s kind=%s agents=%s sources=%d "
            "duration_ms=%d", response.call_id, current_call_id(), response.kind,
            ",".join(response.agents) or "-", len(response.sources),
            int((time.perf_counter() - started) * 1000),
        )
        if response.kind == "error":
            raise ToolError(UNAVAILABLE)
        return format_response(response)

    def search(self, query: str, category: str | None = None) -> str:
        if category is not None and category not in CATEGORIES:
            raise ToolError("Unknown category. Use one of: " + ", ".join(CATEGORIES) + ".")
        text = query.strip() if isinstance(query, str) else ""
        if not text:
            raise ToolError("Give a search phrase, for example: how are dividends taxed.")
        if len(text) > self._settings.validation.max_query_chars:
            raise ToolError("That search phrase is too long.")
        verdict = check_input(text)
        if verdict is not None and verdict.rule in _BLOCKING_RULES:
            log.warning("mcp search declined rule=%s", verdict.rule)
            return verdict.message
        retriever = self._get("_retriever", self._retriever_factory)
        started = time.perf_counter()
        retrieval = retriever.retrieve(text, categories=category)
        log.info("mcp search hits=%d category=%s duration_ms=%d", len(retrieval.hits),
                 category or "all", int((time.perf_counter() - started) * 1000))
        return format_passages(retrieval)


def format_response(response: Any) -> str:
    """The answer, who gave it, and the sources it cited; never the approval proposals."""
    parts = []
    if response.labels:
        parts.append("Answered by " + " + ".join(response.labels))
    parts.append(response.answer.strip())
    if response.sources:
        parts.append("Sources:\n" + "\n".join(
            f"[{s.number}] {s.label}" + (f" ({s.url})" if s.url else "") for s in response.sources
        ))
    notes = list(dict.fromkeys(response.data_notes))
    if notes:
        parts.append("Price data:\n" + "\n".join(f"- {n}" for n in notes))
    if any(w.startswith("ungrounded") for w in response.warnings):
        parts.append("Note: part of this answer had no data behind it.")
    return "\n\n".join(parts)


def format_passages(retrieval: Any) -> str:
    """Best-matching passages as readable text, or a plain line when nothing matched."""
    if not retrieval.hits:
        return "No matching passages in the FinSight knowledge base."
    blocks = []
    for number, hit in enumerate(retrieval.hits, 1):
        c = hit.chunk
        head = f"[{number}] {c.title}" + (f" - {c.section}" if c.section else "")
        meta = f"level: {c.level} | category: {c.category} | match: {hit.score:.2f}"
        blocks.append(f"{head}\n{meta}\nSource: {c.source_url}\n\n{c.text.strip()}")
    return "\n\n---\n\n".join(blocks) + f"\n\n{NOTE}"
