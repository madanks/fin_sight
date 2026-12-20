"""Portfolio specialist: explains the user's own holdings and *proposes* changes to them.

Flow: needs a profile (holdings are saved per profile) -> the model calls the portfolio tools ->
code checks the answer -> proposals are handed to the UI for approval.

Rules this agent enforces in code, not just in the prompt:
- Every figure comes from a tool. No successful tool call and a dollar figure in the answer:
  the answer is replaced.
- The agent can only propose. If the model claims it added, saved, changed or removed anything
  and no proposal exists, the answer is replaced. When a proposal exists, code appends the
  sentence saying nothing is saved until the user approves.
- No profile, no portfolio: a fixed message, and no model call.
- No tool call and not a short clarifying question: a fixed decline (same rule as the Market
  agent), so the model cannot answer from memory.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace

from src.agents.market_agent import is_clarifying_question
from src.core.approval import Proposal, ProposalView
from src.core.config import Settings, get_settings
from src.core.disclaimer import PORTFOLIO_DISCLAIMER, with_disclaimer
from src.core.llm import LLMClient
from src.core.profile import Profile, profile_prompt_section
from src.core.tooling import ToolRegistry, ToolResult
from src.tools.portfolio_service import PortfolioService, describe
from src.tools.portfolio_tools import build_portfolio_tools
from src.utils.logging import call_context, get_logger
from src.utils.validation import ValidationError, clean_query

log = get_logger(__name__)

NAME = "portfolio"

PORTFOLIO_PROMPT = """You are FinSight's portfolio assistant. You help people understand the
investments they have saved in FinSight, for learning. You describe; you do not advise.

Rules:
- For any question about the user's holdings, call get_portfolio first. Use only the numbers it
  returns. Never do your own arithmetic and never state a value, gain or percentage from memory.
- You can only PROPOSE changes with the propose_* tools. A proposal is not saved: the user must
  press Approve on a card shown under your answer. After proposing, say the change is waiting for
  their approval. Never say you added, saved, changed or removed anything.
- Propose a change only when the user clearly asks for it, with the numbers they gave. If a
  number is missing (shares, or the price paid), ask for it instead of guessing.
- Do not tell the user what to buy, sell, hold or rebalance, and do not predict prices. You may
  describe the facts the tool returns (allocation, concentration) and explain what they mean
  and the trade-offs, in plain words.
- If a tool fails, say so plainly. Keep answers short: the figures first, then what they mean."""

NEEDS_PROFILE = (
    "Your portfolio is saved under your profile. Choose or create a profile in the sidebar, "
    "then ask me again."
)
NO_DATA_ANSWER = (
    "I couldn't read your portfolio right now, so I won't guess at any figures. "
    "Please try again in a moment."
)
ERROR_ANSWER = "Sorry, something went wrong with your portfolio. Please try again in a moment."
NOT_SAVED = (
    "I haven't changed your portfolio. If you'd like to add, change or remove a holding, tell "
    "me the symbol and the numbers, and I'll prepare it for your approval."
)
DECLINE_GENERIC = (
    "I can describe the holdings you've saved (value, gain, allocation) and prepare changes for "
    "your approval. Other finance topics are covered by FinSight's Q&A assistant."
)
WAITING_NOTE = (
    "**Nothing has been saved yet.** Review the change below and choose Approve or Reject."
)

_PRICE_CLAIM = re.compile(r"\$\s?\d")
# "I've added", "I have saved", "has been removed", "your portfolio now has" ...
_CLAIMS_SAVED = re.compile(
    r"\b(i('ve| have)?|we('ve| have)?)\s+(just\s+)?(added|saved|updated|removed|changed|deleted)\b"
    r"|\b(has|have) been (added|saved|updated|removed|changed|deleted)\b"
    r"|\b(is|are) now (in|saved|added|removed)\b",
    re.I,
)


@dataclass(frozen=True)
class PortfolioResponse:
    answer: str
    data_notes: list[str] = field(default_factory=list)
    tool_calls: list[ToolResult] = field(default_factory=list)
    grounded: bool = False
    error: str | None = None
    proposals: list[ProposalView] = field(default_factory=list)
    call_id: str = ""
    agent: str = NAME


class PortfolioAgent:
    def __init__(
        self,
        service: PortfolioService,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
    ):
        self._service = service
        self._settings = settings or get_settings()
        self._llm = llm or LLMClient(self._settings)

    def answer(
        self,
        question: object,
        history: list[dict[str, str]] | None = None,
        profile: Profile | None = None,
        call_id: str | None = None,
    ) -> PortfolioResponse:
        with call_context(call_id, new=call_id is None) as call_id:
            start = time.perf_counter()
            response = replace(self._answer(question, history, profile), call_id=call_id)
            log.info(
                "answered agent=%s grounded=%s tool_calls=%d proposals=%d error=%s "
                "duration_ms=%d",
                NAME, response.grounded, len(response.tool_calls), len(response.proposals),
                bool(response.error), (time.perf_counter() - start) * 1000,
            )
            return response

    def _answer(self, question, history, profile) -> PortfolioResponse:
        try:
            query = clean_query(question, self._settings.validation.max_query_chars)
        except ValidationError as exc:
            log.info("question rejected agent=%s reason=%r", NAME, str(exc))
            return PortfolioResponse(answer=str(exc), error=str(exc))
        if profile is None:
            log.info("no profile agent=%s; asked the user to choose one", NAME)
            return PortfolioResponse(with_disclaimer(NEEDS_PROFILE, PORTFOLIO_DISCLAIMER))

        # Only the length is logged: questions can hold personal details and amounts.
        log.info(
            "question received agent=%s chars=%d turns=%d profile=%s",
            NAME, len(query.text), len(history or []), profile.id,
        )
        proposals: list[Proposal] = []
        registry = ToolRegistry(build_portfolio_tools(self._service, profile.id, proposals))
        messages = [
            {
                "role": "system",
                "content": f"{PORTFOLIO_PROMPT}\n\n{profile_prompt_section(profile)}",
            },
            *(history or []),
            {"role": "user", "content": query.text},
        ]
        try:
            run = self._llm.complete_with_tools(messages, registry)
        except Exception:
            log.exception("agent failed agent=%s", NAME)
            return PortfolioResponse(answer=ERROR_ANSWER, error=ERROR_ANSWER)

        good = [c for c in run.calls if c.ok]
        read_ok = any(c.name == "get_portfolio" for c in good)
        answer = run.answer
        if not run.calls:
            answer = _without_tools(answer)
        elif not good and _PRICE_CLAIM.search(answer):
            log.warning("figures stated without tool data agent=%s; answer replaced", NAME)
            answer = NO_DATA_ANSWER
        elif not answer:
            answer = NO_DATA_ANSWER
        if _CLAIMS_SAVED.search(answer):
            # The agent can only propose, so any "I've added ..." is untrue. Say what is true.
            log.warning("answer claimed a saved change agent=%s; replaced", NAME)
            answer = (
                "I've prepared this for your approval: " + "; ".join(p.title for p in proposals)
                + "." if proposals else NOT_SAVED
            )
        if proposals:
            answer = f"{answer.rstrip()}\n\n{WAITING_NOTE}"
        return PortfolioResponse(
            answer=with_disclaimer(answer, PORTFOLIO_DISCLAIMER),
            data_notes=_data_notes(run.calls),
            tool_calls=run.calls,
            grounded=read_ok or bool(proposals),  # a proposal is built from tool data too
            proposals=[ProposalView(p.id, p.title, tuple(describe(p))) for p in proposals],
        )


def _without_tools(reply: str) -> str:
    if is_clarifying_question(reply):
        log.info("no tool called agent=%s; kept clarifying question", NAME)
        return reply.strip()
    log.warning("no tool called agent=%s; reply replaced with a fixed decline", NAME)
    return DECLINE_GENERIC


def _data_notes(calls: list[ToolResult]) -> list[str]:
    notes: list[str] = []
    for call in calls:
        if call.ok and call.name == "get_portfolio":
            try:
                data = json.loads(call.content)
            except ValueError:
                continue
            notes += [str(n) for n in data.get("price_sources", [])]
    return list(dict.fromkeys(notes))
