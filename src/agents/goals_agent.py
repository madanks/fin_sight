"""Goals specialist: explains savings projections and *proposes* saved goals.

Flow: the model calls the goal tools (a what-if calculator, the saved goals, proposals) ->
code checks the answer -> proposals are handed to the UI for approval.

Rules this agent enforces in code, not just in the prompt:
- Every figure comes from a tool, and the maths is Python's. No successful tool call and a
  dollar figure in the answer: the answer is replaced.
- The agent can only propose. If the model claims it saved, updated or removed a goal, the
  text is replaced; when a proposal exists, code appends the sentence saying nothing is saved
  until the user approves.
- No tool call and not a short clarifying question: a fixed decline.
- Returns are assumptions. Every answer carries a data note with the rates used (low, base,
  high) and the goals disclaimer.
- Without a profile the calculator still works; saving and reading saved goals need a profile.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace

from src.agents.market_agent import is_clarifying_question
from src.agents.proposal_rules import CLAIMS_SAVED, PRICE_CLAIM, WAITING_NOTE
from src.core.approval import Proposal, ProposalView
from src.core.config import Settings, get_settings
from src.core.disclaimer import GOALS_DISCLAIMER, with_disclaimer
from src.core.llm import LLMClient
from src.core.profile import Profile, profile_prompt_section
from src.core.tooling import ToolRegistry, ToolResult
from src.tools.goal_service import GoalService, describe
from src.tools.goal_tools import build_goal_tools
from src.utils.logging import call_context, get_logger
from src.utils.validation import ValidationError, clean_query

log = get_logger(__name__)

NAME = "goals"

GOALS_PROMPT = """You are FinSight's savings-goals assistant. You help people understand what it
takes to reach a savings target, for learning. You explain; you do not advise.

Rules:
- For how much to save each month, or whether a plan reaches a target in a given time, call
  calculate_goal (it needs the number of years). For how long a plan takes, call
  calculate_time_to_goal (it needs a monthly amount). For the user's saved goals call get_goals.
  Use only the numbers the tools return. Never do your own arithmetic and never state a figure
  from memory.
- Returns are ASSUMPTIONS, not predictions. Say which yearly return the tool used (and that it
  came from the user's risk answer when they gave none), and give the low, base and high cases,
  not just one number. Never say the user "will" reach a goal; say what the projection shows.
- If the user did not give a time frame or a target, ask for it instead of guessing. If they
  gave no starting amount, use 0 and say so.
- You can only PROPOSE saving or removing a goal with the propose_* tools. A proposal is not
  saved: the user must press Approve on a card under your answer. Propose only when the user
  clearly asks to save, update or remove a goal. After proposing, say it is waiting for their
  approval and never say you saved anything.
- Write "you would need to save about $X a month" or "the projection shows", never
  "you should" or "you must": this is an illustration, not instructions.
- Do not tell the user what to invest in, which account to use or what return to expect, and do
  not predict markets. You may explain trade-offs in plain words (a longer time frame lowers
  the monthly amount; a higher assumed return lowers it too, with more risk).
- If a tool fails, say so plainly. Keep answers short: the numbers first, then what they mean."""

NO_PROFILE_NOTE = (
    "No profile is chosen, so only calculate_goal is available. If the user wants to save a goal "
    "or see saved goals, tell them to choose or create a profile in the sidebar first."
)
NO_DATA_ANSWER = (
    "I couldn't run the numbers right now, so I won't guess at any figures. "
    "Please try again in a moment."
)
ERROR_ANSWER = "Sorry, something went wrong with your goal. Please try again in a moment."
NOT_SAVED = (
    "I haven't changed your goals. If you'd like to save, update or remove one, tell me its "
    "name, the target amount and the time frame, and I'll prepare it for your approval."
)
DECLINE_GENERIC = (
    "I can work out how much to save toward a target, how long it takes, and prepare a goal for "
    "your approval. Other finance topics are covered by FinSight's Q&A assistant."
)
DECLINE_NO_PROFILE = (
    f"{DECLINE_GENERIC} To save a goal, first choose or create a profile in the sidebar."
)


@dataclass(frozen=True)
class GoalsResponse:
    answer: str
    data_notes: list[str] = field(default_factory=list)
    tool_calls: list[ToolResult] = field(default_factory=list)
    grounded: bool = False
    error: str | None = None
    proposals: list[ProposalView] = field(default_factory=list)
    call_id: str = ""
    agent: str = NAME


class GoalsAgent:
    def __init__(
        self,
        service: GoalService,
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
    ) -> GoalsResponse:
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

    def _answer(self, question, history, profile) -> GoalsResponse:
        try:
            query = clean_query(question, self._settings.validation.max_query_chars)
        except ValidationError as exc:
            log.info("question rejected agent=%s reason=%r", NAME, str(exc))
            return GoalsResponse(answer=str(exc), error=str(exc))

        # Only the length is logged: questions can hold personal details and amounts.
        log.info(
            "question received agent=%s chars=%d turns=%d profile=%s",
            NAME, len(query.text), len(history or []), profile.id if profile else "none",
        )
        proposals: list[Proposal] = []
        registry = ToolRegistry(build_goal_tools(self._service, profile, proposals))
        system = GOALS_PROMPT + (
            f"\n\n{profile_prompt_section(profile)}" if profile else f"\n\n{NO_PROFILE_NOTE}"
        )
        messages = [
            {"role": "system", "content": system},
            *(history or []),
            {"role": "user", "content": query.text},
        ]
        try:
            run = self._llm.complete_with_tools(messages, registry)
        except Exception:
            log.exception("agent failed agent=%s", NAME)
            return GoalsResponse(answer=ERROR_ANSWER, error=ERROR_ANSWER)

        good = [c for c in run.calls if c.ok]
        answer = run.answer
        if not run.calls:
            answer = _without_tools(answer, profile)
        elif not good and PRICE_CLAIM.search(answer):
            log.warning("figures stated without tool data agent=%s; answer replaced", NAME)
            answer = NO_DATA_ANSWER
        elif not answer:
            answer = NO_DATA_ANSWER
        if CLAIMS_SAVED.search(answer):
            # The agent can only propose, so any "I've saved ..." is untrue. Say what is true.
            log.warning("answer claimed a saved change agent=%s; replaced", NAME)
            answer = (
                "I've prepared this for your approval: " + "; ".join(p.title for p in proposals)
                + "." if proposals else NOT_SAVED
            )
        if proposals:
            answer = f"{answer.rstrip()}\n\n{WAITING_NOTE}"
        return GoalsResponse(
            answer=with_disclaimer(answer, GOALS_DISCLAIMER),
            data_notes=_data_notes(good),
            tool_calls=run.calls,
            grounded=bool(good),
            proposals=[ProposalView(p.id, p.title, tuple(describe(p))) for p in proposals],
        )


def _without_tools(reply: str, profile: Profile | None) -> str:
    if is_clarifying_question(reply):
        log.info("no tool called agent=%s; kept clarifying question", NAME)
        return reply.strip()
    log.warning("no tool called agent=%s; reply replaced with a fixed decline", NAME)
    return DECLINE_GENERIC if profile else DECLINE_NO_PROFILE


def _data_notes(calls: list[ToolResult]) -> list[str]:
    """The rates that were assumed, so the answer always shows them next to the figures."""
    notes: list[str] = []
    for call in calls:
        try:
            data = json.loads(call.content)
        except ValueError:
            continue
        if call.name in ("calculate_goal", "calculate_time_to_goal"):
            results = [data]
        elif call.name == "get_goals":
            results = data.get("goals", [])
        else:
            continue
        for result in results:
            rates = result.get("assumed_yearly_return_percent")
            if isinstance(rates, dict):
                notes.append(
                    f"Assumed yearly return: {rates['low']:g}% low, {rates['base']:g}% base, "
                    f"{rates['high']:g}% high (an illustration, not a forecast)"
                )
    return list(dict.fromkeys(notes))
