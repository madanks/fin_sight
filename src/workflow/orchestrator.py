"""Orchestrator: the one entry point that turns a question into a single response.

    question -> router -> one specialist, or two in parallel -> (combine) -> Response

The pipeline is a LangGraph graph (``src/workflow/graph.py``): this class owns the steps (the
``step_*`` methods), and the graph wires them, starts the specialists in parallel with ``Send``
and, if a checkpointer is given, saves each chat's state under its thread id.

- Every question gets ONE call id. The router, each specialist, their tools and the combining
  step all log under it, so ``scripts/trace_logs.py <id>`` shows the whole question.
- Clarifying questions and out-of-scope replies come straight from the router; no specialist
  runs and no extra model call is made.
- One specialist: its answer passes through untouched (no extra model call).
- Two specialists run in parallel as graph branches (each in a copy of the current logging
  context, so the ids carry over to the worker threads). Their answers are combined in ONE
  model call, then checked in code. If the combined text invents a figure or a citation, or
  the call fails, the answers are joined deterministically instead.
- If one of two specialists fails, the other's answer is returned with a note.
- Passage numbers are renumbered so two cited answers never share a [1].
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from langsmith import tracing_context

from src.agents.goals_agent import GoalsAgent
from src.agents.market_agent import MarketAgent
from src.agents.news_agent import NewsAgent
from src.agents.portfolio_agent import WAITING_NOTE, PortfolioAgent
from src.agents.qa_agent import FINANCE_PROMPT, FINANCE_QA, TAX_EDUCATION, TAX_PROMPT, QAAgent
from src.core import guardrails
from src.core.answer_cache import AnswerCache, knowledge_signature, make_key
from src.core.approval import ProposalRegistry, ProposalView
from src.core.config import Settings, get_settings
from src.core.disclaimer import (
    GOALS_DISCLAIMER,
    MARKET_DISCLAIMER,
    NEWS_DISCLAIMER,
    PORTFOLIO_DISCLAIMER,
    SHORT_DISCLAIMER,
    strip_disclaimers,
    with_disclaimer,
)
from src.core.goals import GoalStore
from src.core.llm import LLMClient
from src.core.portfolio import PortfolioStore
from src.core.profile import Profile, profile_prompt_section
from src.core.tracing import get_tracer, traced
from src.core.usage import Usage, usage_context
from src.rag.citations import check_citations, renumber_citations
from src.rag.retriever import Retriever, Source
from src.tools.goal_service import GoalService
from src.tools.market_data import build_market_data
from src.tools.mcp_client import McpMarketClient
from src.tools.portfolio_service import PortfolioService
from src.utils.logging import NO_ID, call_context, current_session_id, get_logger
from src.workflow.graph import build_checkpointer, build_graph
from src.workflow.router import Route, Router

log = get_logger(__name__)

ERROR_ANSWER = "Sorry, something went wrong while answering. Please try again in a moment."

COMBINE_PROMPT = """You combine two answers, written by different FinSight specialists, into
one answer to the user's question.

Rules:
- Use only what the two answers say. Add no facts, no numbers and no advice.
- Keep every number exactly as written, and keep citation markers like [1] attached to the
  claims they support. Never invent a marker.
- Keep wording about how fresh or delayed a price is.
- Write one flowing answer: no repeated introductions, and do not mention specialists or that
  answers were combined. Short paragraphs, one per topic, are fine.
- Be brief: about 150 words in total, never more than 200. Drop repeated background and keep
  each topic to its key points.
- Do not add disclaimers; they are added afterwards."""

def _digest(*texts: str) -> str:
    """A short fingerprint that is the same in every process (unlike ``hash``)."""
    return hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()[:16]


# Only these specialists answer from fixed knowledge, so only their answers may be saved.
CACHEABLE_AGENTS = frozenset({"finance_qa", "tax_education"})

# A dollar figure or a percentage: these must never appear in a combined answer unless an
# original answer already had them.
_FIGURE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s?%")


@dataclass(frozen=True)
class AgentAnswer:
    """One specialist's contribution, in a shape shared by every specialist."""

    agent: str
    label: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    data_notes: list[str] = field(default_factory=list)
    grounded: bool = False
    error: str | None = None
    duration_ms: int = 0
    proposals: tuple[ProposalView, ...] = ()  # changes waiting for the user's approval


@dataclass(frozen=True)
class Response:
    answer: str
    kind: str = "answer"  # answer | clarify | out_of_scope | declined | error
    agents: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()  # display names, for the agent label on each answer
    parts: tuple[AgentAnswer, ...] = ()  # each specialist's own answer
    sources: list[Source] = field(default_factory=list)  # only passages the answer cites
    data_notes: list[str] = field(default_factory=list)  # source and age of each price
    grounded: bool = False
    error: str | None = None
    synthesis: str | None = None  # "llm" or "fallback" when two answers were combined
    proposals: tuple[ProposalView, ...] = ()  # changes waiting for the user's approval
    rule: str | None = None  # the guardrail that fired when kind == "declined"
    warnings: tuple[str, ...] = ()  # e.g. "ungrounded:market": a part had no data behind it
    confidence: float = 0.0
    call_id: str = ""
    usage: Usage | None = None  # tokens and estimated cost of this question
    cached: bool = False  # True when this was a saved answer (no model call was made)


Runner = Callable[[str, "list[dict[str, str]] | None", "Profile | None", str], AgentAnswer]


@dataclass(frozen=True)
class Specialist:
    label: str
    disclaimer: str
    run: Runner


def qa_specialist(name: str, label: str, agent: QAAgent) -> Specialist:
    def run(question, history, profile, call_id):
        res = agent.answer(question, history, profile=profile, call_id=call_id)
        return AgentAnswer(
            name, label, res.answer, list(res.sources), [], res.grounded, res.error
        )

    return Specialist(label, agent.spec.disclaimer, run)


def market_specialist(agent: MarketAgent) -> Specialist:
    def run(question, history, profile, call_id):
        res = agent.answer(question, history, profile, call_id=call_id)
        return AgentAnswer(
            "market", "Market", res.answer, [], list(res.data_notes), res.grounded, res.error
        )

    return Specialist("Market", MARKET_DISCLAIMER, run)


def news_specialist(agent: NewsAgent) -> Specialist:
    def run(question, history, profile, call_id):
        res = agent.answer(question, history, profile, call_id=call_id)
        return AgentAnswer(
            "news", "News", res.answer, list(res.sources), list(res.data_notes), res.grounded,
            res.error,
        )

    return Specialist("News", NEWS_DISCLAIMER, run)


def goals_specialist(agent: GoalsAgent) -> Specialist:
    def run(question, history, profile, call_id):
        res = agent.answer(question, history, profile, call_id=call_id)
        return AgentAnswer(
            "goals", "Goals", res.answer, [], list(res.data_notes), res.grounded,
            res.error, proposals=tuple(res.proposals),
        )

    return Specialist("Goals", GOALS_DISCLAIMER, run)


def portfolio_specialist(agent: PortfolioAgent) -> Specialist:
    def run(question, history, profile, call_id):
        res = agent.answer(question, history, profile, call_id=call_id)
        return AgentAnswer(
            "portfolio", "Portfolio", res.answer, [], list(res.data_notes), res.grounded,
            res.error, proposals=tuple(res.proposals),
        )

    return Specialist("Portfolio", PORTFOLIO_DISCLAIMER, run)


class Orchestrator:
    def __init__(
        self,
        specialists: dict[str, Specialist],
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        router: Router | None = None,
        answer_cache: AnswerCache | None = None,
        checkpointer: Any = None,
    ):
        if not specialists:
            raise ValueError("The orchestrator needs at least one specialist.")
        self._settings = settings or get_settings()
        self._llm = llm or LLMClient(self._settings)
        self._specialists = specialists
        self._router = router or Router(self._settings, self._llm, enabled=tuple(specialists))
        self._cache = answer_cache
        self._graph = build_graph(self, checkpointer)
        self._checkpointed = checkpointer is not None
        self._cache_version = ""
        if answer_cache is not None:  # anything that can change an answer changes the key
            self._cache_version = "|".join([
                self._settings.llm.model, _digest(FINANCE_PROMPT, TAX_PROMPT, COMBINE_PROMPT),
                ",".join(FINANCE_QA.categories) + "/" + ",".join(TAX_EDUCATION.categories),
                knowledge_signature(self._settings.rag.knowledge_dir),
            ])

    def answer(
        self,
        question: object,
        history: list[dict[str, str]] | None = None,
        profile: Profile | None = None,
    ) -> Response:
        """Answer one question. Never raises; every question gets one new call id."""
        with call_context(new=True) as call_id, usage_context(self._settings.pricing) as meter:
            start = time.perf_counter()
            log.info(
                "question received chars=%d turns=%d profile=%s",
                len(question) if isinstance(question, str) else 0,
                len(history or []), profile.id if profile else "none",
            )
            try:
                response = self._answer(question, history, profile, call_id)
            except Exception:
                log.exception("orchestrator failed")
                response = Response(ERROR_ANSWER, kind="error", error=ERROR_ANSWER)
            self._remember(question, history, profile, response)
            response = replace(response, call_id=call_id, usage=meter.snapshot())
            u = response.usage
            log.info(
                "usage calls=%d input_tokens=%d output_tokens=%d embed_tokens=%d cost_usd=%s",
                u.calls, u.input_tokens, u.output_tokens, u.embed_tokens,
                "n/a" if u.cost_usd is None else f"{u.cost_usd:.6f}",
            )
            log.info(
                "answered kind=%s agents=%s grounded=%s sources=%d synthesis=%s error=%s "
                "rule=%s duration_ms=%d",
                response.kind, ",".join(response.agents) or "-", response.grounded,
                len(response.sources), response.synthesis or "-", bool(response.error),
                response.rule or "-", (time.perf_counter() - start) * 1000,
            )
            return response

    # ---- steps ----

    @staticmethod
    def step_finish(response: Response) -> Response:
        """Last checks on what is about to be shown: output rules, and per-part warnings."""
        if response.kind != "answer":
            return response
        blocked = guardrails.check_output(response.answer)
        if blocked is not None:
            log.warning("output replaced rule=%s", blocked.rule)
            return Response(
                blocked.message, kind="declined", rule=blocked.rule, agents=response.agents,
                labels=response.labels, confidence=response.confidence,
            )
        warnings = tuple(
            f"ungrounded:{p.agent}" for p in response.parts if not p.error and not p.grounded
        )
        if warnings:
            log.info("answer has ungrounded parts warnings=%s", ",".join(warnings))
            response = replace(response, warnings=warnings)
        return response

    @traced(
        "question", "chain",
        inputs=lambda self, question, history, profile, call_id: {
            "question_chars": len(question) if isinstance(question, str) else 0,
            "history_turns": len(history or []), "has_profile": profile is not None,
            "call_id": call_id,
        },
        outputs=lambda r: {
            "kind": r.kind, "agents": list(r.agents), "grounded": r.grounded,
            "sources": len(r.sources), "synthesis": r.synthesis or "none",
            "rule": r.rule or "none", "warnings": list(r.warnings),
            "proposals": len(r.proposals), "answer_chars": len(r.answer),
            "failed": bool(r.error),
        },
    )
    def _answer(self, question, history, profile, call_id) -> Response:
        """Run the question through the graph and return the finished response."""
        session = current_session_id()
        thread = call_id if session == NO_ID else session  # no session: a thread of its own
        config = {"configurable": {"thread_id": thread}} if self._checkpointed else None
        initial = {"question": question, "history": history, "profile": profile,
                   "call_id": call_id}
        if get_tracer().active:
            # LangGraph's spans join our own trace, which sends metadata only.
            state = self._graph.invoke(initial, config)
        else:
            # Tracing is off here, so LangGraph must not trace on its own either, even if the
            # environment asks for it: its default would send the full state.
            with tracing_context(enabled=False):
                state = self._graph.invoke(initial, config)
        return state["response"]

    # ---- the graph's steps ----

    def step_guard(self, question) -> Response | None:
        blocked = guardrails.check_input(question)
        if blocked is None:
            return None
        log.warning("input declined rule=%s", blocked.rule)
        return Response(blocked.message, kind="declined", rule=blocked.rule)

    def step_saved(self, question, history, profile) -> Response | None:
        return self._saved_answer(question, history, profile)

    def step_route(self, question, history) -> tuple[Response | None, Route | None, tuple]:
        """(a finished response if no specialist is needed, the route, the specialist names)."""
        route = self._router.route(question, history)
        if route.kind != "agents":
            return Response(route.message or "", kind=route.kind, confidence=route.confidence), \
                route, ()
        names = tuple(a for a in route.agents if a in self._specialists)
        if not names:  # the router only offers existing specialists, so this is a safety net
            log.warning("route named no available specialist agents=%s", route.agents)
            return Response(ERROR_ANSWER, kind="error", error=ERROR_ANSWER), route, ()
        return None, route, names

    def step_specialist(self, name, question, history, profile, call_id) -> AgentAnswer:
        return self._run_one(name, str(question), history, profile, call_id)

    def step_assemble(self, question, profile, route, names, parts) -> Response:
        usable = [p for p in parts if not p.error]
        if not usable:
            return Response(
                ERROR_ANSWER, kind="error", agents=names, parts=tuple(parts),
                error=parts[0].error or ERROR_ANSWER, confidence=route.confidence,
            )
        if len(parts) == 1:
            return self._single(parts[0], route)
        return self._combine(str(question), parts, usable, profile, route)

    # ---- saved answers (see src/core/answer_cache.py for the rules) ----

    def _cache_key(self, question, history, profile) -> str | None:
        if self._cache is None or history or not isinstance(question, str) or not question.strip():
            return None  # no cache, or a follow-up (its meaning depends on the chat so far)
        who = [profile.level, profile.risk, *sorted(profile.goals)] if profile else ["anonymous"]
        return make_key(question, who, self._cache_version)

    def _saved_answer(self, question, history, profile) -> Response | None:
        key = self._cache_key(question, history, profile)
        saved = self._cache.get(key) if key else None
        if saved is None:
            return None
        log.info("saved answer used agents=%s", ",".join(saved["agents"]))
        return Response(
            saved["answer"], agents=tuple(saved["agents"]), labels=tuple(saved["labels"]),
            sources=[Source(*s) for s in saved["sources"]], grounded=True,
            confidence=saved["confidence"], cached=True,
        )

    def _remember(self, question, history, profile, response: Response) -> None:
        """Save a finished, grounded answer from the knowledge-base specialists only."""
        key = self._cache_key(question, history, profile)
        if (
            key is None or response.cached or response.kind != "answer" or response.error
            or not response.grounded or response.warnings or response.proposals
            or not response.agents or not set(response.agents) <= CACHEABLE_AGENTS
        ):
            return
        self._cache.put(key, {
            "answer": response.answer, "agents": list(response.agents),
            "labels": list(response.labels), "confidence": response.confidence,
            "sources": [[s.title, s.url, s.section, s.number] for s in response.sources],
        })

    @traced(
        "specialist", "chain",
        inputs=lambda self, name, question, history, profile, call_id: {
            "agent": name, "question_chars": len(question), "history_turns": len(history or []),
        },
        outputs=lambda a: {
            "agent": a.agent, "grounded": a.grounded, "sources": len(a.sources),
            "failed": bool(a.error), "answer_chars": len(a.answer),
            "proposals": len(a.proposals), "duration_ms": a.duration_ms,
        },
    )
    def _run_one(self, name, question, history, profile, call_id) -> AgentAnswer:
        spec = self._specialists[name]
        start = time.perf_counter()
        try:
            result = spec.run(question, history, profile, call_id)
        except Exception:
            log.exception("specialist crashed agent=%s", name)
            result = AgentAnswer(name, spec.label, ERROR_ANSWER, error=ERROR_ANSWER)
        result = replace(result, duration_ms=int((time.perf_counter() - start) * 1000))
        log.info(
            "specialist done agent=%s ok=%s grounded=%s sources=%d duration_ms=%d",
            name, not result.error, result.grounded, len(result.sources), result.duration_ms,
        )
        return result

    @staticmethod
    def _single(part: AgentAnswer, route: Route) -> Response:
        return Response(
            part.answer, agents=(part.agent,), labels=(part.label,), parts=(part,),
            sources=part.sources, data_notes=part.data_notes, grounded=part.grounded,
            proposals=part.proposals, confidence=route.confidence,
        )

    @traced(
        "synthesis", "chain",
        inputs=lambda self, question, parts, usable, profile, route: {
            "agents": [p.agent for p in parts], "usable": len(usable),
        },
        outputs=lambda r: {
            "synthesis": r.synthesis or "none", "answer_chars": len(r.answer),
            "sources": len(r.sources),
        },
    )
    def _combine(self, question, parts, usable, profile, route) -> Response:
        agents = tuple(p.agent for p in parts)
        labels = tuple(p.label for p in parts)
        base = dict(
            agents=agents, labels=labels, parts=tuple(parts), confidence=route.confidence
        )
        notes = [n for p in usable for n in p.data_notes]
        grounded = any(p.grounded for p in usable)
        proposals = tuple(pr for p in usable for pr in p.proposals)

        if len(usable) == 1:  # the other specialist failed: answer what we can, say what is missing
            ok = usable[0]
            missed = ", ".join(p.label for p in parts if p.error)
            text = f"{ok.answer.rstrip()}\n\n*I couldn't answer the {missed} part right now.*"
            log.warning("one specialist failed; returning the other agent=%s", ok.agent)
            return Response(
                text, sources=ok.sources, data_notes=notes, grounded=grounded,
                proposals=proposals, synthesis=None, **base,
            )

        numbered, sources = _renumber(usable)
        bodies = [
            replace(p, answer=strip_disclaimers(numbered[i])) for i, p in enumerate(usable)
        ]
        body, how = self._merge(question, bodies, sources, profile)
        body, cited = check_citations(body, len(sources))
        final_sources = [replace(sources[n - 1], number=n) for n in cited]
        if proposals and WAITING_NOTE not in body:  # the merge must never hide this sentence
            body = f"{body.rstrip()}\n\n{WAITING_NOTE}"
        text = _with_disclaimers(body, [self._specialists[p.agent].disclaimer for p in usable])
        return Response(
            text, sources=final_sources, data_notes=notes, grounded=grounded,
            proposals=proposals, synthesis=how, **base,
        )

    def _merge(self, question, bodies, sources, profile) -> tuple[str, str]:
        """Combine two answer bodies: one model call, checked; otherwise a plain join."""
        joined = _join(bodies)
        system = COMBINE_PROMPT
        if profile is not None:
            system = f"{system}\n\n{profile_prompt_section(profile)}"
        user = f"Question: {question}\n\n" + "\n\n".join(
            f"Answer {chr(65 + i)} ({b.label}):\n{b.answer}" for i, b in enumerate(bodies)
        )
        try:
            merged = self._llm.complete(
                [{"role": "system", "content": system}, {"role": "user", "content": user}]
            ).strip()
        except Exception:
            log.exception("combining failed; joining the answers instead")
            return joined, "fallback"
        problem = _check_merge(merged, bodies, len(sources))
        if problem:
            log.warning("combined answer rejected reason=%s; joining the answers instead", problem)
            return joined, "fallback"
        return merged, "llm"


def _renumber(parts: list[AgentAnswer]) -> tuple[list[str], list[Source]]:
    """Give the cited passages of all parts one numbering: 1, 2, 3, ..."""
    texts: list[str] = []
    sources: list[Source] = []
    for part in parts:
        mapping = {s.number: len(sources) + i + 1 for i, s in enumerate(part.sources)}
        sources.extend(part.sources)
        texts.append(renumber_citations(part.answer, mapping))
    return texts, sources


def _join(bodies: list[AgentAnswer]) -> str:
    """The safe combination: each answer under its label, unchanged."""
    return "\n\n".join(f"**{b.label}**\n{b.answer.strip()}" for b in bodies)


def _check_merge(merged: str, bodies: list[AgentAnswer], passages: int) -> str | None:
    """Why a combined answer must be rejected, or None if it is acceptable."""
    if not merged:
        return "empty"
    source_text = " ".join(b.answer for b in bodies)
    known = {_norm(m) for m in _FIGURE.findall(source_text)}
    new = {_norm(m) for m in _FIGURE.findall(merged)} - known
    if new:
        return "new_figures"
    _, cited = check_citations(merged, passages)
    original = {n for b in bodies for n in _marker_numbers(b.answer)}
    if set(_marker_numbers(merged)) - original:
        return "invented_citation"
    if original and not cited:
        return "dropped_citations"
    # Every part must still be represented: a part that had figures or citations must keep
    # at least one of them, so the combined answer cannot silently drop a whole part.
    merged_figures = {_norm(m) for m in _FIGURE.findall(merged)}
    merged_markers = set(_marker_numbers(merged))
    for body in bodies:
        figures = {_norm(m) for m in _FIGURE.findall(body.answer)}
        markers = set(_marker_numbers(body.answer))
        if (figures and not figures & merged_figures) or (markers and not markers & merged_markers):
            return f"dropped_part:{body.agent}"
    return None


def _marker_numbers(text: str) -> list[int]:
    """Every number inside [n] / [n, m] citation markers."""
    return [
        int(n)
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
        for n in re.split(r"\s*,\s*", group)
    ]


def _norm(figure: str) -> str:
    return re.sub(r"[\s,]", "", figure)


def _with_disclaimers(body: str, disclaimers: list[str]) -> str:
    """One set of disclaimers; the general one is dropped when a stricter one is present."""
    unique = list(dict.fromkeys(disclaimers))
    if len(unique) > 1 and SHORT_DISCLAIMER in unique:
        unique.remove(SHORT_DISCLAIMER)
    for disclaimer in unique:
        body = with_disclaimer(body, disclaimer)
    return body


def build_portfolio_service(
    settings: Settings | None = None, market: Any = None
) -> PortfolioService:
    """The portfolio store, its pending proposals and market prices, shared by the app."""
    settings = settings or get_settings()
    return PortfolioService(
        PortfolioStore(settings=settings), market or build_market_data(settings),
        ProposalRegistry(),
    )


def build_goal_service(
    settings: Settings | None = None, registry: ProposalRegistry | None = None
) -> GoalService:
    """Saved goals and their pending proposals. Pass the portfolio service's registry so one
    approval desk can decide both kinds of card."""
    settings = settings or get_settings()
    return GoalService(GoalStore(settings=settings), registry)


def build_orchestrator(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    market: Any = None,
    portfolio: PortfolioService | None = None,
    goals: GoalService | None = None,
    news: Any = None,
    save_chat_state: bool = True,
) -> Orchestrator:
    """The real thing: both Q&A specialists sharing one retriever, Market and Portfolio.

    Pass the same ``portfolio`` service to the UI, so the approval buttons act on the same
    pending proposals the Portfolio specialist creates.
    """
    settings = settings or get_settings()
    llm = llm or LLMClient(settings)
    retriever = Retriever(settings, llm=llm)
    # Prices go through the MCP server only on the real path. A market passed in (tests, or a
    # caller that built its own) is used directly, so nothing starts a process behind its back.
    mcp_client = McpMarketClient.from_settings(settings) if market is None else None
    if mcp_client is not None:
        mcp_client.warm_up()
    market = market or build_market_data(settings)
    portfolio = portfolio or build_portfolio_service(settings, market)
    goals = goals or build_goal_service(settings, portfolio.registry)
    specialists = {
        "finance_qa": qa_specialist(
            "finance_qa", "Finance Q&A",
            QAAgent(FINANCE_QA, settings, llm=llm, retriever=retriever),
        ),
        "tax_education": qa_specialist(
            "tax_education", "Tax Education",
            QAAgent(TAX_EDUCATION, settings, llm=llm, retriever=retriever),
        ),
        "market": market_specialist(
            MarketAgent(settings, llm=llm, market=market, mcp_client=mcp_client)
        ),
        "news": news_specialist(NewsAgent(settings, llm=llm, feed=news)),
        "portfolio": portfolio_specialist(PortfolioAgent(portfolio, settings, llm=llm)),
        "goals": goals_specialist(GoalsAgent(goals, settings, llm=llm)),
    }
    cache = AnswerCache.from_settings(settings)
    checkpointer = build_checkpointer(settings) if save_chat_state else None
    return Orchestrator(
        specialists, settings, llm, answer_cache=cache, checkpointer=checkpointer
    )
