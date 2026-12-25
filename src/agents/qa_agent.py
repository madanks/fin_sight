"""Q&A agent: answers from the knowledge base, with citations.

One class, several specialists: a ``QASpec`` says which categories to search,
which prompt to use and which disclaimer to show. ``finance_qa`` and
``tax_education`` below are the same ``QAAgent`` built with two specs.

Flow: validate the question -> retrieve passages -> ask the LLM to answer
only from those passages -> keep only real citations -> add the disclaimer.
If nothing relevant is found, the specialist says so instead of guessing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

from src.core.config import Settings, get_settings
from src.core.disclaimer import SHORT_DISCLAIMER, TAX_DISCLAIMER, with_disclaimer
from src.core.llm import LLMClient
from src.core.profile import Profile, profile_prompt_section
from src.rag.knowledge import CATEGORIES
from src.rag.retriever import Retriever, Source
from src.utils.logging import call_context, get_logger
from src.utils.validation import ValidationError, clean_query

log = get_logger(__name__)

_BASE_RULES = """Rules:
- Answer ONLY from the numbered passages provided. If they do not contain the
  answer, say you don't have information on that topic.
- Cite passages inline with their numbers, like [1] or [2].
- Explain in plain language; define jargon briefly.
- Never recommend specific securities, funds or allocations for the user, and
  never predict prices. Explain concepts and trade-offs instead.
- Keep answers concise: about 100 words, never more than 140. A short explanation, then at
  most three bullet points if helpful. Answer the question asked; skip background it did not
  ask for."""

FINANCE_PROMPT = f"""You are FinSight, a friendly financial-education assistant.

{_BASE_RULES}"""

TAX_PROMPT = f"""You are FinSight's tax-education assistant. You explain how
taxes work in general terms for learners.

{_BASE_RULES}
- Never tell the user how to file, what to claim or how to reduce their own
  tax bill; explain the rules and trade-offs, then point to a qualified tax
  professional or the IRS for their situation.
- Tax limits and rules change every year and differ by state. Say that the
  figures come from the passages and may be out of date."""

FINANCE_NO_CONTEXT = (
    "I couldn't find anything in my knowledge base about that. I can help with "
    "topics like budgeting, saving, investing basics, retirement accounts and "
    "risk. Try rephrasing your question or asking about one of those."
)

TAX_NO_CONTEXT = (
    "I couldn't find anything in my tax articles about that. I can explain "
    "general topics like how capital gains, retirement-account and education-"
    "account taxes work. For your own return, please ask a tax professional."
)

ERROR_ANSWER = "Sorry, something went wrong while answering. Please try again in a moment."


@dataclass(frozen=True)
class QASpec:
    """Everything that makes one RAG specialist different from another."""

    name: str
    categories: tuple[str, ...]  # knowledge-base categories it may search
    prompt: str
    disclaimer: str
    no_context_answer: str


FINANCE_QA = QASpec(
    name="finance_qa",
    categories=tuple(sorted(CATEGORIES - {"taxes"})),
    prompt=FINANCE_PROMPT,
    disclaimer=SHORT_DISCLAIMER,
    no_context_answer=FINANCE_NO_CONTEXT,
)

TAX_EDUCATION = QASpec(
    name="tax_education",
    # The rules for taxing Roth/traditional IRAs, 401(k)s, early withdrawals, RMDs and rollovers
    # are in the retirement articles, so Tax Education searches both. Finance Q&A still has
    # retirement but not taxes.
    categories=("retirement", "taxes"),
    prompt=TAX_PROMPT,
    disclaimer=TAX_DISCLAIMER,
    no_context_answer=TAX_NO_CONTEXT,
)


@dataclass(frozen=True)
class QAResponse:
    answer: str
    sources: list[Source] = field(default_factory=list)
    grounded: bool = False  # True when the answer is based on retrieved passages
    error: str | None = None  # user-safe message for invalid input
    agent: str = ""  # which specialist answered
    call_id: str = ""  # id of this call in the logs (the UI can show it for support)


class QAAgent:
    def __init__(
        self,
        spec: QASpec,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        retriever: Retriever | None = None,
    ):
        self.spec = spec
        self._settings = settings or get_settings()
        self._llm = llm or LLMClient(self._settings)
        self._retriever = retriever or Retriever(self._settings, llm=self._llm)

    def _messages(
        self,
        question: str,
        context: str,
        history: list[dict[str, str]],
        profile: Profile | None = None,
    ) -> list[dict[str, str]]:
        system = self.spec.prompt
        if profile is not None:
            system = f"{system}\n\n{profile_prompt_section(profile)}"
        return [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
        ]

    def answer(
        self,
        question: object,
        history: list[dict[str, str]] | None = None,
        category: str | None = None,
        profile: Profile | None = None,
        call_id: str | None = None,
    ) -> QAResponse:
        """Answer a question. ``history`` is prior chat turns (role/content).

        ``profile`` (if given) tailors the depth and tone of the answer.

        ``category`` can narrow the search to one of this specialist's own
        categories; any other value is ignored.

        Every question is its own call with a new call id. Everything logged
        while answering shares that id, so the question can be followed through
        retrieval, the model call and citation checks; the session id (set by
        the app) ties it to the rest of the user's session.
        """
        # An orchestrator passes its own call id so a routed question traces as one call.
        with call_context(call_id, new=call_id is None) as call_id:
            start = time.perf_counter()
            response = replace(
                self._answer(question, history, category, profile), call_id=call_id
            )
            log.info(
                "answered agent=%s grounded=%s sources=%d error=%s duration_ms=%d",
                self.spec.name, response.grounded, len(response.sources),
                bool(response.error), (time.perf_counter() - start) * 1000,
            )
            return response

    def _answer(
        self,
        question: object,
        history: list[dict[str, str]] | None,
        category: str | None,
        profile: Profile | None,
    ) -> QAResponse:
        name = self.spec.name
        try:
            query = clean_query(question, self._settings.validation.max_query_chars)
        except ValidationError as exc:
            log.info("question rejected agent=%s reason=%r", name, str(exc))
            return QAResponse(answer=str(exc), error=str(exc), agent=name)

        # Only the length is logged at INFO: questions can contain personal details.
        log.info(
            "question received agent=%s chars=%d turns=%d category=%s profile=%s",
            name, len(query.text), len(history or []), category or "-",
            profile.id if profile else "none",
        )
        log.debug("question preview agent=%s text=%r", name, query.text[:80])

        categories = [category] if category in self.spec.categories else list(self.spec.categories)
        try:
            level = profile.preferred_article_level() if profile else None
            retrieval = self._retriever.retrieve(query.text, categories, level)
            if not retrieval:
                log.info("no relevant passages agent=%s; model not called", name)
                answer = with_disclaimer(self.spec.no_context_answer, self.spec.disclaimer)
                return QAResponse(answer=answer, agent=name)
            reply = self._llm.complete(
                self._messages(query.text, retrieval.context, history or [], profile)
            )
        except Exception:
            log.exception("agent failed agent=%s", name)
            return QAResponse(answer=ERROR_ANSWER, error=ERROR_ANSWER, agent=name)

        answer, sources = retrieval.cite(reply)
        log.info(
            "citations agent=%s passages=%d cited=%s",
            name, len(retrieval.hits), ",".join(str(s.number) for s in sources) or "none",
        )
        if not sources:
            log.warning("answer cited no retrieved passage agent=%s", name)
        return QAResponse(
            answer=with_disclaimer(answer, self.spec.disclaimer),
            sources=sources,
            grounded=True,
            agent=name,
        )


def finance_qa(**kwargs) -> QAAgent:
    return QAAgent(FINANCE_QA, **kwargs)


def tax_education(**kwargs) -> QAAgent:
    return QAAgent(TAX_EDUCATION, **kwargs)
