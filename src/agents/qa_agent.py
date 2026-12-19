"""Answer finance questions from the knowledge base, with citations.

Flow: validate the question -> retrieve passages -> ask the LLM to answer
only from those passages -> append the disclaimer. If nothing relevant is
found, the agent says so instead of letting the model guess.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.core.config import Settings, get_settings
from src.core.disclaimer import with_disclaimer
from src.core.llm import LLMClient
from src.rag.retriever import Retriever, Source
from src.utils.logging import get_logger
from src.utils.validation import ValidationError, clean_query

log = get_logger(__name__)

SYSTEM_PROMPT = """You are FinSight, a friendly financial-education assistant.

Rules:
- Answer ONLY from the numbered passages provided. If they do not contain the
  answer, say you don't have information on that topic.
- Cite passages inline with their numbers, like [1] or [2].
- Explain in plain language; define jargon briefly.
- Never recommend specific securities, funds or allocations for the user, and
  never predict prices. Explain concepts and trade-offs instead.
- Keep answers concise: a short explanation, then bullet points if helpful."""

NO_CONTEXT_ANSWER = (
    "I couldn't find anything in my knowledge base about that. I can help with "
    "topics like budgeting, saving, investing basics, retirement accounts, risk "
    "and taxes. Try rephrasing your question or asking about one of those."
)

ERROR_ANSWER = "Sorry, something went wrong while answering. Please try again in a moment."


@dataclass(frozen=True)
class QAResponse:
    answer: str
    sources: list[Source] = field(default_factory=list)
    grounded: bool = False  # True when the answer is based on retrieved passages
    error: str | None = None  # user-safe message for invalid input


class QAAgent:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        retriever: Retriever | None = None,
    ):
        self._settings = settings or get_settings()
        self._llm = llm or LLMClient(self._settings)
        self._retriever = retriever or Retriever(self._settings, llm=self._llm)

    def _messages(
        self, question: str, context: str, history: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
        ]

    def answer(
        self,
        question: object,
        history: list[dict[str, str]] | None = None,
        category: str | None = None,
    ) -> QAResponse:
        """Answer a question. ``history`` is prior chat turns (role/content)."""
        try:
            query = clean_query(question, self._settings.validation.max_query_chars)
        except ValidationError as exc:
            return QAResponse(answer=str(exc), error=str(exc))

        try:
            retrieval = self._retriever.retrieve(query.text, category)
            if not retrieval:
                log.info("No relevant passages for question")
                return QAResponse(answer=with_disclaimer(NO_CONTEXT_ANSWER))
            reply = self._llm.complete(
                self._messages(query.text, retrieval.context, history or [])
            )
        except Exception:
            log.exception("Q&A agent failed")
            return QAResponse(answer=ERROR_ANSWER, error=ERROR_ANSWER)

        answer, sources = retrieval.cite(reply)
        if not sources:
            log.warning("Answer cited no retrieved passage")
        return QAResponse(answer=with_disclaimer(answer), sources=sources, grounded=True)
