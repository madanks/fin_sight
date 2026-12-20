"""Index the knowledge base and retrieve cited passages for a question."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from src.core.config import Settings, get_settings
from src.core.llm import LLMClient
from src.core.tracing import traced
from src.rag.chunker import chunk_articles
from src.rag.citations import check_citations
from src.rag.knowledge import load_articles
from src.rag.vector_store import SearchHit, VectorStore, build_vector_store
from src.utils.logging import get_logger

log = get_logger(__name__)
_EMBED_BATCH = 64
# If a level preference leaves fewer good passages than this, fill up from all levels.
MIN_LEVEL_HITS = 2
# A passage of another level jumps ahead when it scores this much higher than the
# best passage of the preferred level (e.g. a beginner asks about an advanced topic).
RELEVANCE_MARGIN = 0.15


@dataclass(frozen=True)
class Source:
    """One cited passage: the article title, its section and its origin URL."""

    title: str
    url: str
    section: str = ""
    number: int = 0  # the [n] the model used for this passage

    @property
    def label(self) -> str:
        return f"{self.title} - {self.section}" if self.section else self.title


@dataclass(frozen=True)
class Retrieval:
    hits: list[SearchHit]
    preferred_level: str | None = None  # level the user was steered to, if any

    @property
    def context(self) -> str:
        """Numbered passages ready to paste into a prompt."""
        return "\n\n".join(
            f"[{i}] {h.chunk.title}"
            + (f" - {h.chunk.section}" if h.chunk.section else "")
            + (" (more advanced)" if self._is_more_advanced(h) else "")
            + f"\n{h.chunk.text}"
            for i, h in enumerate(self.hits, 1)
        )

    def _is_more_advanced(self, hit: SearchHit) -> bool:
        """True for a non-beginner passage shown to a user steered to beginner content."""
        return self.preferred_level == "beginner" and hit.chunk.level != "beginner"

    def source(self, number: int) -> Source:
        """The source for passage [number] (1-based, as shown to the model)."""
        c = self.hits[number - 1].chunk
        return Source(c.title, c.source_url, c.section, number)

    def cite(self, answer: str) -> tuple[str, list[Source]]:
        """Clean an answer's [n] markers and return only the passages it cites."""
        cleaned, numbers = check_citations(answer, len(self.hits))
        return cleaned, [self.source(n) for n in numbers]

    def __bool__(self) -> bool:
        return bool(self.hits)


def _log_retrieval(
    store: str,
    categories: Sequence[str] | None,
    level: str | None,
    hits: list[SearchHit],
    promoted: int,
    filler: int,
) -> None:
    scores = [h.score for h in hits]
    log.info(
        "retrieve store=%s categories=%s level=%s hits=%d best=%.2f worst=%.2f "
        "promoted=%d filler=%d",
        store, ",".join(categories) if categories else "all", level or "any", len(hits),
        max(scores, default=0.0), min(scores, default=0.0), promoted, filler,
    )
    if log.isEnabledFor(logging.DEBUG):
        for rank, h in enumerate(hits, 1):
            log.debug(
                "retrieve hit rank=%d score=%.2f article=%s section=%r level=%s",
                rank, h.score, h.chunk.article_id, h.chunk.section, h.chunk.level,
            )


class Retriever:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMClient | None = None,
        store: VectorStore | None = None,
    ):
        self._settings = settings or get_settings()
        self._llm = llm or LLMClient(self._settings)
        self._store = store or build_vector_store(self._settings)

    @property
    def store(self) -> VectorStore:
        return self._store

    def build_index(self) -> int:
        """Embed every article chunk and upsert it. Safe to re-run."""
        rag = self._settings.rag
        chunks = chunk_articles(load_articles(rag.knowledge_dir), rag.chunk_size, rag.chunk_overlap)
        for i in range(0, len(chunks), _EMBED_BATCH):
            batch = chunks[i : i + _EMBED_BATCH]
            vectors = self._llm.embed([c.embedding_text for c in batch])
            self._store.upsert(batch, vectors)
        log.info("index built chunks=%d store=%s", len(chunks), self._store.name)
        return len(chunks)

    def ensure_index(self) -> None:
        """Build the index only if the store is empty."""
        if self._store.count() == 0:
            self.build_index()

    @traced(
        "retrieve", "retriever",
        inputs=lambda self, question, categories=None, level=None: {
            "question_chars": len(question), "level": level or "any",
            "categories": [categories] if isinstance(categories, str) else list(categories or []),
        },
        outputs=lambda r: {
            "hits": len(r.hits), "best_score": round(r.hits[0].score, 3) if r.hits else 0.0,
            "preferred_level": r.preferred_level or "none",
        },
    )
    def retrieve(
        self,
        question: str,
        categories: str | Sequence[str] | None = None,
        level: str | None = None,
    ) -> Retrieval:
        """Find passages for a question.

        ``categories`` limits the search (one name or a list). ``level`` makes
        passages of that level come first, with two exceptions that use the
        other levels:
        - a passage of another level that is far more relevant (by
          ``RELEVANCE_MARGIN``) is moved to the front, up to half of ``top_k``;
        - if fewer than ``MIN_LEVEL_HITS`` good passages exist at the level,
          the remaining slots are filled from the other levels.
        """
        rag = self._settings.rag
        cats = [categories] if isinstance(categories, str) else categories
        vector = self._llm.embed([question])[0]

        def search(lvl: str | None) -> list[SearchHit]:
            hits = self._store.query(vector, rag.top_k, cats, lvl)
            return [h for h in hits if h.score >= rag.min_score]

        at_level = search(level)
        if not level:
            _log_retrieval(self._store.name, cats, None, at_level, 0, 0)
            return Retrieval(at_level)

        seen = {h.chunk.id for h in at_level}
        others = [h for h in search(None) if h.chunk.id not in seen]
        best = at_level[0].score if at_level else 0.0
        promoted = [
            h for h in others if h.chunk.level != level and h.score >= best + RELEVANCE_MARGIN
        ][: rag.top_k // 2]
        filler = others if len(at_level) < MIN_LEVEL_HITS else []
        merged: list[SearchHit] = []
        for h in promoted + at_level + filler:
            if all(h.chunk.id != m.chunk.id for m in merged):
                merged.append(h)
        merged = merged[: rag.top_k]
        _log_retrieval(self._store.name, cats, level, merged, len(promoted), len(filler))
        return Retrieval(merged, preferred_level=level)
