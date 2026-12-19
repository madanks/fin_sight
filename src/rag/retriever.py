"""Index the knowledge base and retrieve cited passages for a question."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.core.config import Settings, get_settings
from src.core.llm import LLMClient
from src.rag.chunker import chunk_articles
from src.rag.citations import check_citations
from src.rag.knowledge import load_articles
from src.rag.vector_store import SearchHit, VectorStore, build_vector_store
from src.utils.logging import get_logger

log = get_logger(__name__)
_EMBED_BATCH = 64
# If a level filter leaves fewer good passages than this, widen to all levels.
MIN_LEVEL_HITS = 2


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

    @property
    def context(self) -> str:
        """Numbered passages ready to paste into a prompt."""
        return "\n\n".join(
            f"[{i}] {h.chunk.title}"
            + (f" - {h.chunk.section}" if h.chunk.section else "")
            + f"\n{h.chunk.text}"
            for i, h in enumerate(self.hits, 1)
        )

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
        log.info("Indexed %d chunks into %s", len(chunks), self._store.name)
        return len(chunks)

    def ensure_index(self) -> None:
        """Build the index only if the store is empty."""
        if self._store.count() == 0:
            self.build_index()

    def retrieve(
        self,
        question: str,
        categories: str | Sequence[str] | None = None,
        level: str | None = None,
    ) -> Retrieval:
        """Find passages for a question.

        ``categories`` limits the search (one name or a list). ``level`` makes
        matching articles of that level come first; if fewer than
        ``MIN_LEVEL_HITS`` of them are good enough, the search is widened and
        the other levels fill the remaining slots.
        """
        rag = self._settings.rag
        cats = [categories] if isinstance(categories, str) else categories
        vector = self._llm.embed([question])[0]

        def search(lvl: str | None) -> list[SearchHit]:
            hits = self._store.query(vector, rag.top_k, cats, lvl)
            return [h for h in hits if h.score >= rag.min_score]

        hits = search(level)
        if level and len(hits) < MIN_LEVEL_HITS:
            log.info("Only %d %s passages; widening to all levels", len(hits), level)
            seen = {h.chunk.id for h in hits}
            extra = [h for h in search(None) if h.chunk.id not in seen]
            hits = (hits + extra)[: rag.top_k]
        return Retrieval(hits)
