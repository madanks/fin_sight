"""Index the knowledge base and retrieve cited passages for a question."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.config import Settings, get_settings
from src.core.llm import LLMClient
from src.rag.chunker import chunk_articles
from src.rag.knowledge import load_articles
from src.rag.vector_store import SearchHit, VectorStore, build_vector_store
from src.utils.logging import get_logger

log = get_logger(__name__)
_EMBED_BATCH = 64


@dataclass(frozen=True)
class Source:
    title: str
    url: str


@dataclass(frozen=True)
class Retrieval:
    hits: list[SearchHit]

    @property
    def context(self) -> str:
        """Numbered passages ready to paste into a prompt."""
        return "\n\n".join(
            f"[{i}] {h.chunk.title}\n{h.chunk.text}" for i, h in enumerate(self.hits, 1)
        )

    @property
    def sources(self) -> list[Source]:
        """One entry per article, in rank order."""
        seen: dict[str, Source] = {}
        for h in self.hits:
            seen.setdefault(h.chunk.article_id, Source(h.chunk.title, h.chunk.source_url))
        return list(seen.values())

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

    def retrieve(self, question: str, category: str | None = None) -> Retrieval:
        rag = self._settings.rag
        vector = self._llm.embed([question])[0]
        hits = self._store.query(vector, rag.top_k, [category] if category else None)
        return Retrieval([h for h in hits if h.score >= rag.min_score])
