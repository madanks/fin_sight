"""Vector stores behind one interface: Pinecone first, a local numpy store as the fallback."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from src.core.config import ConfigError, Settings
from src.rag.chunker import Chunk
from src.utils.logging import get_logger

log = get_logger(__name__)

_META_FIELDS = ("article_id", "title", "category", "level", "source_url", "text", "section")


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


class VectorStore(Protocol):
    name: str

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def query(
        self,
        vector: list[float],
        top_k: int,
        categories: Sequence[str] | None = None,
        level: str | None = None,
    ) -> list[SearchHit]:
        """Best matches, optionally limited to some categories and one level."""
        ...

    def count(self) -> int: ...


def _chunk_from_meta(chunk_id: str, meta: dict) -> Chunk:
    # "section" is missing from indexes built before section headings existed.
    return Chunk(id=chunk_id, **{k: meta.get(k, "") for k in _META_FIELDS})


def _normalise(vectors: list[list[float]]) -> np.ndarray:
    """Unit-length rows so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.where(norms == 0, 1, norms)


class NumpyStore:
    """Local, key-free store. Rebuilt from the knowledge base when missing."""

    name = "numpy"

    def __init__(self, index_dir: Path):
        self._dir = Path(index_dir)
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None
        self._load()

    @property
    def _paths(self) -> tuple[Path, Path]:
        return self._dir / "vectors.npy", self._dir / "chunks.json"

    def _load(self) -> None:
        vec_path, meta_path = self._paths
        if vec_path.is_file() and meta_path.is_file():
            self._matrix = np.load(vec_path)
            self._chunks = [Chunk(**m) for m in json.loads(meta_path.read_text("utf-8"))]

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length.")
        log.debug("vector upsert store=numpy chunks=%d", len(chunks))
        merged = {c.id: (c, v) for c, v in zip(self._chunks, self._matrix_rows(), strict=True)}
        for chunk, vec in zip(chunks, _normalise(vectors), strict=True):
            merged[chunk.id] = (chunk, vec)
        self._chunks = [c for c, _ in merged.values()]
        self._matrix = np.vstack([v for _, v in merged.values()]) if merged else None
        self._save()

    def _matrix_rows(self) -> list[np.ndarray]:
        return [] if self._matrix is None else list(self._matrix)

    def _save(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        vec_path, meta_path = self._paths
        np.save(vec_path, self._matrix)
        meta_path.write_text(json.dumps([asdict(c) for c in self._chunks]), "utf-8")

    def query(
        self,
        vector: list[float],
        top_k: int,
        categories: Sequence[str] | None = None,
        level: str | None = None,
    ) -> list[SearchHit]:
        if self._matrix is None or not self._chunks:
            return []
        scores = self._matrix @ _normalise([vector])[0]
        order = np.argsort(-scores)
        hits: list[SearchHit] = []
        for i in order:
            chunk = self._chunks[int(i)]
            if categories and chunk.category not in categories:
                continue
            if level and chunk.level != level:
                continue
            hits.append(SearchHit(chunk, float(scores[i])))
            if len(hits) == top_k:
                break
        log.debug(
            "vector query store=numpy top_k=%d categories=%s level=%s returned=%d",
            top_k, list(categories) if categories else "all", level or "any", len(hits),
        )
        return hits

    def count(self) -> int:
        return len(self._chunks)


class PineconeStore:
    """Hosted store. Needs PINECONE_API_KEY; creates the index if absent."""

    name = "pinecone"
    _BATCH = 100

    def __init__(self, settings: Settings, index=None):
        if index is not None:  # injected in tests
            self._index = index
            return
        from pinecone import Pinecone, ServerlessSpec

        cfg = settings.vector_store.pinecone
        pc = Pinecone(api_key=settings.secrets.require("pinecone_api_key"))
        if not pc.has_index(cfg.index_name):
            log.info("Creating Pinecone index %s", cfg.index_name)
            pc.create_index(
                name=cfg.index_name,
                dimension=settings.embeddings.dimensions,
                metric=cfg.metric,
                spec=ServerlessSpec(cloud=cfg.cloud, region=cfg.region),
            )
        self._index = pc.Index(cfg.index_name)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length.")
        records = [
            {
                "id": c.id,
                "values": list(map(float, v)),
                "metadata": {k: getattr(c, k) for k in _META_FIELDS},
            }
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(records), self._BATCH):
            self._index.upsert(vectors=records[i : i + self._BATCH])
        log.debug("vector upsert store=pinecone chunks=%d", len(records))

    def query(
        self,
        vector: list[float],
        top_k: int,
        categories: Sequence[str] | None = None,
        level: str | None = None,
    ) -> list[SearchHit]:
        conditions: dict = {}
        if categories:
            conditions["category"] = {"$in": list(categories)}
        if level:
            conditions["level"] = {"$eq": level}
        kwargs = {"filter": conditions} if conditions else {}
        res = self._index.query(
            vector=list(map(float, vector)), top_k=top_k, include_metadata=True, **kwargs
        )
        log.debug(
            "vector query store=pinecone top_k=%d categories=%s level=%s returned=%d",
            top_k, list(categories) if categories else "all", level or "any", len(res.matches),
        )
        return [SearchHit(_chunk_from_meta(m.id, m.metadata), float(m.score)) for m in res.matches]

    def count(self) -> int:
        return int(self._index.describe_index_stats().total_vector_count)


def build_vector_store(settings: Settings) -> VectorStore:
    """Use the configured provider; fall back if it cannot start."""
    cfg = settings.vector_store

    def make(provider: str) -> VectorStore:
        if provider == "pinecone":
            return PineconeStore(settings)
        if provider == "numpy":
            return NumpyStore(cfg.numpy_index_dir)
        raise ConfigError(f"Unknown vector store provider: {provider}")

    try:
        return make(cfg.provider)
    except Exception as exc:  # missing key, network, quota, bad config
        if not cfg.fallback or cfg.fallback == cfg.provider:
            raise
        log.warning(
            "vector store unavailable provider=%s error=%s; falling back to %s",
            cfg.provider, type(exc).__name__, cfg.fallback,
        )
        return make(cfg.fallback)
