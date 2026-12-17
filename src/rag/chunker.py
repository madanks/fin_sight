"""Split knowledge-base articles into overlapping chunks for embedding."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.rag.knowledge import Article


@dataclass(frozen=True)
class Chunk:
    """A slice of an article plus the metadata needed to cite it."""

    id: str
    article_id: str
    title: str
    category: str
    level: str
    source_url: str
    text: str

    @property
    def embedding_text(self) -> str:
        """Title is prepended so short chunks still carry their topic."""
        return f"{self.title}\n{self.text}"


def _split_long(paragraph: str, size: int) -> list[str]:
    """Break an over-long paragraph on sentence boundaries."""
    pieces: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        if current and len(current) + len(sentence) + 1 > size:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Last `overlap` characters of text, starting on a word boundary."""
    if overlap <= 0 or len(text) <= overlap:
        return text if overlap > 0 else ""
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :] if space != -1 else tail


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Pack paragraphs into chunks of at most ~`size` characters.

    Each chunk after the first starts with the tail of the previous one so an
    idea that straddles a boundary is still found by search.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Need size > 0 and 0 <= overlap < size.")
    units: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        units.extend(_split_long(para, size) if len(para) > size else [para])

    chunks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 2 > size:
            chunks.append(current)
            current = f"{_tail(current, overlap)}\n\n{unit}".strip()
        else:
            current = f"{current}\n\n{unit}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_article(article: Article, size: int, overlap: int) -> list[Chunk]:
    return [
        Chunk(
            id=f"{article.id}-{i}",
            article_id=article.id,
            title=article.title,
            category=article.category,
            level=article.level,
            source_url=article.source_url,
            text=text,
        )
        for i, text in enumerate(split_text(article.body, size, overlap))
    ]


def chunk_articles(articles: list[Article], size: int, overlap: int) -> list[Chunk]:
    return [c for a in articles for c in chunk_article(a, size, overlap)]
