"""Load and validate the knowledge-base articles.

Each article is a Markdown file that starts with a YAML front-matter block::

    ---
    title: What Is an ETF?
    category: investing_basics
    level: beginner
    source_url: https://www.investor.gov/...
    verified: 2026-12
    ---
    Article text...

Validation happens at load time, so a malformed article fails loudly in tests
instead of silently becoming a bad search result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CATEGORIES = frozenset(
    {
        "investing_basics",
        "risk_diversification",
        "retirement",
        "taxes",
        "markets_economics",
        "budgeting_saving",
        "debt_credit",
        "planning_goals",
    }
)
LEVELS = frozenset({"beginner", "intermediate"})
MIN_WORDS = 120
MAX_WORDS = 1200


class KnowledgeBaseError(ValueError):
    """Raised when an article file is malformed."""


@dataclass(frozen=True)
class Article:
    id: str  # file name without extension; stable and unique
    title: str
    category: str
    level: str
    source_url: str
    verified: str
    body: str

    @property
    def word_count(self) -> int:
        return len(self.body.split())


def parse_article(path: Path) -> Article:
    """Parse and validate one article file."""
    text = path.read_text(encoding="utf-8")
    parts = text.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        raise KnowledgeBaseError(f"{path.name}: must start with a '---' front-matter block.")
    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError as exc:
        raise KnowledgeBaseError(f"{path.name}: invalid front matter ({exc}).") from exc
    if not isinstance(meta, dict):
        raise KnowledgeBaseError(f"{path.name}: front matter must be key: value pairs.")

    missing = [
        k for k in ("title", "category", "level", "source_url", "verified") if not meta.get(k)
    ]
    if missing:
        raise KnowledgeBaseError(f"{path.name}: missing field(s): {', '.join(missing)}.")
    if meta["category"] not in CATEGORIES:
        raise KnowledgeBaseError(f"{path.name}: unknown category '{meta['category']}'.")
    if meta["level"] not in LEVELS:
        raise KnowledgeBaseError(f"{path.name}: unknown level '{meta['level']}'.")
    if not str(meta["source_url"]).startswith("https://"):
        raise KnowledgeBaseError(f"{path.name}: source_url must start with https://")

    body = parts[2].strip()
    article = Article(
        id=path.stem,
        title=str(meta["title"]).strip(),
        category=meta["category"],
        level=meta["level"],
        source_url=str(meta["source_url"]).strip(),
        verified=str(meta["verified"]),
        body=body,
    )
    if not MIN_WORDS <= article.word_count <= MAX_WORDS:
        raise KnowledgeBaseError(
            f"{path.name}: {article.word_count} words; expected {MIN_WORDS}-{MAX_WORDS}."
        )
    return article


def load_articles(directory: Path) -> list[Article]:
    """Load every ``*.md`` article in a directory, sorted by id."""
    if not directory.is_dir():
        raise KnowledgeBaseError(f"Knowledge-base folder not found: {directory}")
    return [parse_article(p) for p in sorted(directory.glob("*.md"))]


@dataclass(frozen=True)
class GlossaryTerm:
    term: str
    definition: str


def load_glossary(path: Path) -> list[GlossaryTerm]:
    """Load glossary terms from YAML, rejecting blanks and duplicates."""
    if not path.is_file():
        raise KnowledgeBaseError(f"Glossary file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = raw.get("terms") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        raise KnowledgeBaseError("Glossary must contain a non-empty 'terms' list.")
    terms: list[GlossaryTerm] = []
    seen: set[str] = set()
    for item in items:
        term = str(item.get("term", "")).strip() if isinstance(item, dict) else ""
        definition = str(item.get("definition", "")).strip() if isinstance(item, dict) else ""
        if not term or not definition:
            raise KnowledgeBaseError(f"Glossary entry needs a term and a definition: {item!r}")
        if term.lower() in seen:
            raise KnowledgeBaseError(f"Duplicate glossary term: {term}")
        seen.add(term.lower())
        terms.append(GlossaryTerm(term, definition))
    return terms
