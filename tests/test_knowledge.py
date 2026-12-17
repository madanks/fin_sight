import csv
from pathlib import Path

import pytest

from src.core.config import get_settings
from src.rag.knowledge import KnowledgeBaseError, load_articles, load_glossary, parse_article

BODY = " ".join(["word"] * 150)


def write(tmp_path, name="a.md", **overrides):
    meta = {
        "title": "A Title",
        "category": "taxes",
        "level": "beginner",
        "source_url": "https://www.irs.gov/x",
        "verified": "2026-12",
    }
    meta.update(overrides)
    lines = [f"{k}: {v}" for k, v in meta.items() if v is not None]
    path = tmp_path / name
    path.write_text("---\n" + "\n".join(lines) + "\n---\n" + BODY, encoding="utf-8")
    return path


def test_parses_valid_article(tmp_path):
    a = parse_article(write(tmp_path, "capital-gains.md"))
    assert a.id == "capital-gains"
    assert a.category == "taxes"
    assert a.word_count == 150


@pytest.mark.parametrize("field", ["title", "category", "level", "source_url", "verified"])
def test_missing_field_is_rejected(tmp_path, field):
    with pytest.raises(KnowledgeBaseError, match=field):
        parse_article(write(tmp_path, **{field: None}))


def test_unknown_category_and_level_rejected(tmp_path):
    with pytest.raises(KnowledgeBaseError, match="category"):
        parse_article(write(tmp_path, category="crypto"))
    with pytest.raises(KnowledgeBaseError, match="level"):
        parse_article(write(tmp_path, level="expert"))


def test_source_must_be_https(tmp_path):
    with pytest.raises(KnowledgeBaseError, match="https"):
        parse_article(write(tmp_path, source_url="http://example.com"))


def test_missing_front_matter_rejected(tmp_path):
    p = tmp_path / "x.md"
    p.write_text(BODY, encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="front-matter"):
        parse_article(p)


def test_bad_yaml_and_non_mapping_rejected(tmp_path):
    p = tmp_path / "x.md"
    p.write_text("---\ntitle: [unclosed\n---\n" + BODY, encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="invalid front matter"):
        parse_article(p)
    p.write_text("---\n- just\n- a list\n---\n" + BODY, encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="key: value"):
        parse_article(p)


def test_too_short_article_rejected(tmp_path):
    p = write(tmp_path)
    p.write_text(p.read_text().replace(BODY, "too short"), encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="words"):
        parse_article(p)


def test_load_articles_sorted_and_missing_folder(tmp_path):
    write(tmp_path, "b.md")
    write(tmp_path, "a.md")
    assert [a.id for a in load_articles(tmp_path)] == ["a", "b"]
    with pytest.raises(KnowledgeBaseError, match="not found"):
        load_articles(tmp_path / "nope")


def test_real_knowledge_base_is_valid_and_unique():
    articles = load_articles(get_settings().rag.knowledge_dir)
    assert articles, "knowledge base should not be empty"
    assert len({a.title for a in articles}) == len(articles)


DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data"


def test_real_glossary_loads():
    terms = load_glossary(DATA_DIR / "glossary.yaml")
    assert len(terms) >= 30
    assert any(t.term == "Diversification" for t in terms)


def test_glossary_rejects_bad_files(tmp_path):
    with pytest.raises(KnowledgeBaseError, match="not found"):
        load_glossary(tmp_path / "missing.yaml")
    bad = tmp_path / "g.yaml"
    bad.write_text("terms: []", encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="non-empty"):
        load_glossary(bad)
    bad.write_text("terms:\n  - {term: A}\n", encoding="utf-8")
    with pytest.raises(KnowledgeBaseError, match="term and a definition"):
        load_glossary(bad)
    bad.write_text(
        "terms:\n  - {term: A, definition: x}\n  - {term: a, definition: y}\n", encoding="utf-8"
    )
    with pytest.raises(KnowledgeBaseError, match="Duplicate"):
        load_glossary(bad)


def test_sample_portfolio_has_expected_columns():
    with (DATA_DIR / "sample_portfolio.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows
    assert set(rows[0]) == {"symbol", "name", "asset_class", "shares", "avg_cost"}
    assert all(float(r["shares"]) > 0 and float(r["avg_cost"]) > 0 for r in rows)
