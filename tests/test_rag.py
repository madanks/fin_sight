from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from src.core.config import CONFIG_PATH, ConfigError, build_settings
from src.rag.chunker import Chunk, chunk_article, split_sections, split_text
from src.rag.citations import check_citations
from src.rag.knowledge import Article, load_articles
from src.rag.retriever import Retrieval, Retriever
from src.rag.vector_store import NumpyStore, PineconeStore, SearchHit, build_vector_store


def make_settings(**env):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return build_settings(raw, env=env)


def make_chunk(i, category="taxes", text="some text", level="beginner", section=""):
    return Chunk(
        f"a{i}-0", f"a{i}", f"Title {i}", category, level, "https://x.gov", text, section
    )


# ---------- chunker ----------


def test_split_sections_finds_headings_and_intro():
    body = (
        "Intro text.\n\n## One\nFirst.\n\n### Sub\nStill one.\n\n"
        "## Two ##\nSecond.\n\n## Empty\n"
    )
    assert split_sections(body) == [
        ("", "Intro text."),
        ("One", "First.\n\n### Sub\nStill one."),
        ("Two", "Second."),
    ]


def test_chunk_article_sets_section_and_never_spans_headings():
    art = Article(
        "a", "Title", "taxes", "beginner", "https://irs.gov", "2026-12",
        "Intro.\n\n## Limits\n" + "limit " * 200 + "\n\n## Rules\nRule text.",
    )
    chunks = chunk_article(art, 300, 50)
    assert [c.section for c in chunks][0] == ""
    assert chunks[-1].section == "Rules" and chunks[-1].text == "Rule text."
    assert {c.section for c in chunks} == {"", "Limits", "Rules"}
    assert len({c.id for c in chunks}) == len(chunks)
    assert all("Rule" not in c.text for c in chunks if c.section == "Limits")
    assert chunks[-1].embedding_text.startswith("Title - Rules\n")


def test_split_text_respects_size_and_overlaps():
    paras = [f"Paragraph {i}. " + "word " * 30 for i in range(6)]
    chunks = split_text("\n\n".join(paras), size=400, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 400 + 60 + 2 for c in chunks)
    # the start of chunk n+1 repeats the end of chunk n
    tail_word = chunks[0].split()[-1]
    assert tail_word in chunks[1].split()[:15]


def test_split_text_breaks_long_paragraph_on_sentences():
    para = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = split_text(para, size=200, overlap=0)
    assert len(chunks) > 3
    assert all(len(c) <= 200 for c in chunks)


def test_split_text_validates_arguments():
    with pytest.raises(ValueError):
        split_text("hello", size=100, overlap=100)
    with pytest.raises(ValueError):
        split_text("hello", size=0, overlap=0)
    assert split_text("   \n\n  ", size=100, overlap=10) == []


def test_chunk_article_keeps_metadata_and_unique_ids():
    art = Article(
        "etf",
        "What is an ETF",
        "investing_basics",
        "beginner",
        "https://sec.gov",
        "2026-12",
        "\n\n".join("para " * 80 for _ in range(5)),
    )
    chunks = chunk_article(art, 500, 80)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(
        c.source_url == "https://sec.gov" and c.category == "investing_basics" for c in chunks
    )
    assert chunks[0].embedding_text.startswith("What is an ETF\n")


def test_real_knowledge_base_chunks_cleanly():
    s = make_settings()
    arts = load_articles(s.rag.knowledge_dir)
    total = sum(len(chunk_article(a, s.rag.chunk_size, s.rag.chunk_overlap)) for a in arts)
    assert total >= len(arts)


# ---------- numpy store ----------


def test_numpy_query_ranks_by_similarity_and_filters(tmp_path):
    store = NumpyStore(tmp_path)
    chunks = [make_chunk(0), make_chunk(1, "retirement"), make_chunk(2)]
    store.upsert(chunks, [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0]])
    hits = store.query([1, 0, 0], top_k=2)
    assert [h.chunk.id for h in hits] == ["a0-0", "a1-0"]
    assert hits[0].score == pytest.approx(1.0)
    only_tax = store.query([1, 0, 0], top_k=3, categories=["taxes"])
    assert [h.chunk.id for h in only_tax] == ["a0-0", "a2-0"]


def test_numpy_filters_by_several_categories_and_by_level(tmp_path):
    store = NumpyStore(tmp_path)
    chunks = [
        make_chunk(0, "taxes", level="beginner", section="Limits"),
        make_chunk(1, "retirement", level="intermediate"),
        make_chunk(2, "retirement", level="beginner"),
        make_chunk(3, "investing_basics", level="beginner"),
    ]
    store.upsert(chunks, [[1, 0], [0.9, 0.1], [0.8, 0.2], [0.7, 0.3]])
    both = store.query([1, 0], 4, categories=["taxes", "retirement"])
    assert [h.chunk.id for h in both] == ["a0-0", "a1-0", "a2-0"]
    beginner = store.query([1, 0], 4, level="beginner")
    assert [h.chunk.id for h in beginner] == ["a0-0", "a2-0", "a3-0"]
    combo = store.query([1, 0], 4, categories=["retirement"], level="beginner")
    assert [h.chunk.id for h in combo] == ["a2-0"]
    assert beginner[0].chunk.section == "Limits"  # section is stored and returned


def test_numpy_loads_index_saved_without_section(tmp_path):
    store = NumpyStore(tmp_path)
    store.upsert([make_chunk(0)], [[1, 0]])
    meta_path = store._paths[1]
    import json

    data = json.loads(meta_path.read_text("utf-8"))
    for m in data:
        del m["section"]
    meta_path.write_text(json.dumps(data), "utf-8")
    assert NumpyStore(tmp_path).query([1, 0], 1)[0].chunk.section == ""


def test_numpy_persists_and_upsert_replaces(tmp_path):
    NumpyStore(tmp_path).upsert([make_chunk(0, text="old")], [[1, 0]])
    store = NumpyStore(tmp_path)
    assert store.count() == 1
    store.upsert([make_chunk(0, text="new"), make_chunk(1)], [[1, 0], [0, 1]])
    assert store.count() == 2
    assert NumpyStore(tmp_path).query([1, 0], 1)[0].chunk.text == "new"


def test_numpy_empty_and_mismatch(tmp_path):
    store = NumpyStore(tmp_path)
    assert store.query([1, 0], 3) == [] and store.count() == 0
    with pytest.raises(ValueError):
        store.upsert([make_chunk(0)], [[1, 0], [0, 1]])


# ---------- Pinecone store (mocked index) ----------


def test_pinecone_upsert_and_query_use_expected_payloads():
    index = MagicMock()
    store = PineconeStore(make_settings(), index=index)
    store.upsert([make_chunk(0, section="Limits")], [[0.1, 0.2]])
    record = index.upsert.call_args.kwargs["vectors"][0]
    assert record["id"] == "a0-0" and record["metadata"]["category"] == "taxes"
    assert record["metadata"]["section"] == "Limits" and record["metadata"]["level"] == "beginner"

    meta = {
        k: getattr(make_chunk(0, section="Limits"), k)
        for k in ("article_id", "title", "category", "level", "source_url", "text", "section")
    }
    index.query.return_value = SimpleNamespace(
        matches=[SimpleNamespace(id="a0-0", score=0.8, metadata=meta)]
    )
    hits = store.query([0.1, 0.2], 3, categories=["taxes", "retirement"], level="beginner")
    assert hits[0].chunk.id == "a0-0" and hits[0].score == 0.8
    assert hits[0].chunk.section == "Limits"
    assert index.query.call_args.kwargs["filter"] == {
        "category": {"$in": ["taxes", "retirement"]},
        "level": {"$eq": "beginner"},
    }
    store.query([0.1, 0.2], 3)  # no filters -> no filter argument at all
    assert "filter" not in index.query.call_args.kwargs

    old_meta = {k: v for k, v in meta.items() if k != "section"}  # index built before sections
    index.query.return_value = SimpleNamespace(
        matches=[SimpleNamespace(id="a0-0", score=0.8, metadata=old_meta)]
    )
    assert store.query([0.1, 0.2], 3)[0].chunk.section == ""
    index.describe_index_stats.return_value = SimpleNamespace(total_vector_count=7)
    assert store.count() == 7


def test_pinecone_without_key_raises_config_error():
    with pytest.raises(ConfigError, match="PINECONE_API_KEY"):
        PineconeStore(make_settings())


# ---------- factory fallback ----------


def test_factory_falls_back_to_numpy_when_pinecone_fails(tmp_path):
    settings = make_settings()  # no PINECONE key -> pinecone fails
    object.__setattr__(settings.vector_store, "numpy_index_dir", tmp_path)
    assert build_vector_store(settings).name == "numpy"


def test_factory_raises_when_no_fallback(tmp_path):
    settings = make_settings()
    object.__setattr__(settings.vector_store, "fallback", None)
    with pytest.raises(ConfigError):
        build_vector_store(settings)


# ---------- retriever ----------


class FakeLLM:
    """Embeds text as a 3-d vector from keyword presence."""

    def embed(self, texts):
        out = []
        for t in texts:
            t = t.lower()
            out.append([float("tax" in t), float("retire" in t), float("stock" in t) + 0.01])
        return out


def test_retriever_end_to_end(tmp_path):
    settings = make_settings()
    object.__setattr__(settings.rag, "chunk_size", 600)
    r = Retriever(settings, FakeLLM(), NumpyStore(tmp_path))
    assert r.store.count() == 0
    r.ensure_index()
    n = r.store.count()
    assert n > 30
    r.ensure_index()  # second call must not rebuild
    assert r.store.count() == n

    result = r.retrieve("how are capital gains tax handled", categories="taxes")
    assert result and all(h.chunk.category == "taxes" for h in result.hits)
    assert result.context.startswith("[1] ")
    cleaned, sources = result.cite("Taxes work like this [1][2].")
    assert [s.number for s in sources] == [1, 2]
    assert all(s.url.startswith("https://") for s in sources)
    assert "[1][2]" in cleaned


def test_retriever_drops_hits_below_min_score(tmp_path):
    settings = make_settings()
    store = NumpyStore(tmp_path)
    store.upsert([make_chunk(0)], [[0, 1, 0]])
    r = Retriever(settings, FakeLLM(), store)
    assert not r.retrieve("tax")  # orthogonal vector -> score 0 < min_score
    assert settings.rag.min_score > 0  # so a score of 0 is always filtered out


def _level_store(tmp_path, levels):
    """One chunk per level, all equally similar to the question 'tax'."""
    store = NumpyStore(tmp_path)
    chunks = [make_chunk(i, level=lvl) for i, lvl in enumerate(levels)]
    store.upsert(chunks, [[1, 0, 0.01]] * len(chunks))
    return store


def test_retriever_accepts_category_list(tmp_path):
    store = NumpyStore(tmp_path)
    store.upsert(
        [make_chunk(0, "taxes"), make_chunk(1, "retirement"), make_chunk(2, "debt_credit")],
        [[1, 0, 0.01]] * 3,
    )
    r = Retriever(make_settings(), FakeLLM(), store)
    got = {h.chunk.category for h in r.retrieve("tax", ["taxes", "retirement"]).hits}
    assert got == {"taxes", "retirement"}


def test_retriever_prefers_requested_level(tmp_path):
    store = _level_store(tmp_path, ["beginner", "beginner", "intermediate", "intermediate"])
    r = Retriever(make_settings(), FakeLLM(), store)
    hits = r.retrieve("tax", level="beginner").hits
    assert [h.chunk.level for h in hits] == ["beginner", "beginner"]  # enough, so no widening


def test_retriever_widens_when_too_few_at_level(tmp_path):
    store = _level_store(tmp_path, ["beginner", "intermediate", "intermediate"])
    r = Retriever(make_settings(), FakeLLM(), store)
    hits = r.retrieve("tax", level="beginner").hits
    assert hits[0].chunk.level == "beginner"  # requested level stays first
    assert len(hits) == 3 and len({h.chunk.id for h in hits}) == 3  # no duplicates


def test_retriever_without_level_does_not_filter(tmp_path):
    store = _level_store(tmp_path, ["beginner", "intermediate"])
    r = Retriever(make_settings(), FakeLLM(), store)
    assert len(r.retrieve("tax").hits) == 2


# ---------- citations ----------


def test_check_citations_keeps_valid_and_orders_by_first_use():
    text, cited = check_citations("B [2] then A [1] and again [2].", 3)
    assert text == "B [2] then A [1] and again [2]." and cited == [2, 1]


def test_check_citations_removes_numbers_the_model_never_saw():
    text, cited = check_citations("Fact [7]. Other [1, 9] and [0].", 2)
    assert text == "Fact. Other [1] and." and cited == [1]


def test_check_citations_handles_comma_groups_and_no_citations():
    assert check_citations("See [1,2].", 2) == ("See [1, 2].", [1, 2])
    assert check_citations("No markers here.", 4) == ("No markers here.", [])
    assert check_citations("Anything [1]", 0) == ("Anything", [])


def test_retrieval_cite_returns_section_and_url_only_for_cited_passages():
    hits = [
        SearchHit(make_chunk(0, section="Limits"), 0.9),
        SearchHit(make_chunk(1), 0.8),
        SearchHit(make_chunk(2, section="Rules"), 0.7),
    ]
    r = Retrieval(hits)
    assert "[1] Title 0 - Limits\n" in r.context and "[2] Title 1\n" in r.context
    cleaned, sources = r.cite("Yes [3], and [1], never [5].")
    assert cleaned == "Yes [3], and [1], never."
    assert [(s.number, s.section, s.url) for s in sources] == [
        (3, "Rules", "https://x.gov"),
        (1, "Limits", "https://x.gov"),
    ]
    assert sources[0].label == "Title 2 - Rules"


def _mixed_store(tmp_path, beginner_vecs, intermediate_vecs):
    """Beginner and intermediate chunks with chosen vectors (question 'tax' = [1, 0, 0.01])."""
    store = NumpyStore(tmp_path)
    chunks = [make_chunk(i, level="beginner") for i in range(len(beginner_vecs))]
    chunks += [
        make_chunk(100 + i, level="intermediate", section="Deep dive")
        for i in range(len(intermediate_vecs))
    ]
    store.upsert(chunks, beginner_vecs + intermediate_vecs)
    return store


def test_far_more_relevant_advanced_passage_is_promoted_for_beginners(tmp_path):
    # beginner passages are only loosely related (score ~0.6); the advanced one matches well
    store = _mixed_store(tmp_path, [[0.6, 0.8, 0]] * 3, [[1, 0, 0]])
    r = Retriever(make_settings(), FakeLLM(), store)
    result = r.retrieve("tax", level="beginner")
    assert result.hits[0].chunk.level == "intermediate"  # promoted to the front
    assert [h.chunk.level for h in result.hits[1:]] == ["beginner"] * 3
    assert "(more advanced)" in result.context.split("\n\n")[0]
    assert "(more advanced)" not in result.context.split("\n\n")[1]


def test_similar_scores_do_not_promote_the_other_level(tmp_path):
    store = _mixed_store(tmp_path, [[1, 0, 0]] * 3, [[0.95, 0.05, 0]])  # within the margin
    r = Retriever(make_settings(), FakeLLM(), store)
    result = r.retrieve("tax", level="beginner")
    assert [h.chunk.level for h in result.hits] == ["beginner"] * 3


def test_promotion_is_capped_at_half_of_top_k(tmp_path):
    store = _mixed_store(tmp_path, [[0.6, 0.8, 0]] * 4, [[1, 0, 0]] * 5)
    settings = make_settings()
    r = Retriever(settings, FakeLLM(), store)
    levels = [h.chunk.level for h in r.retrieve("tax", level="beginner").hits]
    assert len(levels) == settings.rag.top_k
    assert levels[: settings.rag.top_k // 2] == ["intermediate"] * (settings.rag.top_k // 2)
    assert "beginner" in levels  # still room for the preferred level


def test_no_labels_without_a_beginner_preference(tmp_path):
    store = _mixed_store(tmp_path, [[0.6, 0.8, 0]], [[1, 0, 0]])
    r = Retriever(make_settings(), FakeLLM(), store)
    assert "(more advanced)" not in r.retrieve("tax").context
    assert r.retrieve("tax").preferred_level is None
