from unittest.mock import MagicMock

import yaml

from src.agents.qa_agent import ERROR_ANSWER, NO_CONTEXT_ANSWER, QAAgent
from src.core.config import CONFIG_PATH, build_settings
from src.core.disclaimer import SHORT_DISCLAIMER
from src.rag.chunker import Chunk
from src.rag.retriever import Retrieval
from src.rag.vector_store import SearchHit


def settings():
    return build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})


def hit(article_id="roth-ira", title="Roth IRA basics", score=0.8):
    chunk = Chunk(
        id=f"{article_id}-0",
        article_id=article_id,
        title=title,
        category="retirement",
        level="beginner",
        source_url=f"https://example.com/{article_id}",
        text="A Roth IRA is funded with after-tax money.",
    )
    return SearchHit(chunk=chunk, score=score)


def make_agent(hits, reply="A Roth IRA uses after-tax money [1]."):
    llm = MagicMock()
    llm.complete.return_value = reply
    retriever = MagicMock()
    retriever.retrieve.return_value = Retrieval(hits)
    return QAAgent(settings(), llm=llm, retriever=retriever), llm, retriever


def test_grounded_answer_has_sources_and_disclaimer():
    agent, llm, _ = make_agent([hit(), hit("ira-limits", "IRA limits")])
    res = agent.answer("What is a Roth IRA?")
    assert res.grounded and res.error is None
    assert SHORT_DISCLAIMER in res.answer
    assert [(s.number, s.title) for s in res.sources] == [(1, "Roth IRA basics")]  # only [1] cited
    prompt = llm.complete.call_args.args[0][-1]["content"]
    assert "[1] Roth IRA basics" in prompt and "What is a Roth IRA?" in prompt


def test_history_is_passed_between_system_and_question():
    agent, llm, _ = make_agent([hit()])
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    agent.answer("And a Roth?", history=history)
    msgs = llm.complete.call_args.args[0]
    assert msgs[0]["role"] == "system" and msgs[1:3] == history


def test_no_hits_skips_llm():
    agent, llm, _ = make_agent([])
    res = agent.answer("Who won the football?")
    assert not res.grounded and NO_CONTEXT_ANSWER in res.answer
    llm.complete.assert_not_called()


def test_invalid_input_returns_error_without_retrieval():
    agent, _, retriever = make_agent([hit()])
    res = agent.answer("   ")
    assert res.error and not res.grounded
    retriever.retrieve.assert_not_called()


def test_backend_failure_returns_safe_message():
    agent, llm, _ = make_agent([hit()])
    llm.complete.side_effect = RuntimeError("boom")
    res = agent.answer("What is a Roth IRA?")
    assert res.answer == ERROR_ANSWER and res.error == ERROR_ANSWER


def test_category_forwarded_to_retriever():
    agent, _, retriever = make_agent([hit()])
    agent.answer("What is a Roth IRA?", category="retirement")
    retriever.retrieve.assert_called_once_with("What is a Roth IRA?", "retirement")


def test_invented_citations_are_removed_and_not_listed():
    agent, _, _ = make_agent([hit()], reply="Roth uses after-tax money [1][4].")
    res = agent.answer("What is a Roth IRA?")
    assert "[4]" not in res.answer and "[1]" in res.answer
    assert [s.number for s in res.sources] == [1]


def test_answer_without_citations_lists_no_sources():
    agent, _, _ = make_agent([hit()], reply="Roth uses after-tax money.")
    res = agent.answer("What is a Roth IRA?")
    assert res.grounded and res.sources == []
