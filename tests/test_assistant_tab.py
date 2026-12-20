"""AI Assistant tab: asking, history, rendering of every answer kind, errors, privacy."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from src.rag.retriever import Source
from src.utils.logging import setup_logging
from src.web_app.components import chat
from src.web_app.pages import assistant
from src.workflow.orchestrator import Response


def page():
    """Script run by AppTest: just the Assistant page."""
    from src.web_app.pages import assistant

    assistant.render()


def make_response(answer="An ETF is a basket [1].", **kw):
    base = dict(
        answer=answer, kind="answer", agents=("finance_qa",), labels=("Finance Q&A",),
        sources=[Source("What is an ETF", "https://example.com/etf", "Intro", 1)],
        data_notes=[], grounded=True, warnings=(), call_id="abc12345",
    )
    base.update(kw)
    return Response(**base)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    setup_logging("INFO", tmp_path / "t.log")
    orch = MagicMock()
    orch.answer.return_value = make_response()
    monkeypatch.setattr(assistant, "get_orchestrator", lambda: orch)
    monkeypatch.setattr(
        assistant, "current_profile", lambda store: None
    )
    monkeypatch.setattr(assistant, "get_profile_store", lambda: None)
    return orch


def run():
    at = AppTest.from_function(page, default_timeout=10).run()
    assert not at.exception
    return at


def ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    return at


def texts(at):
    return " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)


def test_empty_chat_offers_examples_and_no_model_is_called(fake):
    at = run()
    assert [b.label for b in at.button] == list(chat.EXAMPLES)
    assert not fake.answer.called and len(at.chat_message) == 0


def test_a_question_gets_an_answer_with_label_sources_and_reference(fake):
    at = ask(run(), "What is an ETF?")
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    body = texts(at)
    assert "An ETF is a basket [1]." in body and "Answered by Finance Q&A" in body
    assert "Reference: session" in body and "call abc12345" in body
    assert any(e.label.startswith("Sources (1)") for e in at.expander)
    fake.answer.assert_called_once()
    question, history, profile = fake.answer.call_args.args
    assert question == "What is an ETF?" and history == [] and profile is None


def test_examples_disappear_after_the_first_question_and_clear_button_appears(fake):
    at = ask(run(), "What is an ETF?")
    assert [b.label for b in at.button] == ["Clear conversation"]


def test_clicking_an_example_asks_it(fake):
    at = run()
    at.button[0].click().run()
    assert not at.exception
    assert fake.answer.call_args.args[0] == chat.EXAMPLES[0]
    assert len(at.chat_message) == 2


def test_earlier_turns_are_sent_as_history_without_metadata(fake):
    at = ask(run(), "What is MSFT trading at?")
    fake.answer.return_value = make_response("Apple is $200.", agents=("market",),
                                             labels=("Market",), sources=[])
    ask(at, "and Apple?")
    history = fake.answer.call_args.args[1]
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert all(set(m) == {"role", "content"} for m in history)
    assert history[0]["content"] == "What is MSFT trading at?"


def test_history_is_limited_to_the_last_few_messages():
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}", "kind": "x"}
                for i in range(20)]
    out = chat.history_for_model(messages)
    assert len(out) == chat.HISTORY_MESSAGES and out[-1]["content"] == "m19"
    assert chat.history_for_model([{"role": "assistant", "content": ""}]) == []


def test_dollar_signs_are_escaped_so_prices_do_not_become_math(fake):
    fake.answer.return_value = make_response(
        "VTI is $359.80, up from $340.10.", agents=("market",), labels=("Market",),
        sources=[], data_notes=["VTI · Yahoo Finance · as of 14:02 UTC · live"],
    )
    at = ask(run(), "VTI?")
    shown = [m.value for m in at.markdown]
    assert any(r"\$359.80" in v and r"\$340.10" in v for v in shown)
    assert any("Data: VTI" in c.value for c in at.caption)


def test_two_specialists_show_both_labels_and_a_warning_for_a_part_with_no_data(fake):
    fake.answer.return_value = make_response(
        "An ETF is a basket [1]. I couldn't get a price.",
        agents=("finance_qa", "market"), labels=("Finance Q&A", "Market"),
        warnings=("ungrounded:market",),
    )
    at = ask(run(), "ETF and VTI?")
    assert "Answered by Finance Q&A + Market" in texts(at)
    assert any("live market data" in w.value for w in at.warning)


def test_declined_clarify_and_out_of_scope_are_plain_replies(fake):
    for kind, text in [("declined", "I can't tell you whether to buy."),
                       ("clarify", "Which stock?"), ("out_of_scope", "I only cover finance.")]:
        fake.answer.return_value = make_response(text, kind=kind, agents=(), labels=(),
                                                 sources=[])
        at = ask(run(), "hmm")
        assert text in texts(at) and "Answered by" not in texts(at)
        assert not [e for e in at.expander if e.label.startswith("Sources")] and not at.warning


def test_an_error_answer_shows_the_support_reference(fake):
    fake.answer.return_value = make_response("Sorry, something went wrong.", kind="error",
                                             agents=(), labels=(), sources=[])
    at = ask(run(), "anything")
    assert len(at.error) == 1 and "Sorry, something went wrong." in at.error[0].value
    assert any("call abc12345" in c.value for c in at.code)


def test_the_assistant_failing_to_start_shows_a_friendly_error_not_a_crash(monkeypatch, tmp_path):
    setup_logging("INFO", tmp_path / "t.log")

    def boom():
        raise RuntimeError("no api key sk-secret")

    monkeypatch.setattr(assistant, "get_orchestrator", boom)
    monkeypatch.setattr(assistant, "current_profile", lambda store: None)
    monkeypatch.setattr(assistant, "get_profile_store", lambda: None)
    at = ask(run(), "What is an ETF?")
    assert at.error[0].value == assistant.UNAVAILABLE
    assert "sk-secret" not in texts(at) + " ".join(c.value for c in at.code)


def test_the_profile_is_passed_to_the_orchestrator_and_only_the_level_is_shown(monkeypatch, fake):
    profile = SimpleNamespace(id="p1", name="ZorbaTheTester", level="beginner", risk="moderate")
    monkeypatch.setattr(assistant, "current_profile", lambda store: profile)
    at = ask(run(), "What is an ETF?")
    assert fake.answer.call_args.args[2] is profile
    assert "matched to your beginner level" in texts(at)
    assert "ZorbaTheTester" not in texts(at)


def test_clear_conversation_empties_the_chat_and_brings_back_the_examples(fake):
    at = ask(run(), "What is an ETF?")
    at.button[0].click().run()
    assert len(at.chat_message) == 0 and len(at.button) == len(chat.EXAMPLES)


def test_the_last_answer_call_is_remembered_for_the_support_info(fake):
    at = ask(run(), "What is an ETF?")
    assert at.session_state["last_answer_call_id"] == "abc12345"


def test_unsafe_links_are_not_rendered_as_links(fake):
    fake.answer.return_value = make_response(
        sources=[Source("Bad", "javascript:alert(1)", "S", 1)])
    at = ask(run(), "What is an ETF?")
    shown = " ".join(m.value for m in at.markdown)
    assert "javascript:" not in shown and "Bad - S" in shown


def test_logs_have_ids_and_lengths_but_never_the_question(fake, tmp_path):
    ask(run(), "ZZQX secret question")
    log = (tmp_path / "t.log").read_text()
    assert "question submitted chars=20" in log and "answer shown kind=answer" in log
    assert "ZZQX" not in log


def test_identical_data_notes_are_shown_once(fake):
    note = "VTI · Yahoo Finance · as of 14:02 UTC · live"
    fake.answer.return_value = make_response(
        "VTI is $359.80.", agents=("market",), labels=("Market",), sources=[],
        data_notes=[note, note],
    )
    at = ask(run(), "VTI?")
    assert sum("Data: VTI" in c.value for c in at.caption) == 1


def test_the_assistant_uses_the_finsight_icon_and_the_user_keeps_the_default(fake):
    at = ask(run(), "What is an ETF?")
    user, bot = at.chat_message
    # Streamlit serves an image avatar as a media file; the default avatar is not an image.
    assert str(bot.avatar).endswith(".png") and "media" in str(bot.avatar)
    assert not str(user.avatar).endswith(".png")


def test_answers_in_the_chat_carry_no_disclaimer_line(fake):
    from src.core.disclaimer import SHORT_DISCLAIMER, with_disclaimer

    fake.answer.return_value = make_response(with_disclaimer("An ETF is a basket [1]."))
    at = ask(run(), "What is an ETF?")
    assert "An ETF is a basket" in texts(at)
    assert SHORT_DISCLAIMER not in texts(at) and "Not financial advice" not in texts(at)
