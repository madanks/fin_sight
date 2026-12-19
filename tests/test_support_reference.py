"""The user can capture session and call ids from errors, answers and the sidebar."""

import logging

from streamlit.testing.v1 import AppTest


def error_app():
    from src.utils.logging import call_context, session_context
    from src.web_app.components.support import render_error

    with session_context("sess1234"), call_context("call5678"):
        render_error("Boom.")


def answer_app():
    from src.utils.logging import session_context
    from src.web_app.components.support import render_answer_reference

    with session_context("sess1234"):
        render_answer_reference("call9999")
        render_answer_reference("")  # nothing to show without an id


def guarded_app():
    from src.utils.logging import call_context, session_context
    from src.web_app.components.support import guarded

    def broken():
        raise RuntimeError("secret detail the user must not see")

    with session_context("sess1234"), call_context("callabcd"):
        guarded(broken, "page 'Test'")


def debug_app():
    import streamlit as st

    from src.utils.logging import call_context, session_context
    from src.web_app.components.support import LAST_CALL_KEY, render_debug_expander

    st.session_state[LAST_CALL_KEY] = "lastcall"
    with session_context("sess1234"), call_context("callrun1"):
        render_debug_expander()


def test_error_shows_copyable_reference():
    at = AppTest.from_function(error_app).run()
    assert not at.exception
    assert at.error[0].value == "Boom."
    assert at.code[0].value == "session sess1234 · call call5678"


def test_answer_shows_reference_only_with_an_id():
    at = AppTest.from_function(answer_app).run()
    assert [c.value for c in at.caption] == ["Reference: session sess1234 · call call9999"]


def test_unexpected_error_is_friendly_and_logged_with_ids(caplog):
    with caplog.at_level(logging.ERROR, logger="finsight"):
        at = AppTest.from_function(guarded_app).run()
    assert not at.exception
    shown = at.error[0].value + at.code[0].value
    assert "secret detail" not in shown  # no raw exception text for the user
    assert at.code[0].value == "session sess1234 · call callabcd"
    assert any("unhandled error" in r.getMessage() and r.exc_info for r in caplog.records)


def test_debug_info_lists_ids_and_version():
    at = AppTest.from_function(debug_app).run()
    text = at.code[0].value
    assert "session: sess1234" in text
    assert "page run call: callrun1" in text
    assert "last answer call: lastcall" in text
    assert text.startswith("FinSight v")


def empty_debug_app():
    from src.utils.logging import call_context, session_context
    from src.web_app.components.support import render_debug_expander

    with session_context("sess1234"), call_context("callrun1"):
        render_debug_expander()


def test_debug_info_says_so_when_no_question_was_asked():
    at = AppTest.from_function(empty_debug_app).run()
    assert "last answer call: none yet (no question asked)" in at.code[0].value
