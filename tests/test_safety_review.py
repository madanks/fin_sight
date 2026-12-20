"""Safety review: every screen carries its educational disclaimer, even when it fails.

The sidebar footer is on every page; these tests check the page itself, in the normal state
and in the states that used to skip it (no profile, a service that will not start).
"""

from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from src.core.disclaimer import (
    FULL_DISCLAIMER,
    GOALS_DISCLAIMER,
    MARKET_DISCLAIMER,
    PORTFOLIO_DISCLAIMER,
)
from src.core.profile import Profile
from src.utils.logging import setup_logging
from src.web_app.pages import assistant, goals, markets, portfolio

ME = Profile("prof-1", "Zorba", "beginner", "moderate")


def assistant_page():
    from src.web_app.pages import assistant

    assistant.render()


def markets_page():
    from src.web_app.pages import markets

    markets.render()


def portfolio_page():
    from src.web_app.pages import portfolio

    portfolio.render()


def goals_page():
    from src.web_app.pages import goals

    goals.render()


def onboarding_page():
    from src.core.profile import ProfileStore
    from src.web_app.components.onboarding import render_onboarding

    render_onboarding(ProfileStore.__new__(ProfileStore))


def captions(at):
    return " ".join(c.value for c in at.caption)


def show(fn):
    at = AppTest.from_function(fn, default_timeout=10).run()
    assert not at.exception
    return at


def boom():
    raise RuntimeError("secret internals")


@pytest.fixture(autouse=True)
def quiet(monkeypatch, tmp_path):
    setup_logging("INFO", tmp_path / "t.log")
    monkeypatch.setattr(assistant, "get_orchestrator", lambda: MagicMock())
    monkeypatch.setattr(assistant, "current_profile", lambda store: None)
    monkeypatch.setattr(assistant, "get_profile_store", lambda: None)
    for mod in (portfolio, goals):
        monkeypatch.setattr(mod, "current_profile", lambda store: ME)
        monkeypatch.setattr(mod, "get_profile_store", lambda: None)


def test_the_assistant_page_shows_the_educational_notice_before_any_question():
    assert FULL_DISCLAIMER in captions(show(assistant_page))


def test_the_onboarding_page_shows_the_educational_notice():
    assert FULL_DISCLAIMER in captions(show(onboarding_page))


def test_markets_shows_its_disclaimer_on_first_visit():
    assert MARKET_DISCLAIMER in captions(show(markets_page))


def test_markets_shows_its_disclaimer_when_market_data_cannot_start(monkeypatch):
    monkeypatch.setattr(markets, "get_market_data", boom)
    at = AppTest.from_function(markets_page, default_timeout=10).run()
    at.session_state["markets_last"] = ("VTI", "1Y")
    at.run()
    assert not at.exception
    assert at.error and MARKET_DISCLAIMER in captions(at)
    assert "secret" not in captions(at) + at.error[0].value


def test_portfolio_shows_its_disclaimer_without_a_profile(monkeypatch):
    monkeypatch.setattr(portfolio, "current_profile", lambda store: None)
    assert PORTFOLIO_DISCLAIMER in captions(show(portfolio_page))


def test_portfolio_shows_its_disclaimer_when_the_service_cannot_start(monkeypatch):
    monkeypatch.setattr(portfolio, "get_portfolio_service", boom)
    at = show(portfolio_page)
    assert at.error and PORTFOLIO_DISCLAIMER in captions(at)
    assert "secret" not in captions(at) + at.error[0].value


def test_goals_shows_its_disclaimer_without_a_profile(monkeypatch):
    monkeypatch.setattr(goals, "current_profile", lambda store: None)
    assert GOALS_DISCLAIMER in captions(show(goals_page))


def test_goals_shows_its_disclaimer_when_the_service_cannot_start(monkeypatch):
    monkeypatch.setattr(goals, "get_goal_service", boom)
    at = show(goals_page)
    assert at.error and GOALS_DISCLAIMER in captions(at)
    assert "secret" not in captions(at) + at.error[0].value
