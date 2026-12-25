"""Portfolio tab: dashboard numbers, empty state, and changes that only ever make a card."""

import pytest
from streamlit.testing.v1 import AppTest

from src.core.approval import ProposalRegistry
from src.core.disclaimer import PORTFOLIO_DISCLAIMER
from src.core.portfolio import Holding, PortfolioStore
from src.core.profile import Profile
from src.tools.approval_desk import ApprovalDesk
from src.tools.market_types import MarketDataError, Quote
from src.tools.portfolio_service import PortfolioService
from src.utils.logging import setup_logging
from src.web_app.pages import portfolio

ME = Profile("prof-1", "Zorba", "beginner", "moderate")
PRICES = {"VTI": 250.0, "BND": 70.0, "AAPL": 200.0}


class Market:
    def get_quote(self, symbol, allow_backup=True):
        if symbol not in PRICES:
            raise MarketDataError("no data")
        return Quote(symbol, PRICES[symbol], None, "USD", "yfinance", fetched_at=1_800_000_000.0)


def page():
    """Script run by AppTest: just the Portfolio page."""
    from src.web_app.pages import portfolio

    portfolio.render()


@pytest.fixture
def env(monkeypatch, tmp_path):
    setup_logging("INFO", tmp_path / "t.log")
    service = PortfolioService(PortfolioStore(tmp_path / "p.db"), Market(), ProposalRegistry())
    state = {"profile": ME}
    monkeypatch.setattr(portfolio, "get_portfolio_service", lambda: service)
    desk = ApprovalDesk(service.registry, {"portfolio": service})
    monkeypatch.setattr(portfolio, "get_approval_desk", lambda: desk)
    monkeypatch.setattr(portfolio, "current_profile", lambda store: state["profile"])
    monkeypatch.setattr(portfolio, "get_profile_store", lambda: None)
    return service, state, tmp_path


def seed(service, *holdings):
    for h in holdings:
        service.approve(
            service.propose_add("prof-1", h.symbol, h.shares, h.avg_cost, h.asset_class).id,
            "prof-1",
        )


def run():
    at = AppTest.from_function(page, default_timeout=10).run()
    assert not at.exception
    return at


def metrics(at):
    return {m.label: (m.value, m.delta) for m in at.metric}


def texts(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def submit(at, form_button):
    next(b for b in at.button if b.label == form_button).click().run()
    assert not at.exception
    return at


def test_no_profile_asks_for_one_and_shows_nothing_else(env):
    _, state, _ = env
    state["profile"] = None
    at = run()
    assert any("Choose or create a profile" in i.value for i in at.info)
    assert not at.metric and PORTFOLIO_DISCLAIMER in texts(at)


def test_an_empty_portfolio_offers_to_start(env):
    service, _, _ = env
    at = run()
    assert any("portfolio is empty" in i.value for i in at.info) and not at.metric
    submit(at, "Load the sample portfolio")
    assert len(at.session_state["portfolio_cards"]) == 1
    assert service.holdings("prof-1") == []  # a card only: nothing saved
    assert any(b.label == "Approve" for b in at.button)


def test_the_dashboard_shows_the_figures_from_the_analysis(env):
    service, _, _ = env
    seed(service, Holding("VTI", 10, 200), Holding("BND", 5, 80, "bond"))
    at = run()
    m = metrics(at)
    assert m["Total value"][0] == "$2,850.00"
    assert m["Total gain"] == ("+$450.00", "+18.75%")  # value 2850 vs cost 2400
    assert m["Holdings"][0] == "2"
    assert m["Largest holding"] == ("VTI", "88% of value")
    text = texts(at)
    assert "VTI is 88% of the portfolio's value" in text and "not recommendations" in text
    assert "Prices: Yahoo Finance" in text and "(BND, VTI)" in text
    assert PORTFOLIO_DISCLAIMER in text
    assert len(at.dataframe[0].value) == 2 and not at.warning


def test_a_loss_is_shown_with_a_minus(env):
    service, _, _ = env
    seed(service, Holding("VTI", 10, 300))
    assert metrics(run())["Total gain"] == ("-$500.00", "-16.67%")


def test_an_unpriced_holding_is_flagged_and_left_out(env):
    service, _, _ = env
    seed(service, Holding("VTI", 10, 200), Holding("ZZZZ", 3, 10))
    at = run()
    assert any("No price was available for ZZZZ" in w.value for w in at.warning)
    assert metrics(at)["Total value"][0] == "$2,500.00"
    assert len(at.dataframe[0].value) == 2


def test_another_profiles_holdings_are_not_shown(env):
    service, state, _ = env
    seed(service, Holding("VTI", 10, 200))
    state["profile"] = Profile("prof-2", "Sam", "beginner", "moderate")
    assert not run().metric


# ---------- changes make cards, never saves ----------


def fill(at, action, symbol, shares=0.0, cost=0.0):
    at.radio[0].set_value(action)
    at.text_input[0].set_value(symbol)
    at.number_input[0].set_value(shares)
    at.number_input[1].set_value(cost)
    return submit(at, "Prepare change")


def test_adding_a_holding_makes_a_card_and_saves_nothing_until_approved(env):
    service, _, _ = env
    at = fill(run(), "Add shares", "vti", 10, 250)
    card = at.session_state["portfolio_cards"][0]
    assert card["lines"] == ["Add VTI: 10 shares at $250.00"] and card["status"] == "pending"
    assert service.holdings("prof-1") == []
    submit(at, "Approve")
    assert [h.symbol for h in service.holdings("prof-1")] == ["VTI"]
    assert metrics(at)["Total value"][0] == "$2,500.00"  # the dashboard updated
    assert not any(b.label == "Approve" for b in at.button)


def test_reject_leaves_the_portfolio_alone(env):
    service, _, _ = env
    seed(service, Holding("VTI", 10, 200))
    at = fill(run(), "Add shares", "AAPL", 1, 100)
    submit(at, "Reject")
    assert [h.symbol for h in service.holdings("prof-1")] == ["VTI"]
    assert any("Rejected. Nothing was changed." in c.value for c in at.caption)


def test_change_and_remove_cards(env):
    service, _, _ = env
    seed(service, Holding("VTI", 10, 200))
    at = fill(run(), "Change a holding", "VTI", 4)
    assert at.session_state["portfolio_cards"][0]["lines"] == [
        "Update VTI: 10 shares at $200.00 → 4 shares at $200.00"]
    at = fill(at, "Remove a holding", "VTI")
    assert at.session_state["portfolio_cards"][0]["lines"] == ["Remove VTI: 10 shares"]
    assert service.holdings("prof-1")[0].shares == 10


@pytest.mark.parametrize("action,symbol,shares,message", [
    ("Add shares", "VTI; DROP", 1, "ticker"),
    ("Add shares", "VTI", 0, "shares"),
    ("Remove a holding", "AAPL", 0, "not in your portfolio"),
    ("Change a holding", "AAPL", 3, "not in your portfolio"),
])
def test_a_bad_change_shows_a_message_and_makes_no_card(env, action, symbol, shares, message):
    service, _, _ = env
    seed(service, Holding("VTI", 10, 200))
    at = fill(run(), action, symbol, shares, 10)
    assert any(message in e.value.lower() for e in at.error), [e.value for e in at.error]
    assert "portfolio_cards" not in at.session_state or not at.session_state["portfolio_cards"]
    assert len(service.registry) == 0


def test_a_changed_proposal_cannot_be_approved_after_the_portfolio_moved(env):
    service, _, _ = env
    at = fill(run(), "Add shares", "VTI", 10, 250)
    other = service.propose_add("prof-1", "VTI", 99, 1)
    service.approve(other.id, "prof-1")
    submit(at, "Approve")
    assert service.holdings("prof-1")[0].shares == 99
    assert any("changed after this suggestion" in w.value for w in at.warning)


def test_logs_have_counts_but_no_symbols_or_amounts(env):
    service, _, tmp = env
    seed(service, Holding("ZQXV", 4321.5, 8765.25))
    PRICES["ZQXV"] = 1.0
    try:
        run()
    finally:
        PRICES.pop("ZQXV")
    log = (tmp / "t.log").read_text()
    assert "portfolio shown holdings=1 unpriced=0" in log
    for private in ("ZQXV", "4321", "8765"):
        assert private not in log, private


def test_a_csv_file_becomes_a_pending_proposal_like_any_other_change(env):
    service, _, _ = env
    proposal = portfolio._csv_proposal(service, "prof-1", b"symbol,shares,avg_cost\nVTI,2,100\n")
    assert len(service.registry) == 1 and service.holdings("prof-1") == []
    assert [c.symbol for c in proposal.changes] == ["VTI"]
