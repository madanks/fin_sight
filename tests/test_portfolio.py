"""Portfolio storage, the approval gate, analysis and the service that proposes changes."""

import threading

import pytest

from src.core.approval import (
    ApprovalError,
    ApprovedProposal,
    Change,
    ProposalRegistry,
)
from src.core.portfolio import (
    MAX_HOLDINGS,
    Holding,
    PortfolioError,
    PortfolioStore,
    clean_holding,
    parse_holdings_csv,
)
from src.tools.market_types import MarketDataError, Quote
from src.tools.portfolio_analysis import analyze
from src.tools.portfolio_service import PortfolioService, describe

ME, OTHER = "profile-me", "profile-other"


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


class FakeMarket:
    def __init__(self, prices=None):
        self.prices = prices or {}
        self.calls = []

    def get_quote(self, symbol, allow_backup=True):
        self.calls.append((symbol, allow_backup))
        if symbol not in self.prices:
            raise MarketDataError("no data")
        return Quote(
            symbol, self.prices[symbol], None, "USD", "yfinance", fetched_at=1_800_000_000.0
        )


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def svc(tmp_path, clock):
    market = FakeMarket({"VTI": 250.0, "BND": 70.0, "AAPL": 200.0})
    return PortfolioService(
        PortfolioStore(tmp_path / "p.db"), market, ProposalRegistry(clock=clock)
    )


def save(svc, profile, *holdings):
    """Put holdings in the store through the proper door: propose, then approve."""
    for h in holdings:
        p = svc.propose_add(profile, h.symbol, h.shares, h.avg_cost, h.asset_class)
        svc.approve(p.id, profile)


# ---------- validation ----------


def test_a_holding_is_cleaned_and_validated():
    h = clean_holding(" vti ", "10", "$250.50", "STOCK", "  Total  Market ")
    assert (h.symbol, h.shares, h.avg_cost, h.asset_class, h.name) == (
        "VTI", 10.0, 250.5, "stock", "Total Market")


@pytest.mark.parametrize("args", [
    ("", 1, 1), ("TOOLONGSYMBOL", 1, 1), ("VTI", 0, 1), ("VTI", -5, 1), ("VTI", "abc", 1),
    ("VTI", float("nan"), 1), ("VTI", 1e12, 1), ("VTI", 1, -1), ("VTI", 1, "x"),
    ("VTI", True, 1), ("VTI", 1, 1, "crypto"), (None, 1, 1),
])
def test_bad_holdings_are_rejected_with_a_friendly_message(args):
    with pytest.raises(PortfolioError) as exc:
        clean_holding(*args)
    assert str(exc.value) and "Traceback" not in str(exc.value)


def test_csv_import_parses_and_names_the_bad_row():
    ok = parse_holdings_csv("symbol,shares,avg_cost\nvti,10,250\nBND,5,70\n")
    assert [h.symbol for h in ok] == ["VTI", "BND"]
    with pytest.raises(PortfolioError, match="Row 3"):
        parse_holdings_csv("symbol,shares,avg_cost\nVTI,10,250\nBND,-5,70\n")
    with pytest.raises(PortfolioError, match="appears twice"):
        parse_holdings_csv("symbol,shares,avg_cost\nVTI,1,1\nVTI,2,2\n")
    with pytest.raises(PortfolioError, match="missing: avg_cost"):
        parse_holdings_csv("symbol,shares\nVTI,1\n")
    for bad in ("", "   ", None, "x" * 30_000, "symbol,shares,avg_cost\n"):
        with pytest.raises(PortfolioError):
            parse_holdings_csv(bad)


# ---------- the approval gate ----------


def test_nothing_is_saved_when_a_change_is_only_proposed(svc):
    svc.propose_add(ME, "VTI", 10, 250)
    assert svc.store.list(ME) == []


def test_approving_saves_exactly_the_proposal_and_only_once(svc):
    p = svc.propose_add(ME, "VTI", 10, 250)
    result = svc.approve(p.id, ME)
    assert result.changed == 1 and "Saved" in result.message
    assert svc.store.list(ME) == [Holding("VTI", 10.0, 250.0, "stock", "")]
    with pytest.raises(ApprovalError, match="no longer available"):
        svc.approve(p.id, ME)  # a second approval does nothing
    assert len(svc.store.list(ME)) == 1


def test_rejecting_saves_nothing_and_the_proposal_is_gone(svc):
    p = svc.propose_add(ME, "VTI", 10, 250)
    svc.reject(p.id, ME)
    assert svc.store.list(ME) == []
    with pytest.raises(ApprovalError):
        svc.approve(p.id, ME)


def test_another_profile_cannot_approve_or_reject_my_proposal(svc):
    p = svc.propose_add(ME, "VTI", 10, 250)
    for action in (svc.approve, svc.reject):
        with pytest.raises(ApprovalError):
            action(p.id, OTHER)
    svc.approve(p.id, ME)  # still pending for its owner, and works
    assert svc.store.list(OTHER) == [] and len(svc.store.list(ME)) == 1


@pytest.mark.parametrize("bad_id", ["", "nope", None, 123, "../x", "a" * 500])
def test_unknown_or_malformed_proposal_ids_are_refused(svc, bad_id):
    with pytest.raises(ApprovalError):
        svc.approve(bad_id, ME)


def test_a_proposal_expires(svc, clock):
    p = svc.propose_add(ME, "VTI", 10, 250)
    clock.now += 31 * 60
    with pytest.raises(ApprovalError, match="expired"):
        svc.approve(p.id, ME)
    assert svc.store.list(ME) == []


def test_the_store_refuses_anything_that_is_not_an_approved_proposal(svc):
    p = svc.propose_add(ME, "VTI", 10, 250)
    with pytest.raises(TypeError):
        svc.store.apply_approved(p)  # a plain proposal
    with pytest.raises(TypeError):
        svc.store.apply_approved({"profile_id": ME})  # anything else
    with pytest.raises(TypeError):
        ApprovedProposal(p)  # cannot be built by hand
    with pytest.raises(TypeError):
        ApprovedProposal(p, object())
    assert svc.store.list(ME) == []


def test_a_proposal_is_refused_if_the_portfolio_changed_after_it_was_made(svc):
    first = svc.propose_add(ME, "VTI", 10, 250)
    second = svc.propose_add(ME, "VTI", 5, 260)
    svc.approve(first.id, ME)
    with pytest.raises(ApprovalError, match="changed after this suggestion"):
        svc.approve(second.id, ME)  # made when VTI did not exist
    assert svc.store.get(ME, "VTI").shares == 10


def test_all_changes_in_a_proposal_save_together_or_not_at_all(svc):
    save(svc, ME, Holding("VTI", 10, 250))
    proposal = svc.propose_import(ME, [Holding("AAPL", 5, 150), Holding("VTI", 12, 250)], "x")
    # something else changes VTI before the approval
    svc.approve(svc.propose_set(ME, "VTI", 99).id, ME)
    with pytest.raises(ApprovalError):
        svc.approve(proposal.id, ME)
    assert [h.symbol for h in svc.store.list(ME)] == ["VTI"]  # AAPL was not added either


def test_only_the_newest_few_pending_proposals_per_profile_are_kept(svc):
    ids = [svc.propose_add(ME, "VTI", 1, 1).id for _ in range(8)]
    assert [bool(svc.registry.pending(i, ME)) for i in ids] == [False] * 3 + [True] * 5
    assert svc.propose_add(OTHER, "VTI", 1, 1) and len(svc.registry) == 6  # per profile


def test_a_registry_given_to_the_service_is_the_one_it_uses(tmp_path):
    registry = ProposalRegistry()
    service = PortfolioService(PortfolioStore(tmp_path / "p.db"), FakeMarket(), registry)
    service.propose_add(ME, "VTI", 1, 1)
    assert len(registry) == 1 and service.registry is registry


def test_two_threads_approving_the_same_proposal_save_it_once(svc):
    p = svc.propose_add(ME, "VTI", 10, 250)
    outcomes = []

    def go():
        try:
            outcomes.append(svc.approve(p.id, ME).changed)
        except ApprovalError:
            outcomes.append("refused")

    threads = [threading.Thread(target=go) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert outcomes.count(1) == 1 and outcomes.count("refused") == 5
    assert svc.store.get(ME, "VTI").shares == 10


# ---------- proposals ----------


def test_adding_to_a_holding_blends_the_average_cost_in_python(svc):
    save(svc, ME, Holding("VTI", 10, 200))
    p = svc.propose_add(ME, "vti", 10, 300)
    after = p.changes[0].after
    assert after.shares == 20 and after.avg_cost == 250.0
    assert "you will hold 20" in p.title


def test_set_and_remove_need_an_existing_holding(svc):
    for call in (lambda: svc.propose_set(ME, "VTI", 5), lambda: svc.propose_remove(ME, "VTI")):
        with pytest.raises(PortfolioError, match="not in your portfolio"):
            call()
    save(svc, ME, Holding("VTI", 10, 200))
    with pytest.raises(PortfolioError, match="already has those numbers"):
        svc.propose_set(ME, "VTI", 10, 200)
    svc.approve(svc.propose_remove(ME, "VTI").id, ME)
    assert svc.store.list(ME) == []


def test_the_sample_portfolio_loads_only_into_an_empty_one(svc):
    p = svc.propose_sample(ME)
    assert len(p.changes) == 7
    svc.approve(p.id, ME)
    with pytest.raises(PortfolioError, match="empty portfolio"):
        svc.propose_sample(ME)


def test_an_import_that_changes_nothing_is_refused_and_holdings_not_listed_stay(svc):
    save(svc, ME, Holding("VTI", 10, 250), Holding("BND", 5, 70, "bond"))
    with pytest.raises(PortfolioError, match="already in your portfolio"):
        svc.propose_csv(ME, "symbol,shares,avg_cost\nVTI,10,250\n")
    svc.approve(svc.propose_csv(ME, "symbol,shares,avg_cost\nAAPL,3,150\n").id, ME)
    assert {h.symbol for h in svc.store.list(ME)} == {"VTI", "BND", "AAPL"}


def test_the_holding_limit_is_enforced_when_proposing_and_when_saving(svc):
    rows = "symbol,shares,avg_cost\n" + "\n".join(f"A{c},1,1" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    rows += "\n" + "\n".join(f"B{c},1,1" for c in "ABCDEFGHIJKLMNOPQRSTUVWX")
    svc.approve(svc.propose_csv(ME, rows).id, ME)
    assert len(svc.store.list(ME)) == MAX_HOLDINGS
    with pytest.raises(PortfolioError, match="at most"):
        svc.propose_add(ME, "VTI", 1, 1)


def test_portfolios_are_separate_per_profile(svc):
    save(svc, ME, Holding("VTI", 10, 250))
    assert svc.store.list(OTHER) == []
    assert svc.propose_remove(ME, "VTI") and svc.registry.pending is not None
    with pytest.raises(PortfolioError):
        svc.propose_remove(OTHER, "VTI")


def test_describe_gives_plain_lines_for_the_card(svc):
    save(svc, ME, Holding("VTI", 10, 200), Holding("BND", 5, 70, "bond"))
    p = svc.propose_import(
        ME, [Holding("AAPL", 3, 150), Holding("VTI", 12, 210)], "your file")
    lines = describe(p)
    assert "Add AAPL: 3 shares at $150.00" in lines
    assert any(line.startswith("Update VTI: 10 shares at $200.00 → 12 shares at $210.00")
               for line in lines)
    assert describe(svc.propose_remove(ME, "BND")) == ["Remove BND: 5 shares"]


# ---------- valuation and analysis ----------


def test_value_uses_live_prices_without_the_budgeted_backup(svc):
    save(svc, ME, Holding("VTI", 10, 200), Holding("ZZZ", 4, 10))
    v = svc.value(ME)
    assert all(allow is False for _, allow in svc._market.calls)  # never the budgeted backup
    assert v.analysis.unpriced == ["ZZZ"] and v.analysis.total_value == 2500.0
    assert len(v.data_notes) == 1 and v.data_notes[0].startswith("VTI · Yahoo Finance")


def test_analysis_numbers_and_observations():
    holdings = [Holding("VTI", 10, 200), Holding("AAPL", 10, 100, "stock"),
                Holding("BND", 10, 80, "bond")]
    a = analyze(holdings, {"VTI": 300.0, "AAPL": 100.0, "BND": 70.0})
    assert a.total_value == 4700.0 and a.total_cost == 3800.0 and a.gain == 900.0
    assert round(a.gain_percent, 2) == 23.68
    vti = a.positions[0]
    assert vti.value == 3000.0 and vti.gain == 1000.0 and round(vti.weight, 4) == 0.6383
    assert round(a.allocation["stock"], 4) == 0.8511 and round(a.allocation["bond"], 4) == 0.1489
    text = " ".join(a.observations)
    assert "VTI is 64% of the portfolio's value" in text
    assert "only 3 holdings" in text and "no bond holdings" not in text
    assert "should" not in text.lower() and "buy" not in text.lower()


def test_analysis_edge_cases():
    empty = analyze([], {})
    assert empty.total_value == 0 and empty.gain_percent is None and empty.observations == []
    free = analyze([Holding("X", 5, 0.0)], {"X": 10.0})  # a gift: zero cost
    assert free.total_value == 50.0 and free.positions[0].gain_percent is None
    none_priced = analyze([Holding("X", 5, 10)], {})
    assert none_priced.total_value == 0 and none_priced.allocation == {}
    assert "No price was available for X" in " ".join(none_priced.observations)
    no_bonds = analyze([Holding(s, 1, 1) for s in "ABCDEF"], dict.fromkeys("ABCDEF", 10.0))
    assert "The portfolio has no bond holdings." in no_bonds.observations
