"""Goals: the maths, validation, the store's approval gate, proposals and the approval desk."""

import threading
from datetime import date

import pytest

from src.core.approval import ApprovalError, ApprovedProposal, ProposalRegistry
from src.core.goal_math import (
    GoalMathError,
    future_value,
    months_to_reach,
    project,
    required_monthly,
)
from src.core.goals import MAX_GOALS, GoalError, GoalStore, add_years, clean_goal
from src.core.portfolio import PortfolioError, PortfolioStore
from src.tools.approval_desk import ApprovalDesk
from src.tools.goal_service import GoalService, calculate, describe
from src.tools.portfolio_service import PortfolioService

TODAY = date(2026, 1, 15)
ME, OTHER = "prof-1", "prof-2"


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def svc(tmp_path):
    return GoalService(GoalStore(tmp_path / "g.db"), ProposalRegistry(clock=Clock()))


def save(svc, name="House", target=50_000, years=10, current=5000, monthly=300, rate=6,
         profile=ME):
    p = svc.propose_save(profile, name, target, years, current, monthly, rate, today=TODAY)
    svc.approve(p.id, profile)
    return p


# ---------- maths ----------


def test_future_value_matches_the_closed_form():
    assert future_value(5000, 300, 6, 120) == pytest.approx(58261, abs=1)
    assert future_value(0, 100, 0, 12) == 1200
    assert future_value(1000, 0, 0, 5) == 1000
    assert future_value(1000, 50, 6, 0) == 1000
    # 1000 at 12% a year, monthly compounding, one year: 1000 * 1.01**12
    assert future_value(1000, 0, 12, 12) == pytest.approx(1126.825, abs=1e-3)
    # 100 a month at 12%, one year: 100 * (1.01**12 - 1) / 0.01
    assert future_value(0, 100, 12, 12) == pytest.approx(1268.25, abs=1e-2)


def test_required_monthly_is_the_inverse_of_future_value():
    for rate in (0, 4, 6, 8):
        need = required_monthly(50_000, 5000, rate, 120)
        assert future_value(5000, need, rate, 120) == pytest.approx(50_000, abs=0.01)


def test_nothing_is_needed_when_the_current_amount_already_reaches_it():
    assert required_monthly(10_000, 20_000, 6, 60) == 0
    assert required_monthly(10_000, 10_000, 0, 60) == 0


def test_months_to_reach():
    assert months_to_reach(1000, 0, 100, 0) == 10
    assert months_to_reach(1000, 2000, 0, 0) == 0
    assert months_to_reach(1000, 0, 0, 0) is None  # never
    assert months_to_reach(100_000, 0, 500, 6) < months_to_reach(100_000, 0, 500, 0)


def test_projection_has_ordered_low_base_high_cases_and_a_yearly_series():
    p = project(50_000, 5000, 300, 120, 6)
    low, base, high = p.scenarios
    assert (low.annual_rate, base.annual_rate, high.annual_rate) == (4, 6, 8)
    assert low.projected < base.projected < high.projected
    assert p.required_monthly_low > p.required_monthly_base > p.required_monthly_high
    assert p.saved_without_growth == 5000 + 300 * 120 < base.projected
    assert p.on_track and base.gap < 0
    assert [y[0] for y in p.yearly] == list(range(11))
    assert p.yearly[0][1:] == (5000, 5000, 5000) and p.yearly[-1][2] == pytest.approx(
        base.projected)


def test_a_plan_that_falls_short_is_not_on_track():
    p = project(100_000, 0, 100, 60, 6)
    assert not p.on_track and p.scenarios[1].gap > 0 and p.required_monthly_base > 100


def test_a_past_or_zero_horizon_is_refused():
    for months in (0, -3):
        with pytest.raises(GoalMathError):
            project(1000, 0, 10, months, 6)
        with pytest.raises(GoalMathError):
            required_monthly(1000, 0, 6, months)


# ---------- validation ----------


@pytest.mark.parametrize("kwargs", [
    dict(name="", target_amount=1000, years=5),
    dict(name="x" * 41, target_amount=1000, years=5),
    dict(name="G", target_amount=0, years=5),
    dict(name="G", target_amount=-5, years=5),
    dict(name="G", target_amount=2e9, years=5),
    dict(name="G", target_amount="lots", years=5),
    dict(name="G", target_amount=float("nan"), years=5),
    dict(name="G", target_amount=True, years=5),
    dict(name="G", target_amount=1000, years=0),
    dict(name="G", target_amount=1000, years=0.1),
    dict(name="G", target_amount=1000, years=61),
    dict(name="G", target_amount=1000, years=5, current_amount=-1),
    dict(name="G", target_amount=1000, years=5, monthly_contribution=-1),
    dict(name="G", target_amount=1000, years=5, annual_return=40),
    dict(name="G", target_amount=1000, years=5, annual_return=-20),
])
def test_bad_goal_inputs_are_refused_with_a_message(kwargs):
    with pytest.raises(GoalError) as exc:
        clean_goal(**kwargs)
    assert str(exc.value) and "Traceback" not in str(exc.value)


def test_a_clean_goal_gets_a_target_date_and_tidy_numbers():
    g = clean_goal("  House   deposit ", "$50,000", 10, "5,000", "300.456", 6, TODAY)
    assert (g.name, g.target_amount, g.current_amount, g.monthly_contribution) == (
        "House deposit", 50_000.0, 5000.0, 300.46)
    assert g.target_date == "2036-01-15" and g.months_left(TODAY) == 120
    assert g.key == "house deposit"
    assert add_years(date(2026, 1, 31), 0.5) == date(2026, 7, 28)


# ---------- the approval gate ----------


def test_a_proposal_saves_nothing_until_approved(svc):
    p = svc.propose_save(ME, "House", 50_000, 10, 5000, 300, 6, today=TODAY)
    assert svc.goals(ME) == [] and len(svc.registry) == 1
    assert p.kind == "goals" and svc.registry.pending(p.id, ME)
    svc.approve(p.id, ME)
    assert [g.name for g in svc.goals(ME)] == ["House"]
    with pytest.raises(ApprovalError):
        svc.approve(p.id, ME)  # only once


def test_reject_and_other_profiles_and_expiry(svc):
    p = svc.propose_save(ME, "House", 50_000, 10, today=TODAY)
    with pytest.raises(ApprovalError):
        svc.approve(p.id, OTHER)
    svc.reject(p.id, ME)
    assert svc.goals(ME) == []
    q = svc.propose_save(ME, "House", 50_000, 10, today=TODAY)
    svc.registry._clock.now += 31 * 60
    with pytest.raises(ApprovalError, match="no longer available"):
        svc.approve(q.id, ME)
    assert svc.goals(ME) == []


def test_the_store_refuses_anything_that_was_not_approved(svc):
    p = svc.propose_save(ME, "House", 50_000, 10, today=TODAY)
    with pytest.raises(TypeError):
        svc.store.apply_approved(p)
    with pytest.raises(TypeError):
        ApprovedProposal(p)  # cannot be built by hand
    assert svc.goals(ME) == []


def test_a_goal_proposal_cannot_be_applied_by_the_portfolio_store_and_is_not_lost(
        svc, tmp_path):
    p = svc.propose_save(ME, "House", 50_000, 10, today=TODAY)
    portfolio = PortfolioService(PortfolioStore(tmp_path / "p.db"), None, svc.registry)
    with pytest.raises(ApprovalError):
        portfolio.approve(p.id, ME)  # wrong kind: refused without being taken
    assert svc.registry.pending(p.id, ME) is not None
    svc.approve(p.id, ME)
    assert len(svc.goals(ME)) == 1
    # and the other way round
    h = portfolio.propose_add(ME, "VTI", 1, 1)
    with pytest.raises(ApprovalError):
        svc.approve(h.id, ME)
    assert portfolio.registry.pending(h.id, ME) is not None
    approved = portfolio.registry.approve(h.id, ME, kind="portfolio")
    with pytest.raises(GoalError):
        svc.store.apply_approved(approved)
    with pytest.raises(PortfolioError):
        portfolio.store.apply_approved(svc.registry.approve(
            svc.propose_save(ME, "B", 100, 1, today=TODAY).id, ME, kind="goals"))


def test_a_changed_goal_is_not_overwritten_by_an_older_suggestion(svc):
    save(svc)
    older = svc.propose_save(ME, "House", 60_000, 10, 5000, 300, 6, today=TODAY)
    newer = svc.propose_save(ME, "House", 70_000, 10, 5000, 300, 6, today=TODAY)
    svc.approve(newer.id, ME)
    with pytest.raises(ApprovalError, match="changed after this suggestion"):
        svc.approve(older.id, ME)
    assert svc.goals(ME)[0].target_amount == 70_000


def test_two_threads_approving_the_same_proposal_save_it_once(svc):
    p = svc.propose_save(ME, "House", 50_000, 10, today=TODAY)
    results = []

    def go():
        try:
            svc.approve(p.id, ME)
            results.append("ok")
        except ApprovalError:
            results.append("refused")

    threads = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(results) == ["ok"] + ["refused"] * 7 and len(svc.goals(ME)) == 1


# ---------- proposals ----------


def test_goals_are_separate_per_profile_and_names_ignore_case(svc):
    save(svc, "House")
    save(svc, "Trip", 3000, 2, 0, 100, profile=OTHER)
    assert [g.name for g in svc.goals(ME)] == ["House"]
    assert [g.name for g in svc.goals(OTHER)] == ["Trip"]
    p = svc.propose_save(ME, "HOUSE", 60_000, 10, today=TODAY)  # same goal: an update
    assert p.title == "Update the goal 'HOUSE'" and p.changes[0].before.name == "House"


def test_saving_the_same_numbers_again_is_refused(svc):
    save(svc)
    with pytest.raises(GoalError, match="already has those numbers"):
        svc.propose_save(ME, "House", 50_000, 10, 5000, 300, 6, today=TODAY)


def test_remove(svc):
    save(svc)
    p = svc.propose_remove(ME, "house")
    assert svc.goals(ME)
    svc.approve(p.id, ME)
    assert svc.goals(ME) == []
    for bad in ("House", "", None):
        with pytest.raises(GoalError):
            svc.propose_remove(ME, bad)


def test_the_goal_limit(svc):
    for i in range(MAX_GOALS):
        save(svc, f"Goal {i}")
    with pytest.raises(GoalError, match="at most"):
        svc.propose_save(ME, "One too many", 100, 1, today=TODAY)


def test_the_default_return_follows_the_risk_answer(svc):
    for risk, rate in (("conservative", 4), ("moderate", 6), ("growth", 8), (None, 6)):
        p = svc.propose_save(ME, "G", 1000, 1, risk=risk, today=TODAY)
        assert p.changes[0].after.annual_return == rate
        svc.reject(p.id, ME)
    given = svc.propose_save(ME, "G", 1000, 1, annual_return=3, risk="growth", today=TODAY)
    assert given.changes[0].after.annual_return == 3


def test_describe_gives_plain_card_lines(svc):
    p = svc.propose_save(ME, "House", 50_000, 10, 5000, 300, 6, today=TODAY)
    assert describe(p) == [
        "Add 'House': $50,000 by 2036-01-15, $5,000 saved, $300/month, assumed 6% a year"]


def test_status_of_a_saved_goal_and_of_one_whose_date_passed(svc):
    save(svc)
    ok = svc.statuses(ME, TODAY)[0]
    assert ok.projection.on_track and ok.months_to_target_at_current_pace < 120
    later = svc.statuses(ME, date(2040, 1, 1))[0]
    assert later.projection is None and "passed" in later.note


def test_calculate_what_if():
    p = calculate(50_000, 10, 5000, None, None, "growth", TODAY)
    assert p.base_rate == 8 and p.required_monthly_base > 0
    assert calculate(50_000, 10, 0, 300, 6, None, TODAY).monthly == 300
    for bad in (dict(target_amount=0, years=5), dict(target_amount=1000, years=0)):
        with pytest.raises(GoalError):
            calculate(**bad)


# ---------- the approval desk ----------


def test_the_desk_sends_each_card_to_the_service_that_owns_it(svc, tmp_path):
    portfolio = PortfolioService(PortfolioStore(tmp_path / "p.db"), None, svc.registry)
    desk = ApprovalDesk(svc.registry, {"portfolio": portfolio, "goals": lambda: svc})
    g = svc.propose_save(ME, "House", 50_000, 10, today=TODAY)
    h = portfolio.propose_add(ME, "VTI", 2, 100)
    assert desk.approve(g.id, ME).message.startswith("Saved: Save the goal")
    assert desk.approve(h.id, ME).message.startswith("Saved: Add 2 shares")
    assert [x.name for x in svc.goals(ME)] == ["House"]
    assert [x.symbol for x in portfolio.holdings(ME)] == ["VTI"]
    r = svc.propose_save(ME, "Trip", 1000, 1, today=TODAY)
    desk.reject(r.id, ME)
    assert len(svc.goals(ME)) == 1 and len(svc.registry) == 0


def test_the_desk_refuses_unknown_ids_other_profiles_and_unknown_kinds(svc):
    desk = ApprovalDesk(svc.registry, {"goals": svc})
    p = svc.propose_save(ME, "House", 50_000, 10, today=TODAY)
    for pid, profile in (("nope", ME), (p.id, OTHER), (None, ME)):
        with pytest.raises(ApprovalError):
            desk.approve(pid, profile)
    assert svc.registry.pending(p.id, ME)
    odd = svc.registry.create(ME, "odd", list(p.changes), kind="mystery")
    with pytest.raises(ApprovalError):
        desk.approve(odd.id, ME)
    assert svc.registry.pending(odd.id, ME)  # untouched
