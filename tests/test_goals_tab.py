"""Financial Goals tab: saved goals, projections, the form, the calculator and approval cards."""

from datetime import date

import pytest
from streamlit.testing.v1 import AppTest

from src.core.approval import ProposalRegistry
from src.core.disclaimer import GOALS_DISCLAIMER
from src.core.goals import GoalStore
from src.core.profile import Profile
from src.tools.approval_desk import ApprovalDesk
from src.tools.goal_service import GoalService
from src.utils.logging import setup_logging
from src.web_app.pages import goals

ME = Profile("prof-1", "Zorba", "beginner", "moderate")


def page():
    """Script run by AppTest: just the Goals page."""
    from src.web_app.pages import goals

    goals.render()


@pytest.fixture
def env(monkeypatch, tmp_path):
    setup_logging("INFO", tmp_path / "t.log")
    service = GoalService(GoalStore(tmp_path / "g.db"), ProposalRegistry())
    state = {"profile": ME}
    desk = ApprovalDesk(service.registry, {"goals": service})
    monkeypatch.setattr(goals, "get_goal_service", lambda: service)
    monkeypatch.setattr(goals, "get_approval_desk", lambda: desk)
    monkeypatch.setattr(goals, "current_profile", lambda store: state["profile"])
    monkeypatch.setattr(goals, "get_profile_store", lambda: None)
    return service, state, tmp_path


def seed(service, name="House", target=50_000, years=10, current=5000, monthly=300, rate=6):
    p = service.propose_save("prof-1", name, target, years, current, monthly, rate)
    service.approve(p.id, "prof-1")


def run():
    at = AppTest.from_function(page, default_timeout=10).run()
    assert not at.exception
    return at


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception
    return at


def texts(at):
    return " ".join([m.value for m in at.markdown] + [c.value for c in at.caption])


def set_form(at, name, target, years, current=0.0, monthly=0.0):
    at.text_input(key="goal_name").set_value(name)
    at.number_input(key="goal_target").set_value(target)
    at.number_input(key="goal_years").set_value(years)
    at.number_input(key="goal_current").set_value(current)
    at.number_input(key="goal_monthly").set_value(monthly)
    return click(at, "Prepare goal")


def test_no_profile_still_offers_the_calculator_but_not_saving(env):
    _, state, _ = env
    state["profile"] = None
    at = run()
    assert any("Choose or create a profile" in i.value for i in at.info)
    assert any(e.label == "Try the calculator" for e in at.expander)
    assert not any(b.label == "Prepare goal" for b in at.button)
    assert GOALS_DISCLAIMER in texts(at)


def test_no_saved_goals_says_so_and_opens_the_form(env):
    at = run()
    assert any("no saved goals" in i.value for i in at.info)
    assert any(b.label == "Prepare goal" for b in at.button)


def test_a_saved_goal_shows_its_projection_and_range(env):
    service, _, _ = env
    seed(service)
    at = run()
    m = {x.label: x.value for x in at.metric}
    assert m["Projected (base case)"] == "$58,261"  # 5000 + 300/month for 10 years at 6%
    assert m["Still needed"] == "$0"
    assert m["Monthly needed"] == "$250"  # 249.6: 45k less growth on 5k, at 6% for 10 years
    assert any("base case reaches this goal" in s.value for s in at.success)
    assert "Range: $51,629 at 4% to $65,982 at 8% a year" in texts(at)
    assert "not forecasts" in texts(at) and GOALS_DISCLAIMER in texts(at)


def test_a_goal_that_falls_short_says_by_how_much(env):
    service, _, _ = env
    seed(service, "Big", 100_000, 5, 0, 100, 6)
    at = run()
    assert any("falls $" in w.value and "short" in w.value for w in at.warning)
    assert {x.label: x.value for x in at.metric}["Still needed"] != "$0"


def test_a_goal_whose_date_passed_is_flagged(env):
    service, _, _ = env
    seed(service)
    service.store._connect  # the stored date is fixed; move it into the past directly
    with service.store._connect() as conn:
        conn.execute("UPDATE goals SET target_date = ?", (date(2020, 1, 1).isoformat(),))
    at = run()
    assert any("target date has passed" in w.value for w in at.warning)


def test_another_profiles_goals_are_not_shown(env):
    service, state, _ = env
    seed(service)
    state["profile"] = Profile("prof-2", "Sam", "beginner", "moderate")
    at = run()
    assert not at.metric and any("no saved goals" in i.value for i in at.info)


# ---------- changes make cards, never saves ----------


def test_adding_a_goal_makes_a_card_and_saves_nothing_until_approved(env):
    service, _, _ = env
    at = set_form(run(), "House deposit", 40_000, 6, 2000, 400)
    card = at.session_state["goals_cards"][0]
    assert card["status"] == "pending" and card["title"].startswith("Save the goal 'House")
    assert "assumed 6% a year" in card["lines"][0]  # the moderate default
    assert service.goals("prof-1") == []
    click(at, "Approve")
    assert [g.name for g in service.goals("prof-1")] == ["House deposit"]
    assert any(m.label == "Projected (base case)" for m in at.metric)  # shown straight away
    assert not any(b.label == "Approve" for b in at.button)


def test_reject_leaves_the_goals_alone(env):
    service, _, _ = env
    at = set_form(run(), "Trip", 3000, 2)
    click(at, "Reject")
    assert service.goals("prof-1") == []
    assert any("Rejected. Nothing was changed." in c.value for c in at.caption)


def test_the_growth_profile_uses_its_default_return(env, monkeypatch):
    _, state, _ = env
    state["profile"] = Profile("prof-1", "Zorba", "beginner", "growth")
    at = set_form(run(), "Trip", 3000, 2)
    assert "assumed 8% a year" in at.session_state["goals_cards"][0]["lines"][0]


def test_edit_fills_the_form_and_saving_updates_the_goal(env):
    service, _, _ = env
    seed(service)
    at = click(run(), "Edit")
    assert at.text_input(key="goal_name").value == "House"
    assert at.number_input(key="goal_target").value == 50_000
    assert at.number_input(key="goal_years").value == 10.0
    assert at.checkbox(key="goal_own_rate").value is True
    at.number_input(key="goal_target").set_value(60_000)
    click(at, "Prepare goal")
    card = at.session_state["goals_cards"][0]
    assert card["title"] == "Update the goal 'House'" and " → " in card["lines"][0]
    click(at, "Approve")
    assert service.goals("prof-1")[0].target_amount == 60_000


def test_remove_makes_a_card_and_removes_only_after_approval(env):
    service, _, _ = env
    seed(service)
    at = click(run(), "Remove")
    assert at.session_state["goals_cards"][0]["lines"][0].startswith("Remove 'House'")
    assert len(service.goals("prof-1")) == 1
    click(at, "Approve")
    assert service.goals("prof-1") == []


@pytest.mark.parametrize("name,target,years,message", [
    ("", 1000, 5, "short name"),
    ("G", 0, 5, "target must be"),
    ("G", 1000, 0, "time frame"),
])
def test_a_bad_goal_shows_a_message_and_makes_no_card(env, name, target, years, message):
    service, _, _ = env
    at = set_form(run(), name, target, years)
    assert any(message in e.value for e in at.error), [e.value for e in at.error]
    assert "goals_cards" not in at.session_state or not at.session_state["goals_cards"]
    assert len(service.registry) == 0


def test_saving_the_same_numbers_again_is_refused(env):
    service, _, _ = env
    seed(service, "House", 50_000, 10, 5000, 300, 6)
    at = click(run(), "Edit")
    click(at, "Prepare goal")  # nothing changed in the form
    assert any("already has those numbers" in e.value for e in at.error)
    assert len(service.registry) == 0


def test_a_goal_changed_after_the_suggestion_is_not_overwritten(env):
    service, _, _ = env
    at = set_form(run(), "House", 40_000, 6)
    other = service.propose_save("prof-1", "House", 99_000, 6)
    service.approve(other.id, "prof-1")
    click(at, "Approve")
    assert service.goals("prof-1")[0].target_amount == 99_000
    assert any("changed after this suggestion" in w.value for w in at.warning)


# ---------- the calculator ----------


def calc(at, target, years, current=0.0, monthly=0.0):
    at.number_input(key="calc_target").set_value(target)
    at.number_input(key="calc_years").set_value(years)
    at.number_input(key="calc_current").set_value(current)
    at.number_input(key="calc_monthly").set_value(monthly)
    return click(at, "Calculate")


def test_the_calculator_gives_the_monthly_amount_needed_and_saves_nothing(env):
    service, _, _ = env
    at = calc(run(), 20_000, 5)
    text = texts(at)
    assert "you would need to save about $287 a month" in text  # 6% base, no starting amount
    assert "Low case (4%): $302 a month. High case (8%): $272 a month." in text
    assert "an assumption for illustration" in text and not at.metric
    assert service.goals("prof-1") == [] and len(service.registry) == 0


def test_the_calculator_with_a_monthly_amount_shows_three_cases(env):
    at = calc(run(), 60_000, 10, 5000, 300)
    m = {x.label: x.value for x in at.metric}
    assert m["Low case (4%)"] == "$51,629" and m["Base case (6%)"] == "$58,261"
    assert m["High case (8%)"] == "$65,982"
    assert "Saved with no growth at all: $41,000" in texts(at)


def test_the_calculator_refuses_bad_numbers_with_a_message(env):
    at = calc(run(), 20_000, 0)
    assert any("time frame" in e.value for e in at.error)


def test_the_calculator_works_without_a_profile_with_the_default_return(env):
    _, state, _ = env
    state["profile"] = None
    assert "$287 a month" in texts(calc(run(), 20_000, 5))


def test_logs_have_counts_but_no_names_or_amounts(env):
    service, _, tmp = env
    seed(service, "Zanzibar trip", 71234.5, 7, 4321.5, 876.5)
    at = run()
    set_form(at, "Zanzibar trip two", 81234.5, 7, 4321.5, 876.5)
    log = (tmp / "t.log").read_text()
    assert "goals shown count=1" in log and "goal change requested" in log
    for private in ("Zanzibar", "71234", "81234", "4321", "876.5"):
        assert private not in log, private
