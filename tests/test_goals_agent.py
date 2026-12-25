"""Goals specialist: real tools and service, a scripted model. The model can run the numbers
and propose goals, but it can never cause one to be saved."""

import json
import re
from unittest.mock import MagicMock

import pytest
import yaml

from src.agents.goals_agent import (
    DECLINE_GENERIC,
    ERROR_ANSWER,
    NO_DATA_ANSWER,
    NO_PROFILE_NOTE,
    NOT_SAVED,
    WAITING_NOTE,
    GoalsAgent,
)
from src.core.approval import ApprovalError, ProposalRegistry
from src.core.config import CONFIG_PATH, build_settings
from src.core.disclaimer import GOALS_DISCLAIMER
from src.core.goals import GoalStore
from src.core.llm import ToolRun
from src.core.profile import Profile
from src.tools.goal_service import GoalService
from src.utils.logging import session_context, setup_logging

PROFILE = Profile("prof-1", "Zorba", "beginner", "growth", ["a house in Reykjavik"])


def settings():
    return build_settings(yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")), env={})


@pytest.fixture
def svc(tmp_path):
    return GoalService(GoalStore(tmp_path / "g.db"), ProposalRegistry())


def agent_running(svc, *steps, text="Done."):
    llm = MagicMock()

    def fake(messages, registry):
        calls = [registry.execute(name, json.dumps(args)) for name, args in steps]
        fake.names = registry.names
        return ToolRun(text, calls, rounds=2)

    llm.complete_with_tools.side_effect = fake
    agent = GoalsAgent(svc, settings(), llm=llm)
    return agent, llm, fake


def seed(svc, name="House", target=50_000, years=10, current=5000, monthly=300):
    svc.approve(svc.propose_save("prof-1", name, target, years, current, monthly, 6).id, "prof-1")


CALC = ("calculate_goal", {"target_amount": 50_000, "years": 10, "current_amount": 5000})


# ---------- the calculator ----------


def test_a_what_if_is_grounded_and_shows_the_assumed_rates(svc):
    agent, _, _ = agent_running(svc, CALC, text="You'd need about $250 a month.")
    res = agent.answer("How much to save for 50k in 10 years?", profile=PROFILE)
    assert res.grounded and res.error is None and not res.proposals
    assert GOALS_DISCLAIMER in res.answer
    data = json.loads(res.tool_calls[0].content)
    assert data["assumed_yearly_return_percent"] == {"low": 6, "base": 8, "high": 10}  # growth
    needed = data["monthly_needed_to_reach_target"]
    assert needed["base"] == pytest.approx(212.64, abs=0.01)  # hand-checked, 8% for 10 years
    assert needed["low"] > needed["base"] > needed["high"]
    assert res.data_notes == [
        "Assumed yearly return: 6% low, 8% base, 10% high (an illustration, not a forecast)"]


def test_the_calculator_works_without_a_profile_and_with_the_moderate_default(svc):
    agent, llm, fake = agent_running(svc, CALC, text="About $250 a month.")
    res = agent.answer("How much to save for 50k in 10 years?", profile=None)
    assert res.grounded and fake.names == ["calculate_time_to_goal", "calculate_goal"]
    assert json.loads(res.tool_calls[0].content)["assumed_yearly_return_percent"]["base"] == 6
    system = llm.complete_with_tools.call_args.args[0][0]["content"]
    assert NO_PROFILE_NOTE in system


def test_a_what_if_with_a_monthly_amount_reports_the_projection(svc):
    step = ("calculate_goal", {"target_amount": 60_000, "years": 10, "current_amount": 5000,
                               "monthly_contribution": 300, "annual_return": 6})
    agent, _, _ = agent_running(svc, step)
    data = json.loads(agent.answer("Will this reach 60k?", profile=PROFILE).tool_calls[0].content)
    assert data["monthly_contribution_used"] == 300
    assert data["projected_value"]["base"] == pytest.approx(58261, abs=1)
    assert data["reaches_target_in_base_case"] is False and data["gap_to_target"]["base"] > 0
    assert data["saved_with_no_growth"] == 5000 + 300 * 120


def test_bad_numbers_make_a_failed_tool_call_not_a_made_up_answer(svc):
    bad = ("calculate_goal", {"target_amount": -5, "years": 10})
    agent, _, _ = agent_running(svc, bad, text="You need $9,999 a month.")
    res = agent.answer("save -5", profile=PROFILE)
    assert NO_DATA_ANSWER in res.answer and "9,999" not in res.answer and not res.grounded


def test_how_long_uses_its_own_tool_with_low_base_and_high_cases(svc):
    step = ("calculate_time_to_goal", {"target_amount": 20_000, "current_amount": 10_000,
                                       "monthly_contribution": 200, "annual_return": 6})
    agent, _, _ = agent_running(svc, step, text="About 3.5 years in the base case.")
    res = agent.answer("How long to double 10k adding 200 a month?", profile=PROFILE)
    data = json.loads(res.tool_calls[0].content)
    months = data["months_to_reach_target"]
    assert months["low"] > months["base"] > months["high"]
    assert months["base"] == 37 and data["years_to_reach_target"]["base"] == 3.1  # by a plain loop
    assert data["assumed_yearly_return_percent"] == {"low": 4, "base": 6, "high": 8}
    assert res.grounded and "6% base" in res.data_notes[0]


def test_a_plan_that_never_gets_there_says_so_and_bad_numbers_fail(svc):
    never = ("calculate_time_to_goal", {"target_amount": 20_000, "monthly_contribution": 0})
    agent, _, _ = agent_running(svc, never, text="It never reaches it.")
    data = json.loads(agent.answer("How long?", profile=PROFILE).tool_calls[0].content)
    assert data["months_to_reach_target"] == {"low": None, "base": None, "high": None}
    assert "not reached within 100 years" in data["note"]
    bad = ("calculate_time_to_goal", {"target_amount": -1, "monthly_contribution": 100})
    agent, _, _ = agent_running(svc, bad, text="You need $5 a month.")
    res = agent.answer("How long?", profile=PROFILE)
    assert not res.tool_calls[0].ok and NO_DATA_ANSWER in res.answer


def test_without_a_profile_a_reply_with_no_tool_also_says_how_to_save_goals(svc):
    agent, _, _ = agent_running(svc, text="Sure, saved.")
    res = agent.answer("Save a goal called Trip for $3,000 in 2 years.", profile=None)
    assert "choose or create a profile" in res.answer and "Sure" not in res.answer
    res = agent.answer("Save a goal called Trip for $3,000 in 2 years.", profile=PROFILE)
    assert "choose or create a profile" not in res.answer


def test_figures_with_no_tool_call_get_the_fixed_decline(svc):
    agent, _, _ = agent_running(svc, text="You need $250 a month.")
    res = agent.answer("How much?", profile=PROFILE)
    assert DECLINE_GENERIC in res.answer and "250" not in res.answer
    agent, _, _ = agent_running(svc, text="What is your target amount?")
    assert "What is your target amount?" in agent.answer("save", profile=PROFILE).answer


# ---------- saved goals ----------


def test_reading_saved_goals_gives_projections_and_notes(svc):
    seed(svc)
    agent, _, _ = agent_running(svc, ("get_goals", {}), text="Your House goal is on track.")
    res = agent.answer("Am I on track?", profile=PROFILE)
    data = json.loads(res.tool_calls[0].content)
    assert data["goal_count"] == 1 and data["goals"][0]["name"] == "House"
    assert data["goals"][0]["reaches_target_in_base_case"] is True
    assert res.grounded and res.data_notes and "6% base" in res.data_notes[0]


def test_no_saved_goals_is_reported_as_such(svc):
    agent, _, _ = agent_running(svc, ("get_goals", {}))
    res = agent.answer("My goals?", profile=PROFILE)
    assert json.loads(res.tool_calls[0].content)["goal_count"] == 0


def test_goals_of_another_profile_are_never_read(svc):
    seed(svc)
    agent, _, _ = agent_running(svc, ("get_goals", {}))
    other = Profile("prof-2", "Sam", "beginner", "moderate")
    assert json.loads(agent.answer("goals?", profile=other).tool_calls[0].content)[
        "goal_count"] == 0


# ---------- proposing, and never saving ----------


SAVE = ("propose_save_goal", {"name": "House", "target_amount": 50_000, "years": 10,
                             "current_amount": 5000, "monthly_contribution": 300})


def test_a_proposal_is_returned_for_approval_and_nothing_is_saved(svc):
    agent, _, _ = agent_running(svc, SAVE, text="I've prepared your House goal.")
    res = agent.answer("Save a House goal of 50k in 10 years", profile=PROFILE)
    assert len(res.proposals) == 1 and res.proposals[0].title.startswith("Save the goal 'House'")
    assert res.proposals[0].lines[0].startswith("Add 'House': $50,000 by ")
    assert "assumed 8% a year" in res.proposals[0].lines[0]  # the growth profile's default
    assert res.answer.count(WAITING_NOTE) == 1 and GOALS_DISCLAIMER in res.answer
    assert svc.goals("prof-1") == [] and res.grounded


def test_only_the_users_approval_saves_it(svc):
    agent, _, _ = agent_running(svc, SAVE)
    view = agent.answer("Save it", profile=PROFILE).proposals[0]
    assert svc.goals("prof-1") == []
    svc.approve(view.id, "prof-1")  # what the Approve button does
    assert [g.name for g in svc.goals("prof-1")] == ["House"]


def test_the_model_has_no_approve_or_write_tool(svc):
    agent, _, fake = agent_running(svc)
    agent.answer("hi", profile=PROFILE)
    assert sorted(fake.names) == ["calculate_goal", "calculate_time_to_goal", "get_goals",
                                  "propose_remove_goal", "propose_save_goal"]
    llm = MagicMock()

    def probe(messages, registry):
        for name in ("approve", "approve_proposal", "save_goal", "apply", "reject",
                     "delete_goal", "propose_add_holding"):
            assert not registry.execute(name, "{}").ok
        return ToolRun("ok", [], rounds=1)

    llm.complete_with_tools.side_effect = probe
    GoalsAgent(svc, settings(), llm=llm).answer("hi", profile=PROFILE)


def test_without_a_profile_nothing_can_be_proposed_or_read(svc):
    agent, _, fake = agent_running(svc, SAVE, text="You need to choose a profile first.")
    res = agent.answer("Save a House goal", profile=None)
    assert fake.names == ["calculate_time_to_goal", "calculate_goal"]
    assert res.proposals == [] and not res.tool_calls[0].ok and svc.goals("prof-1") == []


def test_a_tool_result_never_hands_the_model_a_proposal_id(svc):
    agent, _, _ = agent_running(svc, SAVE)
    res = agent.answer("Save it", profile=PROFILE)
    content = res.tool_calls[0].content
    assert res.proposals[0].id not in content and "waiting_for_user_approval" in content


def test_claiming_a_saved_goal_is_replaced_by_the_truth(svc):
    for claim in ("I've saved your goal.", "Your goal has been added.", "I removed it for you.",
                  "The goal is now saved."):
        agent, _, _ = agent_running(svc, CALC, text=claim)
        res = agent.answer("Save it", profile=PROFILE)
        assert NOT_SAVED in res.answer and claim not in res.answer
    agent, _, _ = agent_running(svc, SAVE, text="I've saved your House goal.")
    res = agent.answer("Save it", profile=PROFILE)
    assert "I've prepared this for your approval: Save the goal 'House'" in res.answer
    assert "I've saved" not in res.answer and WAITING_NOTE in res.answer


@pytest.mark.parametrize("args", [
    {"name": "", "target_amount": 1000, "years": 5},
    {"name": "G", "target_amount": 0, "years": 5},
    {"name": "G", "target_amount": 1000, "years": 500},
    {"name": "G", "target_amount": "lots", "years": 5},
    {"name": "G", "target_amount": 1000, "years": 5, "annual_return": 90},
    {"name": "G", "target_amount": 1000},
    {},
])
def test_bad_proposals_from_the_model_make_nothing(svc, args):
    agent, _, _ = agent_running(svc, ("propose_save_goal", args), text="Sorry.")
    res = agent.answer("Save it", profile=PROFILE)
    assert res.proposals == [] and svc.goals("prof-1") == [] and len(svc.registry) == 0
    assert not res.tool_calls[0].ok and WAITING_NOTE not in res.answer


def test_remove_needs_a_goal_the_user_really_has(svc):
    agent, _, _ = agent_running(svc, ("propose_remove_goal", {"name": "House"}))
    assert agent.answer("Delete House", profile=PROFILE).proposals == []
    seed(svc)
    agent, _, _ = agent_running(svc, ("propose_remove_goal", {"name": "house"}))
    res = agent.answer("Delete House", profile=PROFILE)
    assert len(res.proposals[0].lines) == 1
    assert res.proposals[0].lines[0].startswith("Remove 'House': $50,000 by ")
    assert len(svc.goals("prof-1")) == 1


def test_a_proposal_for_one_profile_cannot_be_approved_by_another(svc):
    agent, _, _ = agent_running(svc, SAVE)
    view = agent.answer("Save it", profile=PROFILE).proposals[0]
    with pytest.raises(ApprovalError):
        svc.approve(view.id, "someone-else")
    assert svc.goals("prof-1") == [] and svc.goals("someone-else") == []


# ---------- robustness and privacy ----------


def test_bad_input_and_model_failures_are_friendly(svc):
    agent, llm, _ = agent_running(svc)
    for bad in ("", "   ", None, 5, "x" * 5000):
        res = agent.answer(bad, profile=PROFILE)
        assert res.error and not res.proposals
    assert not llm.complete_with_tools.called
    llm.complete_with_tools.side_effect = RuntimeError("secret internals")
    res = agent.answer("How much?", profile=PROFILE)
    assert res.answer == ERROR_ANSWER and "secret" not in res.answer


def test_the_prompt_has_the_profile_level_but_not_the_name(svc):
    agent, llm, _ = agent_running(svc)
    agent.answer("How much?", profile=PROFILE)
    system = llm.complete_with_tools.call_args.args[0][0]["content"]
    assert "beginner" in system and "Zorba" not in system


def test_logs_hold_ids_and_counts_but_no_names_amounts_or_question_text(svc, tmp_path):
    log = tmp_path / "t.log"
    setup_logging("INFO", log)
    agent, _, _ = agent_running(
        svc, ("propose_save_goal", {"name": "Zanzibar trip", "target_amount": 71234.5,
                                    "years": 7, "current_amount": 4321.5,
                                    "monthly_contribution": 876.5}),
        ("calculate_goal", {"target_amount": 71234.5, "years": 7}),
    )
    with session_context("sess1"):
        agent.answer("secret question about my Zanzibar trip", profile=PROFILE)
    text = log.read_text()
    assert "answered agent=goals" in text and "proposal created" in text
    for private in ("Zanzibar", "71234", "4321", "876.5", "secret question", "Zorba",
                    "Reykjavik"):
        assert private not in text, private
    assert re.search(r"\| [0-9a-f]{8} \|", text)


def test_the_agent_is_traced_under_the_call_id_it_was_given(svc, tmp_path):
    log = tmp_path / "t.log"
    setup_logging("INFO", log)
    agent, _, _ = agent_running(svc, CALC)
    with session_context("sess2"):
        res = agent.answer("How much?", profile=PROFILE, call_id="abcd1234")
    assert res.call_id == "abcd1234" and "| abcd1234 |" in log.read_text()
