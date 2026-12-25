"""Goals: projections and proposed changes to a profile's saved goals.

Like the portfolio service, this only *proposes*. Saving happens when the person presses
Approve (``approve``/``reject`` are called by the UI only).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from src.core.approval import ApprovalError, Change, Proposal, ProposalRegistry
from src.core.goal_math import (
    SPREAD,
    GoalMathError,
    Projection,
    check_rate,
    default_rate,
    months_to_reach,
    project,
)
from src.core.goals import MAX_GOALS, Goal, GoalError, GoalStore, clean_goal
from src.utils.logging import get_logger

log = get_logger(__name__)

KIND = "goals"


@dataclass(frozen=True)
class GoalStatus:
    goal: Goal
    projection: Projection | None  # None when the target date has passed
    months_to_target_at_current_pace: int | None
    note: str = ""


@dataclass(frozen=True)
class ApprovalResult:
    message: str
    changed: int


def money(value: float) -> str:
    return f"${value:,.2f}" if value != int(value) else f"${value:,.0f}"


class GoalService:
    def __init__(self, store: GoalStore, registry: ProposalRegistry | None = None):
        self.store = store
        self.registry = registry if registry is not None else ProposalRegistry()

    # ---- reading ----

    def goals(self, profile_id: str) -> list[Goal]:
        return self.store.list(profile_id)

    def status(self, goal: Goal, today: date | None = None) -> GoalStatus:
        months = goal.months_left(today)
        if months <= 0:
            return GoalStatus(goal, None, None, "The target date has passed.")
        projection = project(
            goal.target_amount, goal.current_amount, goal.monthly_contribution, months,
            goal.annual_return,
        )
        return GoalStatus(
            goal, projection,
            months_to_reach(goal.target_amount, goal.current_amount, goal.monthly_contribution,
                            goal.annual_return),
        )

    def statuses(self, profile_id: str, today: date | None = None) -> list[GoalStatus]:
        return [self.status(g, today) for g in self.store.list(profile_id)]

    # ---- proposing (nothing is saved here) ----

    def propose_save(
        self, profile_id: str, name: object, target_amount: object, years: object,
        current_amount: object = 0, monthly_contribution: object = 0,
        annual_return: object | None = None, risk: str | None = None,
        today: date | None = None,
    ) -> Proposal:
        """Add a goal, or replace the saved goal with the same name."""
        rate = default_rate(risk) if annual_return in (None, "") else annual_return
        new = clean_goal(name, target_amount, years, current_amount, monthly_contribution,
                         rate, today)
        current = self.store.get(profile_id, new.name)
        if current is None:
            if len(self.store.list(profile_id)) >= MAX_GOALS:
                raise GoalError(f"You can save at most {MAX_GOALS} goals.")
            title = f"Save the goal '{new.name}': {money(new.target_amount)} by {new.target_date}"
        else:
            if current == new:
                raise GoalError(f"'{current.name}' already has those numbers.")
            title = f"Update the goal '{new.name}'"
        return self._propose(profile_id, title, [Change(new.key, current, new)])

    def propose_remove(self, profile_id: str, name: object) -> Proposal:
        current = self.store.get(profile_id, name)
        if current is None:
            raise GoalError(f"There is no saved goal called '{str(name).strip()[:40]}'.")
        return self._propose(profile_id, f"Remove the goal '{current.name}'",
                             [Change(current.key, current, None)])

    # ---- deciding (called by the UI buttons only) ----

    def approve(self, proposal_id: str, profile_id: str) -> ApprovalResult:
        approved = self.registry.approve(proposal_id, profile_id, kind=KIND)
        try:
            changed = self.store.apply_approved(approved)
        except GoalError as exc:
            raise ApprovalError(str(exc)) from None
        return ApprovalResult(f"Saved: {approved.proposal.title}.", changed)

    def reject(self, proposal_id: str, profile_id: str) -> None:
        self.registry.reject(proposal_id, profile_id)

    def _propose(self, profile_id: str, title: str, changes: list[Change]) -> Proposal:
        return self.registry.create(profile_id, title, changes, kind=KIND)


def calculate(
    target_amount: object, years: object, current_amount: object = 0,
    monthly_contribution: object | None = None, annual_return: object | None = None,
    risk: str | None = None, today: date | None = None,
) -> Projection:
    """A what-if for a plan that is not saved. ``monthly_contribution`` None = ask what is needed.

    Raises ``GoalError`` for bad inputs. The projection still reports the monthly amount needed.
    """
    rate = default_rate(risk) if annual_return in (None, "") else annual_return
    goal = clean_goal("what-if", target_amount, years, current_amount,
                      monthly_contribution or 0, rate, today)
    try:
        return project(goal.target_amount, goal.current_amount, goal.monthly_contribution,
                       goal.months_left(today), check_rate(goal.annual_return))
    except GoalMathError as exc:
        raise GoalError(str(exc)) from None


def time_to_goal(
    target_amount: object, current_amount: object, monthly_contribution: object,
    annual_return: object | None = None, risk: str | None = None,
) -> dict[str, int | None]:
    """Months until a saving plan reaches the target in the low, base and high cases
    (None = not within 100 years). Raises ``GoalError`` for bad inputs."""
    rate = default_rate(risk) if annual_return in (None, "") else annual_return
    goal = clean_goal("what-if", target_amount, 1, current_amount, monthly_contribution, rate)
    out: dict[str, int | None] = {}
    for label, delta in (("low", -SPREAD), ("base", 0.0), ("high", SPREAD)):
        out[label] = months_to_reach(
            goal.target_amount, goal.current_amount, goal.monthly_contribution,
            goal.annual_return + delta,
        )
    out["rate_base"] = goal.annual_return  # type: ignore[assignment]
    return out


def describe(proposal: Proposal) -> list[str]:
    """Plain-language lines for an approval card."""
    lines = []
    for c in proposal.changes:
        a, b = c.after, c.before
        if b is None:
            lines.append(f"Add '{a.name}': {_plan(a)}")
        elif a is None:
            lines.append(f"Remove '{b.name}': {_plan(b)}")
        else:
            lines.append(f"Update '{a.name}': {_plan(b)} → {_plan(a)}")
    return lines


def _plan(g: Goal) -> str:
    return (
        f"{money(g.target_amount)} by {g.target_date}, {money(g.current_amount)} saved, "
        f"{money(g.monthly_contribution)}/month, assumed {g.annual_return:g}% a year"
    )
