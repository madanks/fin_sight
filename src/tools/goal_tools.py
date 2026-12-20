"""Goal tools for the model: run a what-if, read saved goals, and *propose* changes.

Bound to one request. ``calculate_goal`` needs no profile. The other tools exist only when a
profile is chosen, and there is deliberately no approve tool: a proposal tool only records a
proposal (in ``collected``) and tells the model it is waiting for the user.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.core.approval import ApprovalError, Proposal
from src.core.goal_math import SPREAD, Projection
from src.core.goals import GoalError
from src.core.profile import Profile
from src.core.tooling import Tool, ToolError
from src.tools.goal_service import GoalService, GoalStatus, calculate, describe, time_to_goal
from src.utils.logging import get_logger

log = get_logger(__name__)

_WAITING = (
    "This is only a proposal. Nothing is saved until the user presses Approve on the card "
    "shown under your answer. Tell the user it is waiting for their approval; never say the "
    "goal was saved, updated or removed."
)
ASSUMPTION_NOTE = (
    "The yearly return is an ASSUMPTION used for illustration, not a forecast or a promise. "
    "Always say which rate was used and show the low and high cases, not only the base case."
)


class CalcArgs(BaseModel):
    target_amount: float = Field(description="The amount to reach, in dollars.")
    years: float = Field(description="Years from now until the target date.")
    current_amount: float = Field(default=0, description="Already saved toward it, in dollars.")
    monthly_contribution: float | None = Field(
        default=None,
        description="Dollars saved each month. Leave out to find the monthly amount needed.",
    )
    annual_return: float | None = Field(
        default=None,
        description="Assumed yearly return in percent, ONLY if the user gave one. Leave out "
        "otherwise: the tool uses a default matched to the user's risk answer.",
    )


class TimeArgs(BaseModel):
    target_amount: float = Field(description="The amount to reach, in dollars.")
    monthly_contribution: float = Field(description="Dollars saved each month (more than 0).")
    current_amount: float = Field(default=0, description="Already saved toward it, in dollars.")
    annual_return: float | None = Field(
        default=None,
        description="Assumed yearly return in percent, ONLY if the user gave one. Leave out "
        "otherwise: the tool uses a default matched to the user's risk answer.",
    )


class NoArgs(BaseModel):
    pass


class SaveArgs(CalcArgs):
    name: str = Field(description="A short name for the goal, for example 'House deposit'.")


class RemoveArgs(BaseModel):
    name: str = Field(description="The name of a saved goal.")


def _r(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def projection_result(p: Projection, used_monthly: bool) -> dict:
    """The model-facing view: every figure ready-made and rounded."""
    return {
        "target_amount": _r(p.target),
        "current_amount": _r(p.current),
        "years": round(p.months / 12, 2),
        "monthly_contribution_used": _r(p.monthly) if used_monthly else None,
        "assumed_yearly_return_percent": {
            s.label: s.annual_rate for s in p.scenarios
        },
        "projected_value": {s.label: _r(s.projected) for s in p.scenarios},
        "gap_to_target": {s.label: _r(s.gap) for s in p.scenarios},
        "monthly_needed_to_reach_target": {
            "low": _r(p.required_monthly_low),
            "base": _r(p.required_monthly_base),
            "high": _r(p.required_monthly_high),
        },
        "saved_with_no_growth": _r(p.saved_without_growth) if used_monthly else None,
        "reaches_target_in_base_case": p.on_track if used_monthly else None,
        "note": ASSUMPTION_NOTE,
    }


def status_result(st: GoalStatus) -> dict:
    g = st.goal
    out = {
        "name": g.name,
        "target_amount": _r(g.target_amount),
        "target_date": g.target_date,
        "current_amount": _r(g.current_amount),
        "monthly_contribution": _r(g.monthly_contribution),
        "assumed_yearly_return_percent": g.annual_return,
    }
    if st.projection is None:
        return {**out, "note": st.note}
    out.update(projection_result(st.projection, True))
    out["months_to_target_at_current_pace_base_case"] = st.months_to_target_at_current_pace
    return out


def build_goal_tools(
    service: GoalService, profile: Profile | None, collected: list[Proposal]
) -> list[Tool]:
    """Tools for one request. Proposals made by the model are appended to ``collected``."""
    risk = profile.risk if profile else None

    def calculate_goal(a: CalcArgs) -> dict:
        try:
            p = calculate(a.target_amount, a.years, a.current_amount, a.monthly_contribution,
                          a.annual_return, risk)
        except GoalError as exc:
            raise ToolError(str(exc)) from None
        return projection_result(p, a.monthly_contribution is not None)

    def time_to_reach(a: TimeArgs) -> dict:
        try:
            m = time_to_goal(a.target_amount, a.current_amount, a.monthly_contribution,
                             a.annual_return, risk)
        except GoalError as exc:
            raise ToolError(str(exc)) from None
        base = m["rate_base"]
        years = {k: None if m[k] is None else round(m[k] / 12, 1) for k in ("low", "base", "high")}
        return {
            "target_amount": _r(a.target_amount),
            "current_amount": _r(a.current_amount),
            "monthly_contribution": _r(a.monthly_contribution),
            "assumed_yearly_return_percent": {
                "low": base - SPREAD, "base": base, "high": base + SPREAD},
            "months_to_reach_target": {k: m[k] for k in ("low", "base", "high")},
            "years_to_reach_target": years,
            "note": ASSUMPTION_NOTE + " None means the target is not reached within 100 years.",
        }

    tools = [
        Tool(
            name="calculate_time_to_goal",
            description=(
                "How long a saving plan takes to reach a target, given a monthly amount (and an "
                "optional starting amount), in low, base and high cases. Use it for 'how long "
                "will it take' questions. It does not save anything."
            ),
            args_model=TimeArgs,
            run=time_to_reach,
        ),
        Tool(
            name="calculate_goal",
            description=(
                "What-if calculator for a savings goal. Given a target amount and years, it "
                "returns the monthly amount needed, and (if a monthly amount is given) what "
                "that saving grows to, each with low, base and high cases. Use it for any "
                "question about how much to save, how long it takes or whether a plan works. "
                "It does not save anything."
            ),
            args_model=CalcArgs,
            run=calculate_goal,
        )
    ]
    if profile is None:
        return tools

    def get_goals(_: NoArgs) -> dict:
        statuses = service.statuses(profile.id)
        if not statuses:
            return {"goal_count": 0, "note": "The user has no saved goals."}
        return {"goal_count": len(statuses), "goals": [status_result(s) for s in statuses],
                "note": ASSUMPTION_NOTE}

    def propose(make) -> dict:
        try:
            proposal = make()
        except (GoalError, ApprovalError) as exc:
            raise ToolError(str(exc)) from None
        collected.append(proposal)
        log.info("goal proposal made by model id=%s changes=%d", proposal.id,
                 len(proposal.changes))
        return {"status": "waiting_for_user_approval", "proposed": proposal.title,
                "changes": describe(proposal), "note": _WAITING}

    tools += [
        Tool(
            name="get_goals",
            description=(
                "Get the user's saved goals, each with its projection (low, base and high "
                "cases) and the monthly amount needed. Use it for questions about the user's "
                "own goals."
            ),
            args_model=NoArgs,
            run=get_goals,
        ),
        Tool(
            name="propose_save_goal",
            description=(
                "Propose saving a goal (or replacing the saved goal with the same name). Only a "
                "proposal: the user must approve. Use only when the user clearly asks to save "
                "or update a goal, with the numbers they gave."
            ),
            args_model=SaveArgs,
            run=lambda a: propose(lambda: service.propose_save(
                profile.id, a.name, a.target_amount, a.years, a.current_amount,
                a.monthly_contribution or 0, a.annual_return, risk)),
        ),
        Tool(
            name="propose_remove_goal",
            description=(
                "Propose removing a saved goal. Only a proposal: the user must approve."
            ),
            args_model=RemoveArgs,
            run=lambda a: propose(lambda: service.propose_remove(profile.id, a.name)),
        ),
    ]
    return tools

