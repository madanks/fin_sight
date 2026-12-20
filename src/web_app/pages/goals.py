"""Financial Goals page: saved goals with projections, and a what-if calculator.

All figures come from ``goal_math`` through ``GoalService`` (Python arithmetic, an assumed yearly
return, always with a low and a high case). Nothing is saved from this page directly: the form
and the Remove buttons make a *proposal*, and the Approve button on its card is the only thing
that saves. No model is involved.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.core.approval import ProposalView
from src.core.disclaimer import GOALS_DISCLAIMER
from src.core.goal_math import MAX_AMOUNT, MAX_MONTHLY, MAX_RATE, MAX_YEARS, MIN_RATE, Projection
from src.core.goals import MAX_NAME_CHARS, GoalError
from src.tools.goal_service import GoalService, GoalStatus, calculate, describe
from src.utils.logging import get_logger
from src.web_app.components.approval import PENDING, decide, proposal_to_dict, render_proposals
from src.web_app.components.layout import render_page_heading
from src.web_app.components.portfolio_support import get_approval_desk, get_goal_service
from src.web_app.components.profile_picker import current_profile, get_profile_store
from src.web_app.components.support import render_error

log = get_logger(__name__)

TITLE = "Financial Goals"
ICON = ":material/track_changes:"
EYEBROW = "GOAL PLANNING"
DESCRIPTION = "Plan toward a target using your time horizon and risk appetite."

CARDS_KEY = "goals_cards"  # approval cards waiting for (or showing) a decision
ERROR_KEY = "goals_error"
UNAVAILABLE = "Your goals aren't available right now. Please try again in a moment."
# Widget keys of the goal form, so "Edit" can fill it in.
F_NAME, F_TARGET, F_YEARS, F_CURRENT, F_MONTHLY, F_OWN, F_RATE = (
    "goal_name", "goal_target", "goal_years", "goal_current", "goal_monthly", "goal_own_rate",
    "goal_rate",
)


def money(value: float) -> str:
    """Whole dollars: projections are illustrations, so cents would only suggest precision."""
    return f"${round(value):,}"


def _on_decide(proposal_id: str, decision: str) -> None:
    profile = current_profile(get_profile_store())
    decide(st.session_state.get(CARDS_KEY, []), proposal_id, decision, get_approval_desk(),
           profile.id if profile else None)


def _propose(make) -> None:
    """Run a ``propose_*`` call; show its card, or say why it can't be done."""
    try:
        proposal = make()
    except GoalError as exc:
        st.session_state[ERROR_KEY] = str(exc)
        return
    st.session_state.pop(ERROR_KEY, None)
    card = proposal_to_dict(ProposalView(proposal.id, proposal.title, tuple(describe(proposal))))
    pending = [c for c in st.session_state.get(CARDS_KEY, []) if c["status"] == PENDING]
    st.session_state[CARDS_KEY] = [card, *pending]  # decided cards are dropped


def _edit(status: GoalStatus) -> None:
    """Fill the form with a saved goal (callback of its Edit button)."""
    g = status.goal
    st.session_state.update({
        F_NAME: g.name, F_TARGET: g.target_amount,
        F_YEARS: round(max(g.months_left(), 1) / 12, 1), F_CURRENT: g.current_amount,
        F_MONTHLY: g.monthly_contribution, F_OWN: True, F_RATE: g.annual_return,
    })


def render() -> None:
    render_page_heading(EYEBROW, TITLE, DESCRIPTION)
    profile = current_profile(get_profile_store())
    if profile is None:
        st.info(
            "Goals are saved under your profile. Choose or create a profile in the sidebar to "
            "save and track goals. You can still try the calculator below."
        )
        _render_calculator(None)
        st.caption(GOALS_DISCLAIMER)
        return
    try:
        service = get_goal_service()
        statuses = service.statuses(profile.id)
    except Exception:
        log.exception("goals could not load")
        render_error(UNAVAILABLE)
        st.caption(GOALS_DISCLAIMER)
        return

    render_proposals(st.session_state.get(CARDS_KEY, []), _on_decide, compact_settled=True)
    log.info("goals shown count=%d", len(statuses))
    if statuses:
        for status in statuses:
            _render_goal(service, profile.id, status)
    else:
        st.info("You have no saved goals yet. Add one below, or try the calculator first.")
    _render_form(service, profile)
    _render_calculator(profile.risk)
    st.caption(GOALS_DISCLAIMER)


# ---------- saved goals ----------


def _render_goal(service: GoalService, profile_id: str, status: GoalStatus) -> None:
    g, p = status.goal, status.projection
    with st.container(border=True):
        st.subheader(g.name, anchor=False)
        st.caption(
            f"Target {money(g.target_amount)} by {g.target_date} · "
            f"{money(g.current_amount)} saved · {money(g.monthly_contribution)} a month · "
            f"assumed {g.annual_return:g}% a year"
        )
        if p is None:
            st.warning(f"{status.note} Update the goal with a new date, or remove it.")
        else:
            base = p.scenarios[1]
            cols = st.columns(3)
            cols[0].metric("Projected (base case)", money(base.projected))
            cols[1].metric("Still needed", money(max(base.gap, 0)),
                           help="Target minus the projected amount in the base case.")
            cols[2].metric("Monthly needed", money(p.required_monthly_base),
                           delta=f"{p.required_monthly_base - p.monthly:+,.0f} vs now",
                           delta_color="off", help="To reach the target in the base case.")
            if p.on_track:
                st.success("The base case reaches this goal.", icon=":material/check_circle:")
            else:
                st.warning(
                    f"The base case falls {money(base.gap)} short at this pace.",
                    icon=":material/info:",
                )
            low, high = p.scenarios[0], p.scenarios[2]
            st.caption(
                f"Range: {money(low.projected)} at {low.annual_rate:g}% to "
                f"{money(high.projected)} at {high.annual_rate:g}% a year. "
                "These are illustrations, not forecasts."
            )
            with st.expander("Projection chart"):
                _chart(p)
        cols = st.columns(2)
        slug = g.key.replace(" ", "_")
        cols[0].button("Edit", key=f"edit_{slug}", icon=":material/edit:", width="stretch",
                       on_click=_edit, args=(status,))
        if cols[1].button("Remove", key=f"remove_{slug}", icon=":material/delete:",
                          width="stretch"):
            _propose(lambda: service.propose_remove(profile_id, g.name))
            st.rerun()


def _chart(p: Projection) -> None:
    frame = pd.DataFrame(
        [(y, label, value) for y, low, base, high in p.yearly
         for label, value in (("Low", low), ("Base", base), ("High", high))],
        columns=["Year", "Case", "Value"],
    )
    lines = alt.Chart(frame).mark_line().encode(
        x=alt.X("Year:Q", title="Years from now", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("Value:Q", title="Balance ($)", scale=alt.Scale(zero=True)),
        color=alt.Color("Case:N", sort=["Low", "Base", "High"],
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Year:Q", "Case:N", alt.Tooltip("Value:Q", format=",.0f")],
    )
    target = alt.Chart(pd.DataFrame({"Target": [p.target]})).mark_rule(
        strokeDash=[4, 3], color="gray").encode(y="Target:Q")
    st.altair_chart((lines + target).properties(height=260), width="stretch")


# ---------- saving a goal (proposals only) ----------


FORM_DEFAULTS = {F_NAME: "", F_TARGET: 0.0, F_YEARS: 5.0, F_CURRENT: 0.0, F_MONTHLY: 0.0,
                 F_OWN: False, F_RATE: 6.0}


def _render_form(service: GoalService, profile) -> None:
    # Defaults go in session state (not `value=`) so the Edit button can fill the same widgets.
    for key, default in FORM_DEFAULTS.items():
        st.session_state.setdefault(key, default)
    with st.expander("Add or update a goal", icon=":material/add_circle:",
                     expanded=not service.goals(profile.id)):
        with st.form("goal_form", border=False):
            name = st.text_input("Goal name", key=F_NAME, max_chars=MAX_NAME_CHARS,
                                 placeholder="for example House deposit",
                                 help="Saving with a name you already use updates that goal.")
            cols = st.columns(2)
            target = cols[0].number_input("Target amount ($)", key=F_TARGET, min_value=0.0,
                                          max_value=float(MAX_AMOUNT), step=1000.0)
            years = cols[1].number_input("Years to reach it", key=F_YEARS, min_value=0.0,
                                         max_value=float(MAX_YEARS), step=0.5)
            cols = st.columns(2)
            current = cols[0].number_input("Saved so far ($)", key=F_CURRENT, min_value=0.0,
                                           max_value=float(MAX_AMOUNT), step=500.0)
            monthly = cols[1].number_input("Saving each month ($)", key=F_MONTHLY, min_value=0.0,
                                           max_value=float(MAX_MONTHLY), step=50.0)
            own = st.checkbox("Choose my own assumed yearly return", key=F_OWN,
                              help="Otherwise it follows your risk answer.")
            rate = st.number_input("Assumed yearly return (%)", key=F_RATE, min_value=MIN_RATE,
                                   max_value=MAX_RATE, step=0.5, disabled=not own)
            submitted = st.form_submit_button("Prepare goal", type="primary")
        st.caption("Nothing is saved until you approve the goal shown above.")
        if submitted:
            log.info("goal change requested")
            _propose(lambda: service.propose_save(
                profile.id, name, target, years, current, monthly, rate if own else None,
                profile.risk))
            st.rerun()
    error = st.session_state.pop(ERROR_KEY, None)
    if error:
        st.error(error)


# ---------- what-if calculator ----------


def _render_calculator(risk: str | None) -> None:
    with st.expander("Try the calculator", icon=":material/calculate:"):
        st.caption("A what-if that is never saved. Leave the monthly amount at 0 to see how "
                   "much you would need to save each month.")
        with st.form("goal_calc", border=False):
            cols = st.columns(2)
            target = cols[0].number_input("Target amount ($)", min_value=0.0,
                                          max_value=float(MAX_AMOUNT), value=20_000.0,
                                          step=1000.0, key="calc_target")
            years = cols[1].number_input("Years", min_value=0.0, max_value=float(MAX_YEARS),
                                         value=5.0, step=0.5, key="calc_years")
            cols = st.columns(2)
            current = cols[0].number_input("Saved so far ($)", min_value=0.0,
                                           max_value=float(MAX_AMOUNT), value=0.0, step=500.0,
                                           key="calc_current")
            monthly = cols[1].number_input("Saving each month ($)", min_value=0.0,
                                           max_value=float(MAX_MONTHLY), value=0.0, step=50.0,
                                           key="calc_monthly")
            run = st.form_submit_button("Calculate")
        if not run:
            return
        log.info("goal calculator used")
        try:
            p = calculate(target, years, current, monthly or None, None, risk)
        except GoalError as exc:
            st.error(str(exc))
            return
        _show_calculation(p, bool(monthly))


def _show_calculation(p: Projection, has_monthly: bool) -> None:
    low, base, high = p.scenarios
    st.markdown(
        f"**To reach {money(p.target)} in {p.months / 12:g} years you would need to save about "
        f"{money(p.required_monthly_base)} a month** (base case, {base.annual_rate:g}% a year)."
    )
    st.caption(
        f"Low case ({low.annual_rate:g}%): {money(p.required_monthly_low)} a month. "
        f"High case ({high.annual_rate:g}%): {money(p.required_monthly_high)} a month."
    )
    if has_monthly:
        cols = st.columns(3)
        for col, s in zip(cols, (low, base, high), strict=True):
            col.metric(f"{s.label.title()} case ({s.annual_rate:g}%)", money(s.projected),
                       delta=f"{-s.gap:+,.0f} vs target", delta_color="off")
        st.caption(f"Saved with no growth at all: {money(p.saved_without_growth)}.")
        _chart(p)
    st.caption("The yearly return is an assumption for illustration, not a forecast.")
