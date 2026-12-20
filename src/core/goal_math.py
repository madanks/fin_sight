"""Goal arithmetic, all in Python: what a savings plan grows to, and what it takes to get there.

The model never computes any of this; it explains the result. Growth uses an *assumed* yearly
return compounded monthly. It is an illustration, never a forecast: the results come with a
low and a high case, and the assumptions are part of every result.
"""

from __future__ import annotations

from dataclasses import dataclass

# Illustrative yearly returns by the profile's risk answer, and how far the low/high cases move.
RISK_RATES = {"conservative": 4.0, "moderate": 6.0, "growth": 8.0}
DEFAULT_RISK = "moderate"
SPREAD = 2.0  # percentage points either side of the base rate
MIN_RATE, MAX_RATE = -5.0, 15.0
MAX_YEARS = 60.0
MIN_YEARS = 0.25
MAX_AMOUNT = 1_000_000_000.0
MAX_MONTHLY = 10_000_000.0


class GoalMathError(ValueError):
    """An input is out of range. The message is safe to show the user."""


def default_rate(risk: str | None) -> float:
    return RISK_RATES.get(risk or "", RISK_RATES[DEFAULT_RISK])


def check_rate(rate: float) -> float:
    if not MIN_RATE <= rate <= MAX_RATE:
        raise GoalMathError(
            f"The assumed yearly return must be between {MIN_RATE:.0f}% and {MAX_RATE:.0f}%."
        )
    return float(rate)


def future_value(current: float, monthly: float, annual_rate: float, months: int) -> float:
    """Value after ``months`` of monthly deposits at the end of each month."""
    if months <= 0:
        return current
    r = annual_rate / 100 / 12
    if r == 0:
        return current + monthly * months
    growth = (1 + r) ** months
    return current * growth + monthly * (growth - 1) / r


def required_monthly(target: float, current: float, annual_rate: float, months: int) -> float:
    """The monthly deposit that reaches ``target``; 0 if the current amount already does."""
    if months <= 0:
        raise GoalMathError("The target date must be in the future.")
    r = annual_rate / 100 / 12
    if r == 0:
        need = (target - current) / months
    else:
        growth = (1 + r) ** months
        need = (target - current * growth) * r / (growth - 1)
    return max(0.0, need)


def months_to_reach(
    target: float, current: float, monthly: float, annual_rate: float, limit_years: int = 100
) -> int | None:
    """Months until the balance reaches ``target`` (None if it never does within the limit)."""
    if current >= target:
        return 0
    balance, r = current, annual_rate / 100 / 12
    for month in range(1, limit_years * 12 + 1):
        balance = balance * (1 + r) + monthly
        if balance >= target:
            return month
    return None


@dataclass(frozen=True)
class Scenario:
    label: str  # "low" | "base" | "high"
    annual_rate: float
    projected: float
    gap: float  # target minus projected; <= 0 means the target is reached


@dataclass(frozen=True)
class Projection:
    target: float
    current: float
    monthly: float
    months: int
    base_rate: float
    scenarios: tuple[Scenario, ...]
    saved_without_growth: float  # current + deposits, with no return at all
    required_monthly_base: float
    required_monthly_low: float
    required_monthly_high: float
    on_track: bool  # base case reaches the target
    yearly: tuple[tuple[int, float, float, float], ...]  # (year, low, base, high) balances


def project(
    target: float, current: float, monthly: float, months: int, annual_rate: float
) -> Projection:
    if months <= 0:
        raise GoalMathError("The target date must be in the future.")
    rates = {"low": annual_rate - SPREAD, "base": annual_rate, "high": annual_rate + SPREAD}
    scenarios = tuple(
        Scenario(
            label, rate, (value := future_value(current, monthly, rate, months)), target - value
        )
        for label, rate in rates.items()
    )
    base = scenarios[1]
    yearly = tuple(
        (
            year,
            *(future_value(current, monthly, rates[k], year * 12) for k in ("low", "base", "high")),
        )
        for year in range(0, months // 12 + 1)
    )
    return Projection(
        target=target, current=current, monthly=monthly, months=months, base_rate=annual_rate,
        scenarios=scenarios,
        saved_without_growth=current + monthly * months,
        required_monthly_base=required_monthly(target, current, rates["base"], months),
        required_monthly_low=required_monthly(target, current, rates["low"], months),
        required_monthly_high=required_monthly(target, current, rates["high"], months),
        on_track=base.gap <= 0,
        yearly=yearly,
    )
