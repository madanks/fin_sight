"""Portfolio arithmetic, all in Python: values, gains, weights, allocation, observations.

The model never computes any of this; it explains the result. The observations are plain
facts about the holdings ("one holding is 31% of the portfolio"), never advice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.core.portfolio import Holding

LARGE_POSITION = 0.25  # one holding above this share of the value is called out
FEW_HOLDINGS = 5
STOCK_HEAVY = 0.90


@dataclass(frozen=True)
class Position:
    holding: Holding
    price: float | None  # None = no price could be found
    value: float | None = None
    gain: float | None = None
    gain_percent: float | None = None
    weight: float | None = None  # share of the total value, 0..1


@dataclass(frozen=True)
class Analysis:
    positions: list[Position]
    total_value: float
    total_cost: float  # cost of the priced holdings only (so gain compares like with like)
    gain: float
    gain_percent: float | None
    allocation: dict[str, float]  # asset class -> share of value, 0..1
    unpriced: list[str]
    observations: list[str] = field(default_factory=list)


def analyze(holdings: list[Holding], prices: dict[str, float | None]) -> Analysis:
    """Value the holdings at ``prices`` (symbol -> price, None when unavailable)."""
    priced = [(h, prices.get(h.symbol)) for h in holdings]
    total_value = sum(h.shares * p for h, p in priced if p is not None)
    total_cost = sum(h.cost_basis for h, p in priced if p is not None)

    positions: list[Position] = []
    by_class: dict[str, float] = {}
    for h, price in priced:
        if price is None:
            positions.append(Position(h, None))
            continue
        value = h.shares * price
        gain = value - h.cost_basis
        positions.append(
            Position(
                h, price, value, gain,
                gain / h.cost_basis * 100 if h.cost_basis else None,
                value / total_value if total_value else None,
            )
        )
        by_class[h.asset_class] = by_class.get(h.asset_class, 0.0) + value
    allocation = (
        {k: v / total_value for k, v in sorted(by_class.items(), key=lambda kv: -kv[1])}
        if total_value else {}
    )
    unpriced = [p.holding.symbol for p in positions if p.price is None]
    gain = total_value - total_cost
    return Analysis(
        positions=positions,
        total_value=total_value,
        total_cost=total_cost,
        gain=gain,
        gain_percent=gain / total_cost * 100 if total_cost else None,
        allocation=allocation,
        unpriced=unpriced,
        observations=_observations(holdings, positions, allocation, unpriced),
    )


def _observations(holdings, positions, allocation, unpriced) -> list[str]:
    notes: list[str] = []
    if not holdings:
        return notes
    for p in sorted((p for p in positions if p.weight), key=lambda p: -p.weight):
        if p.weight > LARGE_POSITION:
            notes.append(
                f"{p.holding.symbol} is {p.weight * 100:.0f}% of the portfolio's value, so its "
                "moves affect the total a lot."
            )
    if len(holdings) < FEW_HOLDINGS:
        notes.append(f"The portfolio has only {len(holdings)} holdings, so it is less spread out.")
    if allocation and "bond" not in allocation and not unpriced:
        notes.append("The portfolio has no bond holdings.")
    if allocation.get("stock", 0) >= STOCK_HEAVY:
        notes.append(f"Stocks are {allocation['stock'] * 100:.0f}% of the portfolio's value.")
    if unpriced:
        notes.append(
            f"No price was available for {', '.join(unpriced)}; they are left out of the totals."
        )
    return notes
