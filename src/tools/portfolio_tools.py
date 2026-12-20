"""Portfolio tools for the model: read the user's holdings, and *propose* changes.

Bound to one profile and one request. There is deliberately no approve tool: a proposal
tool only records a proposal (in ``collected``) and tells the model it is waiting for the
user. Saving happens when the person presses Approve in the UI (see ``approval.py``).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.core.approval import ApprovalError, Proposal
from src.core.portfolio import ASSET_CLASSES, PortfolioError
from src.core.tooling import Tool, ToolError
from src.tools.portfolio_analysis import Analysis
from src.tools.portfolio_service import PortfolioService, describe
from src.utils.logging import get_logger

log = get_logger(__name__)

_WAITING = (
    "This is only a proposal. Nothing is saved until the user presses Approve on the card "
    "shown under your answer. Tell the user it is waiting for their approval; never say it "
    "was added, saved, changed or removed."
)


class NoArgs(BaseModel):
    pass


class AddArgs(BaseModel):
    symbol: str = Field(description="Ticker symbol of the holding, for example VTI.")
    shares: float = Field(description="Number of shares to add (more than 0).")
    avg_cost: float = Field(description="Price paid per share, in dollars.")
    asset_class: str = Field(
        default="stock",
        description=f"One of: {', '.join(ASSET_CLASSES)}. Use bond for a bond fund or ETF.",
    )


class ChangeArgs(BaseModel):
    symbol: str = Field(description="Ticker symbol of a holding the user already has.")
    shares: float = Field(description="The new total number of shares (not the number to add).")
    avg_cost: float | None = Field(
        default=None, description="The new average cost per share. Leave out to keep it."
    )


class RemoveArgs(BaseModel):
    symbol: str = Field(description="Ticker symbol of a holding the user already has.")


def analysis_result(analysis: Analysis, data_notes: list[str]) -> dict:
    """The model-facing view: every figure ready-made, rounded, nothing left to compute."""
    r = lambda v, d=2: None if v is None else round(v, d)  # noqa: E731
    return {
        "holdings": [
            {
                "symbol": p.holding.symbol,
                "name": p.holding.name or None,
                "asset_class": p.holding.asset_class,
                "shares": r(p.holding.shares, 4),
                "average_cost": r(p.holding.avg_cost),
                "price": r(p.price),
                "value": r(p.value),
                "gain": r(p.gain),
                "gain_percent": r(p.gain_percent),
                "weight_percent": None if p.weight is None else r(p.weight * 100, 1),
            }
            for p in analysis.positions
        ],
        "holding_count": len(analysis.positions),
        "total_value": r(analysis.total_value),
        "total_cost": r(analysis.total_cost),
        "total_gain": r(analysis.gain),
        "total_gain_percent": r(analysis.gain_percent),
        "allocation_percent": {k: r(v * 100, 1) for k, v in analysis.allocation.items()},
        "observations": analysis.observations,
        "price_sources": data_notes,
        "note": (
            "Totals cover only holdings that have a price. Describe the facts; do not tell the "
            "user to buy, sell or rebalance."
        ),
    }


def build_portfolio_tools(
    service: PortfolioService, profile_id: str, collected: list[Proposal]
) -> list[Tool]:
    """Tools for one profile. Proposals made by the model are appended to ``collected``."""

    def propose(make) -> dict:
        try:
            proposal = make()
        except (PortfolioError, ApprovalError) as exc:
            raise ToolError(str(exc)) from None
        collected.append(proposal)
        log.info("proposal made by model id=%s changes=%d", proposal.id, len(proposal.changes))
        return {
            "status": "waiting_for_user_approval",
            "proposed": proposal.title,
            "changes": describe(proposal),
            "note": _WAITING,
        }

    def get_portfolio(_: NoArgs) -> dict:
        holdings = service.holdings(profile_id)
        if not holdings:
            return {
                "holding_count": 0,
                "note": "The user's portfolio is empty. They can add holdings, or you can "
                "propose loading the sample portfolio.",
            }
        valuation = service.value(profile_id)
        return analysis_result(valuation.analysis, valuation.data_notes)

    return [
        Tool(
            name="get_portfolio",
            description=(
                "Get the user's saved holdings with current prices, values, gains, weights, "
                "allocation by asset class and a few plain observations. Use it for any "
                "question about the user's own portfolio."
            ),
            args_model=NoArgs,
            run=get_portfolio,
        ),
        Tool(
            name="propose_add_holding",
            description=(
                "Propose adding shares of a holding to the user's portfolio (it combines with "
                "an existing holding of the same symbol). Only a proposal: the user must approve."
            ),
            args_model=AddArgs,
            run=lambda a: propose(
                lambda: service.propose_add(
                    profile_id, a.symbol, a.shares, a.avg_cost, a.asset_class
                )
            ),
        ),
        Tool(
            name="propose_change_holding",
            description=(
                "Propose changing the share count (and optionally the average cost) of a "
                "holding the user already has. Only a proposal: the user must approve."
            ),
            args_model=ChangeArgs,
            run=lambda a: propose(
                lambda: service.propose_set(profile_id, a.symbol, a.shares, a.avg_cost)
            ),
        ),
        Tool(
            name="propose_remove_holding",
            description=(
                "Propose removing a holding from the user's portfolio. Only a proposal: the "
                "user must approve."
            ),
            args_model=RemoveArgs,
            run=lambda a: propose(lambda: service.propose_remove(profile_id, a.symbol)),
        ),
        Tool(
            name="propose_load_sample_portfolio",
            description=(
                "Propose loading the 7-holding sample portfolio, for a user with an empty "
                "portfolio who wants something to explore. Only a proposal."
            ),
            args_model=NoArgs,
            run=lambda _: propose(lambda: service.propose_sample(profile_id)),
        ),
    ]
