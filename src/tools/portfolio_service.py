"""Portfolio service: read and value holdings, and propose (never make) changes.

``approve`` and ``reject`` exist for the UI's buttons only; nothing the model can call reaches
them. Every proposal is built here, in code, from validated numbers and the holdings as they
are right now, so a model cannot sneak a different change in.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from src.core.approval import ApprovalError, Change, Proposal, ProposalRegistry
from src.core.portfolio import (
    MAX_HOLDINGS,
    Holding,
    PortfolioError,
    PortfolioStore,
    clean_holding,
    parse_holdings_csv,
)
from src.tools.market_data import MarketData
from src.tools.market_types import MarketDataError
from src.tools.portfolio_analysis import Analysis, analyze
from src.utils.logging import get_logger
from src.utils.validation import ValidationError, clean_ticker

log = get_logger(__name__)

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_portfolio.csv"


@dataclass(frozen=True)
class Valuation:
    analysis: Analysis
    data_notes: list[str]


@dataclass(frozen=True)
class ApprovalResult:
    message: str
    changed: int


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _shares(value: float) -> str:
    return f"{value:,.4f}".rstrip("0").rstrip(".")


class PortfolioService:
    def __init__(
        self,
        store: PortfolioStore,
        market: MarketData,
        registry: ProposalRegistry | None = None,
    ):
        self.store = store
        # `is not None`: an empty registry is falsy (it has a length) but must still be used.
        self.registry = registry if registry is not None else ProposalRegistry()
        self._market = market

    # ---- reading ----

    def holdings(self, profile_id: str) -> list[Holding]:
        return self.store.list(profile_id)

    def value(self, profile_id: str) -> Valuation:
        """The holdings with live prices (cache first, never the budgeted backup)."""
        holdings = self.store.list(profile_id)
        prices: dict[str, float | None] = {}
        notes: list[str] = []
        for h in holdings:
            try:
                quote = self._market.get_quote(h.symbol, allow_backup=False)
            except (ValidationError, MarketDataError):
                prices[h.symbol] = None
                continue
            prices[h.symbol] = quote.price
            notes.append(f"{h.symbol} · {_source(quote.source)} · {quote.label}")
        return Valuation(analyze(holdings, prices), list(dict.fromkeys(notes)))

    # ---- proposing (nothing is saved here) ----

    def propose_add(
        self, profile_id: str, symbol: object, shares: object, avg_cost: object,
        asset_class: object = "stock", name: object = "",
    ) -> Proposal:
        new = clean_holding(symbol, shares, avg_cost, asset_class, name)
        current = self.store.get(profile_id, new.symbol)
        if current is None:
            self._room_for(profile_id, 1)
            after = new
            title = f"Add {_shares(new.shares)} shares of {new.symbol} at {_money(new.avg_cost)}"
        else:
            total = current.shares + new.shares
            blended = (current.cost_basis + new.cost_basis) / total
            after = replace(current, shares=round(total, 6), avg_cost=round(blended, 4))
            title = (
                f"Add {_shares(new.shares)} shares of {new.symbol} "
                f"(you will hold {_shares(after.shares)})"
            )
        return self._propose(profile_id, title, [Change(new.symbol, current, after)])

    def propose_set(
        self, profile_id: str, symbol: object, shares: object, avg_cost: object | None = None
    ) -> Proposal:
        sym = _symbol(symbol)
        current = self._must_hold(profile_id, sym)
        new = clean_holding(
            sym, shares, current.avg_cost if avg_cost is None else avg_cost,
            current.asset_class, current.name,
        )
        if (new.shares, new.avg_cost) == (current.shares, current.avg_cost):
            raise PortfolioError(f"{sym} already has those numbers.")
        title = f"Change {sym} to {_shares(new.shares)} shares at {_money(new.avg_cost)}"
        return self._propose(profile_id, title, [Change(sym, current, new)])

    def propose_remove(self, profile_id: str, symbol: object) -> Proposal:
        sym = _symbol(symbol)
        current = self._must_hold(profile_id, sym)
        return self._propose(profile_id, f"Remove {sym} from your portfolio",
                             [Change(sym, current, None)])

    def propose_import(self, profile_id: str, holdings: list[Holding], what: str) -> Proposal:
        """Add the holdings, or update ones already saved; holdings not listed stay."""
        changes = []
        for new in holdings:
            current = self.store.get(profile_id, new.symbol)
            if current is None or (current.shares, current.avg_cost, current.asset_class) != (
                new.shares, new.avg_cost, new.asset_class
            ):
                changes.append(Change(new.symbol, current, new))
        if not changes:
            raise PortfolioError("Those holdings are already in your portfolio.")
        self._room_for(profile_id, sum(1 for c in changes if c.before is None))
        return self._propose(profile_id, f"Import {len(changes)} holdings from {what}", changes)

    def propose_sample(self, profile_id: str) -> Proposal:
        if self.store.list(profile_id):
            raise PortfolioError(
                "The sample portfolio can only be loaded into an empty portfolio."
            )
        holdings = parse_holdings_csv(SAMPLE_CSV.read_text(encoding="utf-8"))
        return self.propose_import(profile_id, holdings, "the sample portfolio")

    def propose_csv(self, profile_id: str, text: object) -> Proposal:
        return self.propose_import(profile_id, parse_holdings_csv(text), "your file")

    # ---- deciding (called by the UI buttons only) ----

    def approve(self, proposal_id: str, profile_id: str) -> ApprovalResult:
        approved = self.registry.approve(proposal_id, profile_id, kind="portfolio")
        try:
            changed = self.store.apply_approved(approved)
        except PortfolioError as exc:
            raise ApprovalError(str(exc)) from None
        return ApprovalResult(f"Saved: {approved.proposal.title}.", changed)

    def reject(self, proposal_id: str, profile_id: str) -> None:
        self.registry.reject(proposal_id, profile_id)

    # ---- helpers ----

    def _propose(self, profile_id: str, title: str, changes: list[Change]) -> Proposal:
        return self.registry.create(profile_id, title, changes)

    def _must_hold(self, profile_id: str, symbol: str) -> Holding:
        current = self.store.get(profile_id, symbol)
        if current is None:
            raise PortfolioError(f"{symbol} is not in your portfolio.")
        return current

    def _room_for(self, profile_id: str, new_holdings: int) -> None:
        if len(self.store.list(profile_id)) + new_holdings > MAX_HOLDINGS:
            raise PortfolioError(f"A portfolio can hold at most {MAX_HOLDINGS} holdings.")


def _symbol(raw: object) -> str:
    try:
        return clean_ticker(raw)
    except ValidationError as exc:
        raise PortfolioError(str(exc)) from None


def _source(name: str) -> str:
    from src.tools.market_types import source_name

    return source_name(name)


def describe(proposal: Proposal) -> list[str]:
    """Plain-language lines for an approval card: what each change does."""
    lines = []
    for c in proposal.changes:
        if c.before is None:
            a = c.after
            lines.append(f"Add {c.symbol}: {_shares(a.shares)} shares at {_money(a.avg_cost)}")
        elif c.after is None:
            lines.append(f"Remove {c.symbol}: {_shares(c.before.shares)} shares")
        else:
            b, a = c.before, c.after
            lines.append(
                f"Update {c.symbol}: {_shares(b.shares)} shares at {_money(b.avg_cost)} "
                f"→ {_shares(a.shares)} shares at {_money(a.avg_cost)}"
            )
    return lines

