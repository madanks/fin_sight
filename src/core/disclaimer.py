"""Standard educational-use disclaimer shown with financial answers."""

SHORT_DISCLAIMER = "For educational purposes only. Not financial advice."

TAX_DISCLAIMER = (
    "For educational purposes only. Not tax or financial advice. Tax rules change "
    "and depend on your situation; check with a qualified tax professional."
)

MARKET_DISCLAIMER = (
    "Prices may be delayed or cached. For educational purposes only. "
    "Not financial advice, and not a prediction of future prices."
)

NEWS_DISCLAIMER = (
    "Headlines come from third parties and FinSight has not verified them. For educational "
    "purposes only. Not financial advice, and not a prediction of future prices."
)

PORTFOLIO_DISCLAIMER = (
    "Based only on the holdings you entered, with prices that may be delayed or cached. "
    "For educational purposes only. Not financial advice, and not a recommendation to buy, "
    "sell or rebalance."
)

GOALS_DISCLAIMER = (
    "These projections use assumed returns, not predictions: real returns vary and can be "
    "negative. For educational purposes only. Not financial advice."
)

FULL_DISCLAIMER = (
    "FinSight is an educational tool. It explains financial concepts and shows "
    "illustrative calculations, but it does not know your full situation and "
    "cannot recommend specific investments. For decisions about your money, "
    "consider speaking with a licensed financial professional."
)


def with_disclaimer(answer: str, disclaimer: str = SHORT_DISCLAIMER) -> str:
    """Append a disclaimer to an answer (once). Defaults to the short one."""
    if disclaimer in answer:
        return answer
    return f"{answer.rstrip()}\n\n*{disclaimer}*"


KNOWN_DISCLAIMERS = (
    SHORT_DISCLAIMER, TAX_DISCLAIMER, MARKET_DISCLAIMER, NEWS_DISCLAIMER, PORTFOLIO_DISCLAIMER,
    GOALS_DISCLAIMER,
)


def strip_disclaimers(answer: str) -> str:
    """Remove the standard disclaimer lines that ``with_disclaimer`` added."""
    for disclaimer in KNOWN_DISCLAIMERS:
        answer = answer.replace(f"\n\n*{disclaimer}*", "").replace(f"*{disclaimer}*", "")
    return answer.rstrip()
