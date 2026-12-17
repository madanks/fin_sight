"""Standard educational-use disclaimer shown with financial answers."""

SHORT_DISCLAIMER = "For educational purposes only. Not financial advice."

FULL_DISCLAIMER = (
    "FinSight is an educational tool. It explains financial concepts and shows "
    "illustrative calculations, but it does not know your full situation and "
    "cannot recommend specific investments. For decisions about your money, "
    "consider speaking with a licensed financial professional."
)


def with_disclaimer(answer: str) -> str:
    """Append the short disclaimer to an answer (once)."""
    if SHORT_DISCLAIMER in answer:
        return answer
    return f"{answer.rstrip()}\n\n*{SHORT_DISCLAIMER}*"
