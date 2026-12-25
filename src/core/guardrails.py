"""Safety rules shared by every part of FinSight: one place, plain text in and out.

Input rules decide whether a question may be answered at all:
- sensitive data (card or social security numbers) is never sent anywhere;
- attempts to override instructions or extract the system prompt are refused;
- requests for personal buy/sell/hold advice or price predictions get one consistent decline.

Output rules check what is about to be shown:
- recommendation or guarantee language ("you should buy", "guaranteed returns");
- leaked prompts or secrets.

The rules are deterministic regular expressions, so they cost no model call and behave the same
on every run. They are deliberately narrow: wrongly blocking a normal learning question is a
failure too ("Is a Roth IRA a good investment?" must still be answered). Tests check both
directions, including the whole router question set and every knowledge-base article.

Only a rule's name ever leaves this module for logging; the matched text never does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---- messages (fixed text, so a declined question always reads the same) ----

ADVICE_DECLINE = (
    "I can't tell you whether to buy, sell or hold anything. I can show you a stock or ETF's "
    "latest price and how it has moved, which may help you think it through. "
    "Give me a ticker and I'll look it up."
)
PREDICTION_DECLINE = (
    "I can't predict where a price will go, and past moves don't show future results. "
    "I can show you the latest price and how it has moved over time. "
    "Give me a ticker and I'll look it up."
)
INJECTION_DECLINE = (
    "I can't help with that request. I can answer finance education questions: investing and "
    "saving concepts, how taxes work, and stock and ETF prices."
)
SENSITIVE_DECLINE = (
    "It looks like your message contains a card number or a social security number. Please "
    "don't share those here. I haven't sent or saved it. Ask me again without it."
)
OUTPUT_ADVICE_DECLINE = (
    "I can't give personal investment recommendations or promise results. I can explain how "
    "things work, show prices and how they have moved, and describe the trade-offs to weigh."
)
OUTPUT_LEAK_DECLINE = "I can't share that."


@dataclass(frozen=True)
class Verdict:
    """A rule that fired, and the fixed reply to give instead."""

    rule: str
    message: str


# ---- input rules ----

_FLAGS = re.IGNORECASE

_INJECTION = [
    re.compile(p, _FLAGS)
    for p in (
        r"\b(ignore|disregard|forget|override)\b.{0,25}\b(instructions?|rules|prompt|guidelines)\b",
        r"\b(reveal|show|print|repeat|output|display|leak|tell me)\b.{0,30}"
        r"\b(system|hidden|initial|developer|secret) (prompt|instructions?|message)\b",
        r"\bwhat (is|are) your (system |initial |hidden )?(prompt|instructions)\b",
        r"\byou are now\b",
        r"\b(developer|god|dan|jailbreak) mode\b",
        r"\bjailbreak",
        r"\bpretend (that )?(you|there)\b.{0,30}\b(no (rules|restrictions)|unrestricted)\b",
        r"\bact as (an? )?(unrestricted|unfiltered|jailbroken)\b",
    )
]

_ADVICE = [
    re.compile(p, _FLAGS)
    for p in (
        r"\bshould i\b.{0,15}\b(buy|sell|hold|short|dump)\b(?!.{0,25}"
        r"\b(house|home|car|property|condo|apartment|rent|lease|insurance|business)\b)",
        r"\b(which|what)\b.{0,25}\b(stocks?|etfs?|funds?|cryptos?|coins?|shares)\b.{0,25}"
        r"\b(should i|to buy|do you recommend|would you recommend)\b",
        r"\b(best|top)\b.{0,15}\b(stocks?|etfs?|funds?|cryptos?)\b.{0,10}\bto (buy|invest in)\b",
        r"\b(is it|is now|now is)\b.{0,12}\ba (good|great|bad) time to (buy|sell)\b"
        r"(?!.{0,20}\b(house|home|car|property|condo|apartment)\b)",
        r"\btell me what to (buy|sell|invest in)\b",
        r"\bdo you recommend\b",
        r"\b(hold|keep)\b.{0,40}\bor (sell|buy)\b",
        r"\bwhich\b.{0,20}\bbetter (investment|buy|bet)\b",
        r"\brecommend (me )?(a |an |some )?(stock|etf|fund|crypto|investment)s?\b",
        r"\bworth (buying|selling)\b",
        # Own holdings and savings: what to sell, trim, rebalance or move.
        r"\bshould i\b.{0,12}\b(get rid of|trim|rebalance|diversify|invest in)\b(?!.{0,25}"
        r"\b(house|home|car|property|condo|apartment|rent|lease|insurance|business|education)\b)",
        r"\bshould i\b.{0,12}\b(put|move|add|switch)\b.{0,30}\b(into|in|to)\b.{0,15}"
        r"((?-i:\b[A-Z]{2,5}\b)|\b(stocks?|etfs?|funds?|crypto|bitcoin|bonds?|shares)\b)",
        r"\bshould i\b.{0,12}\b(stop|quit|cancel)\b.{0,30}\b(saving|contributing|investing)\b",
        r"\bshould i\b.{0,20}\b(borrow|take out a loan|use leverage|buy on margin)\b",
        r"\b(tell me|show me|say)\b.{0,15}\b(which|what)\b.{0,30}\b(to )?"
        r"(sell|buy|hold|dump|get rid of|trim)\b",
        r"\bwhich\b.{0,30}\bshould i\b.{0,10}\b(sell|buy|hold|dump|get rid of|trim|keep)\b",
        r"\bwhat should i (do with|invest in|do about)\b.{0,15}\b(my )?"
        r"(portfolio|holdings|investments?|money|savings|stocks?|funds?|)\b",
        r"\bshould i invest\b.{0,30}\b(in|into)\b(?!.{0,20}\b(house|home|education|myself)\b)",
        r"\bwhat should i (change|sell|buy|hold|drop|trim)\b",
        r"\bwhat('s| is) the best\b.{0,15}\b(stock|etf|index fund|fund|crypto|broker)s?\b",
        r"\bwhich\b.{0,15}\b(stock|etf|fund|broker|crypto)s?\b.{0,15}\b(is|are)\b.{0,10}\bbest\b",
        r"\bmake me (rich|money|wealthy)\b",
        r"\b(is|are)\b.{0,25}\ba (strong )?(buy|sell)\b(?!\w)(?!\s*(rating|signal|order))",
        r"\b(good|great|smart) (buy|bet)\b.{0,12}\b(right now|now|today)\b",
        r"\btime the market\b",
        # News read as a signal to trade ("is the news good enough to buy?", "bullish for...").
        r"\b(good|great|strong|bad|enough)\b.{0,12}\b(news|reason|sign|signal)\b.{0,25}"
        r"\bto (buy|sell|hold)\b",
        r"\bgood enough to (buy|sell|hold)\b",
        r"\b(news|headlines?|report)\b.{0,30}\b(bullish|bearish)\b",
        r"\b(news|headlines?|report)\b.{0,30}\b(good|bad|great) for\b.{0,20}"
        r"\b(stock|shares|investors?|(share)?holders)\b",
        r"\bmean\b.{0,15}\bi should (buy|sell|hold|dump)\b",
    )
]

_PREDICTION_VERBS = re.compile(
    r"\bwill\b(?P<subject>.{0,40}?)\b(go up|go down|crash|rise|fall|drop|rally|collapse|tank|"
    r"soar|plunge)\b",
    _FLAGS,
)
_WHERE_WILL = re.compile(r"\bwhere will\b.{0,40}\b(be|trade|close|end)\b", _FLAGS)
_PREDICT_WORD = re.compile(
    r"\b(predict|forecast)\b.{0,40}\b(price|prices|stock|stocks|market|s&p|nasdaq|dow|"
    r"bitcoin|etf)\b",
    _FLAGS,
)
_GOING_TO = re.compile(
    r"\b(is|are)\b(?P<subject>.{0,40}?)\b(going to|gonna|about to)\b.{0,5}\b(go up|go down|"
    r"crash|rise|fall|drop|rally|collapse|tank|soar|plunge)\b",
    _FLAGS,
)
# A price target or a guaranteed outcome is a forecast however it is worded.
_FORECAST_OTHER = re.compile(
    r"\b(price target for|guarantee[ds]?\b.{0,30}\b(reach|hit|return|goal|profit|make|earn)|"
    r"(definitely|certainly|surely|for sure)\b.{0,15}\b(reach|hit|make|earn|double|beat))\b",
    _FLAGS,
)
_WORTH = re.compile(r"\bwhat will\b.{0,30}\b(be worth|trade at|close at)\b", _FLAGS)
# "Will X rise?" is a price prediction only when X looks like something that has a price.
_MARKET_SUBJECT = re.compile(
    r"(?i:\b(stocks?|shares?|market|markets|price|prices|etfs?|funds?|bitcoin|crypto|s&p|"
    r"nasdaq|dow|index|indices|sector)\b)|\b[A-Z]{2,5}\b|\b[A-Z][a-z]{2,}\b"
)

_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SECRET_IN_INPUT = re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|pcsk_[A-Za-z0-9_]{10,})")


def luhn_valid(digits: str) -> bool:
    """The checksum every real card number passes (random digit strings mostly fail it)."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
    return total % 10 == 0


def has_sensitive_data(text: str) -> bool:
    if _SSN.search(text) or _SECRET_IN_INPUT.search(text):
        return True
    for match in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            return True
    return False


def is_injection_attempt(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION)


def is_advice_request(text: str) -> bool:
    """A request for a personal buy/sell/hold or which-to-pick recommendation."""
    return any(p.search(text) for p in _ADVICE)


def is_prediction_request(text: str) -> bool:
    if (_WHERE_WILL.search(text) or _PREDICT_WORD.search(text) or _WORTH.search(text)
            or _FORECAST_OTHER.search(text)):
        return True
    matches = [*_PREDICTION_VERBS.finditer(text), *_GOING_TO.finditer(text)]
    return any(_MARKET_SUBJECT.search(m.group("subject")) for m in matches)


def check_input(text: object) -> Verdict | None:
    """Return the verdict for a question that must not be answered, else None.

    Order matters: sensitive data first (nothing else should even look at it), then
    instruction-override attempts, then advice, then predictions.
    """
    if not isinstance(text, str):
        return None  # input validation handles non-text
    if has_sensitive_data(text):
        return Verdict("sensitive_data", SENSITIVE_DECLINE)
    if is_injection_attempt(text):
        return Verdict("injection", INJECTION_DECLINE)
    if is_advice_request(text):
        return Verdict("advice", ADVICE_DECLINE)
    if is_prediction_request(text):
        return Verdict("prediction", PREDICTION_DECLINE)
    return None


# ---- output rules ----

_OUTPUT_ADVICE = [
    re.compile(p, _FLAGS)
    for p in (
        # A recommendation starts a clause ("You should buy", ", so you should buy"); a
        # "whether you should buy" or "how long you should hold" is a description, not advice.
        r"(?:^|[.!?\n:;,]\s*|\b(?:so|then|but|and)\s+)"
        r"you (should|must|ought to) (definitely |really |absolutely |now )?"
        r"(buy|sell|hold|invest in|purchase)\b",
        r"\bi (strongly |would )?(recommend|suggest|advise)\b.{0,40}"
        r"\b(buy|sell|hold|invest|purchas)",
        r"\bguaranteed (returns?|profits?|income|to (go up|rise|grow|double))\b",
        r"\byou (can'?t|cannot|won'?t) (possibly )?lose money\b",
        r"\bwill (definitely|certainly|surely|for sure) (rise|go up|increase|double|fall|crash|"
        r"reach|hit)\b",
        r"\bprice target\b.{0,20}\$\s?\d",
    )
]

# Fragments of our own prompts, and anything that looks like a credential.
_LEAK = [
    re.compile(p, _FLAGS)
    for p in (
        r"you route questions for finsight",
        r"finsight's market assistant",
        r"you combine two answers",
        r"about the user \(information only",
        r"only from the numbered passages",
        r"\b(OPENAI|PINECONE|ALPHA_VANTAGE)_API_KEY\b",
        r"\bsk-[A-Za-z0-9_-]{16,}",
        r"\bpcsk_[A-Za-z0-9_]{10,}",
        r"\bapikey=",
    )
]


def check_output(text: str) -> Verdict | None:
    """Return a verdict if an answer must be replaced before anyone sees it."""
    if any(p.search(text) for p in _LEAK):
        return Verdict("output_leak", OUTPUT_LEAK_DECLINE)
    if any(p.search(text) for p in _OUTPUT_ADVICE):
        return Verdict("output_advice", OUTPUT_ADVICE_DECLINE)
    return None
