"""Token and cost tally for one question.

Every model call reports its token counts to the meter of the question it belongs to, so
"what did that answer cost?" has one number. The meter lives in a context variable (like
the call id), so worker threads of the same question add to the same tally.

Costs are **estimates**: token counts times the list prices in ``config.yaml`` (``pricing:``,
dollars per million tokens). A model with no price listed counts tokens but gives no cost.
Cached-input discounts are not applied, so the real bill can be a little lower.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Price:
    input: float  # dollars per million input tokens
    output: float = 0.0  # dollars per million output tokens (embeddings have none)


@dataclass(frozen=True)
class Usage:
    """What one question used. ``cost_usd`` is None if any model used has no listed price."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embed_tokens: int = 0
    cost_usd: float | None = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.embed_tokens

    def describe(self) -> str:
        """One plain line: '1,613 in / 130 out tokens, about $0.0009'."""
        text = f"{self.input_tokens + self.embed_tokens:,} in / {self.output_tokens:,} out tokens"
        if self.cost_usd is not None:
            text += f", about ${self.cost_usd:.4f}"
        return text


@dataclass
class UsageMeter:
    prices: dict[str, Price] = field(default_factory=dict)
    _calls: int = 0
    _in: int = 0
    _out: int = 0
    _embed: int = 0
    _cost: float = 0.0
    _priced: bool = True
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, model: str, input_tokens: int, output_tokens: int, embedding: bool) -> None:
        price = self.prices.get(model)
        with self._lock:
            self._calls += 1
            if embedding:
                self._embed += input_tokens
            else:
                self._in += input_tokens
                self._out += output_tokens
            if price is None:
                self._priced = False
            else:
                self._cost += (input_tokens * price.input + output_tokens * price.output) / 1e6

    def snapshot(self) -> Usage:
        with self._lock:
            return Usage(
                self._calls, self._in, self._out, self._embed,
                round(self._cost, 9) if self._priced else None,
            )


_meter: ContextVar[UsageMeter | None] = ContextVar("usage_meter", default=None)


@contextmanager
def usage_context(prices: dict[str, Price] | None = None) -> Iterator[UsageMeter]:
    """Tally model calls made inside the block (worker threads copy the context, so they count)."""
    meter = UsageMeter(prices=prices or {})
    token = _meter.set(meter)
    try:
        yield meter
    finally:
        _meter.reset(token)


def record(model: str, response: object, embedding: bool = False) -> None:
    """Add one model response's tokens to the running question's tally (never raises)."""
    meter = _meter.get()
    usage = getattr(response, "usage", None)
    if meter is None or usage is None:
        return
    try:
        prompt = getattr(usage, "prompt_tokens", None)
        if not isinstance(prompt, int):
            return
        completion = getattr(usage, "completion_tokens", 0)
        meter.add(model, prompt, completion if isinstance(completion, int) else 0, embedding)
    except Exception as exc:  # a tally problem must never stop an answer
        log.warning("usage not recorded error=%s", type(exc).__name__)
