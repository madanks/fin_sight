"""The single gateway to OpenAI.

Every agent calls the model through ``LLMClient`` so retries, timeouts and
parameter handling live in one place.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.core.config import Settings, get_settings
from src.core.tooling import ToolRegistry, ToolResult
from src.core.tracing import span, usage_outputs
from src.core.usage import record
from src.utils.logging import get_logger

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)

# How many times the model may ask for tools before it must give a final answer.
MAX_TOOL_ROUNDS = 4


@dataclass(frozen=True)
class ToolRun:
    """The outcome of ``complete_with_tools``."""

    answer: str
    calls: list[ToolResult] = field(default_factory=list)  # every tool call, in order
    rounds: int = 1  # model calls made
    exhausted: bool = False  # True if the round limit forced the final answer


# Errors that are worth retrying: temporary network, load or rate problems.
_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)


class LLMClient:
    def __init__(self, settings: Settings | None = None, client: OpenAI | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = client  # built lazily so importing never needs a key

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            key = self._settings.secrets.require("openai_api_key")
            self._client = OpenAI(
                api_key=key, timeout=self._settings.llm.timeout_seconds, max_retries=0
            )
        return self._client

    def _with_retry(self, fn):
        cfg = self._settings.llm
        wrapped = retry(
            retry=retry_if_exception_type(_RETRYABLE),
            stop=stop_after_attempt(cfg.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=10),
            reraise=True,
            before_sleep=lambda state: log.warning(
                "llm call failed error=%s attempt=%d; retrying",
                type(state.outcome.exception()).__name__, state.attempt_number,
            ),
        )(fn)
        try:
            return wrapped()
        except Exception as exc:
            # Only the error type is logged: provider messages can echo parts of the request.
            log.error("llm call failed for good error=%s", type(exc).__name__)
            raise

    def _call(self, kind: str, fn, model: str | None = None, **info: Any):
        """Run one model call with retries, as one traced step (counts and tokens only)."""
        if model is None:
            model = self._settings.embeddings.model if kind == "embed" else self._settings.llm.model
        meta = {"ls_provider": "openai", "ls_model_name": model}
        with span(f"llm.{kind}", "llm", inputs=info, metadata=meta) as sp:
            response = self._with_retry(fn)
            sp.set(**usage_outputs(response))
            record(model, response, embedding=(kind == "embed"))
            return response

    def _options(self, model: str | None = None) -> dict[str, Any]:
        cfg = self._settings.llm
        opts: dict[str, Any] = {
            "model": model or cfg.model, "max_completion_tokens": cfg.max_output_tokens
        }
        if cfg.temperature is not None:  # only send when explicitly configured
            opts["temperature"] = cfg.temperature
        return opts

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return the model's text reply for a list of chat messages."""
        start = time.perf_counter()
        response = self._call(
            "complete",
            lambda: self.client.chat.completions.create(messages=messages, **self._options()),
            messages=len(messages),
        )
        self._log_call("complete", start, response, messages=len(messages))
        return (response.choices[0].message.content or "").strip()

    def complete_structured(
        self, messages: list[dict[str, str]], schema: type[T], model: str | None = None
    ) -> T:
        """Return a reply parsed into a Pydantic model (structured outputs).

        ``model`` picks a different model for this one call (the router uses a cheaper one).
        """
        start = time.perf_counter()
        response = self._call(
            "complete_structured",
            lambda: self.client.chat.completions.parse(
                messages=messages, response_format=schema, **self._options(model)
            ),
            model=model, messages=len(messages), schema=schema.__name__,
        )
        self._log_call(
            "complete_structured", start, response, model=model, messages=len(messages)
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ValueError("The model did not return a valid structured reply.")
        return parsed

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        registry: ToolRegistry,
        max_rounds: int = MAX_TOOL_ROUNDS,
    ) -> ToolRun:
        """Let the model call tools until it answers in text.

        Each round the model may ask for one or more tools; the registry runs them (never
        raising) and their output goes back as ``tool`` messages. After ``max_rounds``
        rounds the model is told not to call tools so a reply is always produced.
        """
        convo: list[dict[str, Any]] = list(messages)
        tools = registry.schemas() or None
        records: list[ToolResult] = []

        for round_no in range(1, max_rounds + 1):
            message = self._chat(convo, tools, None, round_no)
            calls = message.tool_calls or []
            if not calls:
                log.info(
                    "tools finished rounds=%d tool_calls=%d failed=%d",
                    round_no, len(records), sum(not r.ok for r in records),
                )
                return ToolRun(_text(message), records, rounds=round_no)
            convo.append(_assistant_message(message))
            for call in calls:
                result = registry.execute(call.function.name, call.function.arguments)
                records.append(result)
                convo.append({"role": "tool", "tool_call_id": call.id, "content": result.content})

        log.warning("tool rounds exhausted rounds=%d; requesting a final answer", max_rounds)
        message = self._chat(convo, tools, "none", max_rounds + 1)
        return ToolRun(_text(message), records, rounds=max_rounds + 1, exhausted=True)

    def _chat(self, convo: list[dict[str, Any]], tools, tool_choice, round_no: int) -> Any:
        extra: dict[str, Any] = {}
        if tools:
            extra["tools"] = tools
            if tool_choice:
                extra["tool_choice"] = tool_choice
        start = time.perf_counter()
        response = self._call(
            "complete_with_tools",
            lambda: self.client.chat.completions.create(
                messages=convo, **self._options(), **extra
            ),
            messages=len(convo), round=round_no, tools=len(tools or []),
        )
        self._log_call(
            "complete_with_tools", start, response,
            messages=len(convo), round=round_no, tools=len(tools or []),
        )
        return response.choices[0].message

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        if not texts:
            return []
        emb = self._settings.embeddings
        start = time.perf_counter()
        response = self._call(
            "embed",
            lambda: self.client.embeddings.create(model=emb.model, input=texts),
            texts=len(texts),
        )
        log.debug(
            "llm embed model=%s texts=%d duration_ms=%d",
            emb.model, len(texts), (time.perf_counter() - start) * 1000,
        )
        return [item.embedding for item in response.data]

    def _log_call(
        self, kind: str, start: float, response: Any, model: str | None = None, **extra: int
    ) -> None:
        usage = getattr(response, "usage", None)
        log.info(
            "llm %s model=%s duration_ms=%d prompt_tokens=%s completion_tokens=%s %s",
            kind,
            model or self._settings.llm.model,
            (time.perf_counter() - start) * 1000,
            getattr(usage, "prompt_tokens", "?"),
            getattr(usage, "completion_tokens", "?"),
            " ".join(f"{k}={v}" for k, v in extra.items()),
        )


def _text(message: Any) -> str:
    return (message.content or "").strip()


def _assistant_message(message: Any) -> dict[str, Any]:
    """The model's tool request, as a message to send back with the tool results."""
    return {
        "role": "assistant",
        "content": message.content,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls
        ],
    }
