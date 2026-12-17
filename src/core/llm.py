"""The single gateway to OpenAI.

Every agent calls the model through ``LLMClient`` so retries, timeouts and
parameter handling live in one place.
"""

from __future__ import annotations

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
from src.utils.logging import get_logger

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)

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
                "OpenAI call failed (%s); retry %d", state.outcome.exception(), state.attempt_number
            ),
        )(fn)
        return wrapped()

    def _options(self) -> dict[str, Any]:
        cfg = self._settings.llm
        opts: dict[str, Any] = {"model": cfg.model, "max_completion_tokens": cfg.max_output_tokens}
        if cfg.temperature is not None:  # only send when explicitly configured
            opts["temperature"] = cfg.temperature
        return opts

    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return the model's text reply for a list of chat messages."""
        response = self._with_retry(
            lambda: self.client.chat.completions.create(messages=messages, **self._options())
        )
        return (response.choices[0].message.content or "").strip()

    def complete_structured(self, messages: list[dict[str, str]], schema: type[T]) -> T:
        """Return a reply parsed into a Pydantic model (structured outputs)."""
        response = self._with_retry(
            lambda: self.client.chat.completions.parse(
                messages=messages, response_format=schema, **self._options()
            )
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ValueError("The model did not return a valid structured reply.")
        return parsed

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text."""
        if not texts:
            return []
        emb = self._settings.embeddings
        response = self._with_retry(
            lambda: self.client.embeddings.create(model=emb.model, input=texts)
        )
        return [item.embedding for item in response.data]
