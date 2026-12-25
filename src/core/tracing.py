"""Optional LangSmith tracing: one trace per question, shown as a tree of steps.

A trace shows what happened to a question: the guardrails and router, each
specialist, retrieval, every tool call and every model call (with tokens and
timing). It answers "why did this question go wrong?" without reading logs.

**Off unless asked for.** Tracing runs only when ``observability.enabled`` is true
in ``config.yaml`` *and* ``LANGSMITH_API_KEY`` is set. Otherwise every function here
does nothing and costs almost nothing. (LangGraph is told not to trace on its own; see
``Orchestrator._answer``.)

**Metadata only.** LangSmith is an outside service, so nothing a person typed or
the model wrote is sent: no questions, answers, passages, tool arguments or results,
profile names or goals, API keys. A span carries ids, counts, lengths, names,
token counts, scores and timings. This is enforced twice:

1. call sites pass only those values (see the ``inputs`` / ``outputs`` lambdas), and
2. ``scrub`` runs on everything just before it is sent (the SDK's ``hide_*`` hooks):
   it drops keys that sound like content and any text longer than ``MAX_TEXT``.

**Tracing never breaks the app.** Every call into the SDK is wrapped; a failure is
logged once as a warning and the question is still answered. An exception inside a
span is recorded by its type name only (messages can echo the request).

Each trace carries the session id and call id as metadata, so a slow or failed
question can be found in LangSmith from a log line, and a trace can be found in the
logs from its run id (``python scripts/trace_logs.py <call id>``).
"""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from src.utils.logging import current_call_id, current_session_id, get_logger

log = get_logger(__name__)

MAX_TEXT = 64  # longest string that may leave the machine
MAX_ITEMS = 20  # longest list that may leave the machine
_SAFE_TEXT = re.compile(r"^[\w .:,;=/()\-\[\]+%$#@|<>]*$")

# Keys that name content. Dropped even if a call site passes them by mistake.
_BLOCKED_KEYS = re.compile(
    r"question|query|answer|message|content|prompt|text|passage|history|profile|"
    r"name_of|goal|holding|symbol|ticker|argument|args|result|secret|api_?key|token_value|"
    r"password|authorization|url",
    re.IGNORECASE,
)
_ALLOWED_KEYS = frozenset(  # keys that look like content but are only counts or names
    {"messages", "tool_names", "query_chars", "text_chars", "prompt_tokens", "total_tokens",
     "completion_tokens", "input_tokens", "output_tokens", "tool_name", "profile_set",
     "has_profile", "goal_count", "holding_count", "argument_keys", "result_chars",
     "usage_metadata", "texts", "answer_chars", "question_chars", "message_count", "history_turns"}
)


def scrub(data: Any, _key: str = "") -> Any:
    """Keep only numbers, booleans and short plain text; drop anything that could be content."""
    if isinstance(data, Mapping):
        out = {}
        for key, value in data.items():
            k = str(key)
            if k not in _ALLOWED_KEYS and _BLOCKED_KEYS.search(k):
                continue
            out[k] = scrub(value, k)
        return out
    if isinstance(data, (list, tuple, set, frozenset)):
        items = list(data)[:MAX_ITEMS]
        return [s for s in (scrub(i) for i in items) if s is not _DROP]
    if data is None or isinstance(data, (bool, int, float)):
        return data
    if isinstance(data, str):
        if len(data) <= MAX_TEXT and _SAFE_TEXT.match(data):
            return data
        return _DROP if _key == "" else f"<text {len(data)} chars withheld>"
    return f"<{type(data).__name__}>"


_DROP: Any = object()


def _scrub_dict(data: dict) -> dict:
    cleaned = scrub(data)
    return cleaned if isinstance(cleaned, dict) else {}


class SpanHandle:
    """What the code inside a span can add: more outputs, more metadata, an error flag."""

    def __init__(self) -> None:
        self.outputs: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.error: str | None = None
        self.run_id: str | None = None

    def set(self, **outputs: Any) -> None:
        self.outputs.update(outputs)

    def meta(self, **metadata: Any) -> None:
        self.metadata.update(metadata)

    def fail(self, error_type: str) -> None:
        self.error = error_type


class _NullSpan(SpanHandle):
    def set(self, **outputs: Any) -> None:  # nothing is recorded
        pass

    def meta(self, **metadata: Any) -> None:
        pass

    def fail(self, error_type: str) -> None:
        pass


_NULL = _NullSpan()


class Tracer:
    """Creates spans. ``trace_factory`` is ``langsmith.trace`` unless a test passes a fake."""

    def __init__(
        self,
        enabled: bool = False,
        project: str = "finsight",
        app_version: str = "",
        client: Any = None,
        trace_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.project = project
        self.app_version = app_version
        self._client = client
        self._trace = trace_factory
        self.active = False
        self._warned = False
        if enabled:
            self.active = self._start()

    @classmethod
    def from_settings(cls, settings: Any) -> Tracer:
        obs = getattr(settings, "observability", None)
        key = getattr(settings.secrets, "langsmith_api_key", None)
        if not obs or not obs.enabled:
            return cls()
        if not key:
            log.info("tracing off: observability.enabled is true but LANGSMITH_API_KEY is not set")
            return cls()
        endpoint = os.environ.get("LANGSMITH_ENDPOINT") or None
        return cls(
            enabled=True, project=obs.project, app_version=settings.version,
            client=_make_client(key, endpoint),
        )

    def _start(self) -> bool:
        try:
            if self._trace is None:
                from langsmith import trace  # imported only when tracing is on

                self._trace = trace
                # The SDK sends nothing unless this is set; our own config is the switch.
                os.environ["LANGSMITH_TRACING"] = "true"
            log.info("tracing on provider=langsmith project=%s", self.project)
            return True
        except Exception as exc:
            log.warning("tracing off: could not start error=%s", type(exc).__name__)
            return False

    def _warn_once(self, what: str, exc: BaseException) -> None:
        if not self._warned:
            self._warned = True
            log.warning("tracing problem (shown once) step=%s error=%s", what, type(exc).__name__)

    @contextmanager
    def span(
        self,
        name: str,
        run_type: str = "chain",
        inputs: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        if not self.active:
            yield _NULL
            return
        handle = SpanHandle()
        meta = {
            "session_id": current_session_id(), "call_id": current_call_id(),
            "app_version": self.app_version, **(metadata or {}),
        }
        cm = run = None
        try:
            cm = self._trace(
                name, run_type, inputs=_scrub_dict(dict(inputs or {})),
                metadata=_scrub_dict(meta), project_name=self.project, client=self._client,
            )
            run = cm.__enter__()
            handle.run_id = str(getattr(run, "id", "")) or None
            if name == "question":  # lets a log line be matched to its trace
                log.info("trace started run=%s project=%s", handle.run_id, self.project)
        except Exception as exc:
            self._warn_once("start", exc)
            cm = run = None
        try:
            yield handle
        except BaseException as exc:
            handle.fail(type(exc).__name__)  # the type only: messages can echo the request
            self._finish(cm, run, handle)
            raise
        else:
            self._finish(cm, run, handle)

    def _finish(self, cm: Any, run: Any, handle: SpanHandle) -> None:
        if cm is None or run is None:
            return
        try:
            if handle.metadata:
                run.add_metadata(_scrub_dict(handle.metadata))
            run.end(outputs=_scrub_dict(handle.outputs), error=handle.error)
            cm.__exit__(None, None, None)
        except Exception as exc:
            self._warn_once("finish", exc)


def _make_client(api_key: str, endpoint: str | None) -> Any:
    from langsmith import Client

    return Client(
        api_url=endpoint, api_key=api_key,
        hide_inputs=_scrub_dict, hide_outputs=_scrub_dict, hide_metadata=_scrub_dict,
    )


# ---- the process-wide tracer ----

_tracer: Tracer | None = None


def get_tracer() -> Tracer:
    """The tracer for this process, built from settings on first use."""
    global _tracer
    if _tracer is None:
        try:
            from src.core.config import get_settings

            _tracer = Tracer.from_settings(get_settings())
        except Exception as exc:  # a settings problem must not stop an answer
            log.warning("tracing off: could not read settings error=%s", type(exc).__name__)
            _tracer = Tracer()
    return _tracer


def set_tracer(tracer: Tracer | None) -> None:
    """Replace the process-wide tracer (tests, or ``None`` to rebuild from settings)."""
    global _tracer
    _tracer = tracer


def span(
    name: str,
    run_type: str = "chain",
    inputs: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
):
    """``with span("router") as sp: ... sp.set(agents=2)`` (a no-op when tracing is off)."""
    return get_tracer().span(name, run_type, inputs, metadata)


def traced(
    name: str,
    run_type: str = "chain",
    inputs: Callable[..., Mapping[str, Any]] | None = None,
    outputs: Callable[[Any], Mapping[str, Any]] | None = None,
):
    """Decorator form of ``span``.

    ``inputs`` receives the call's own arguments and ``outputs`` the return value; both
    must return counts and names only. If either raises, that part is skipped.
    """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            tracer = get_tracer()
            if not tracer.active:
                return fn(*args, **kwargs)
            with tracer.span(name, run_type, _safe_call(inputs, *args, **kwargs)) as sp:
                result = fn(*args, **kwargs)
                sp.set(**_safe_call(outputs, result))
                return result

        return wrapper

    return decorate


def _safe_call(fn: Callable[..., Mapping[str, Any]] | None, *args: Any, **kwargs: Any) -> dict:
    if fn is None:
        return {}
    try:
        return dict(fn(*args, **kwargs))
    except Exception:
        return {}


def usage_outputs(response: Any) -> dict[str, Any]:
    """Token counts from an OpenAI response, in the shape LangSmith uses for cost."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return {}
    return {
        "usage_metadata": {
            "input_tokens": prompt, "output_tokens": completion,
            "total_tokens": prompt + completion,
        }
    }
