"""Tools the model can call: a definition, a registry and a safe executor.

A ``Tool`` pairs a name and description with a pydantic model describing its
arguments and a plain Python function that does the work. The ``ToolRegistry``
turns the tools into OpenAI function schemas and runs them for the model.

Rules the registry enforces so a bad tool call can never crash a chat:
- ``execute`` never raises. Problems come back as a result with ``ok=False`` and a short,
  safe message the model can read (and recover from).
- Arguments are validated against the tool's pydantic model before the function runs.
- Only ``ToolError`` messages reach the model; any other exception is logged with its
  traceback and the model sees a generic "tool failed" line (no internals leak).
- Output is capped, and argument values are logged at DEBUG only.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from src.core.tracing import span
from src.utils.logging import get_logger

log = get_logger(__name__)

MAX_RESULT_CHARS = 8000


class ToolError(Exception):
    """A failure whose message is safe to show to the model (and, usually, the user)."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[Any], Any]  # receives the validated args model; returns data for the model

    def schema(self) -> dict[str, Any]:
        """The OpenAI function-tool definition for this tool."""
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


@dataclass(frozen=True)
class ToolResult:
    """What happened when the model asked for a tool."""

    name: str
    ok: bool
    content: str  # exactly what the model was shown
    duration_ms: int = 0
    arguments: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments: str | None) -> ToolResult:
        """Run one tool call from the model. Never raises.

        Traced as one step: the tool's name and the argument *names* go in, never the values.
        """
        with span("tool." + name, "tool", inputs={"tool_name": name}) as sp:
            result = self._execute(name, raw_arguments)
            sp.set(
                ok=result.ok, error=result.error or "", result_chars=len(result.content),
                argument_keys=sorted(result.arguments), duration_ms=result.duration_ms,
            )
            return result

    def _execute(self, name: str, raw_arguments: str | None) -> ToolResult:
        start = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return self._fail(name, start, {}, "unknown_tool", f"Unknown tool: {name}.")

        try:
            data = json.loads(raw_arguments) if raw_arguments else {}
            if not isinstance(data, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError:
            return self._fail(
                name, start, {}, "bad_json", "The tool arguments were not valid JSON."
            )

        try:
            args = tool.args_model.model_validate(data)
        except ValidationError as exc:
            fields = ", ".join(sorted({".".join(map(str, e["loc"])) or "?" for e in exc.errors()}))
            return self._fail(
                name, start, data, "invalid_arguments", f"Invalid arguments for: {fields}."
            )

        try:
            output = tool.run(args)
        except ToolError as exc:
            return self._fail(name, start, data, "tool_error", str(exc))
        except Exception:
            log.exception("tool crashed name=%s", name)
            return self._fail(name, start, data, "crashed", "The tool failed. Try again later.")

        content = _to_text(output)
        result = ToolResult(
            name=name, ok=True, content=content, arguments=data, duration_ms=_ms(start)
        )
        log.info(
            "tool call name=%s ok=true duration_ms=%d result_chars=%d",
            name, result.duration_ms, len(content),
        )
        log.debug("tool args name=%s args=%s", name, data)
        return result

    @staticmethod
    def _fail(name: str, start: float, args: dict, reason: str, message: str) -> ToolResult:
        result = ToolResult(
            name=name, ok=False, content=message, arguments=args, error=reason,
            duration_ms=_ms(start),
        )
        log.warning(
            "tool call name=%s ok=false reason=%s duration_ms=%d", name, reason, result.duration_ms
        )
        return result


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _to_text(value: Any) -> str:
    """Turn a tool's return value into text for the model, capped in length."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, BaseModel):
        text = value.model_dump_json()
    else:
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = dataclasses.asdict(value)
        text = json.dumps(value, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + " ...[truncated]"
    return text


to_text = _to_text  # public name for other modules that must produce the same text
