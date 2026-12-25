"""The question pipeline as a LangGraph graph.

    guard -> saved -> route -> specialist (one or two, in parallel, via Send) -> assemble -> finish

Each node is a small step that the ``Orchestrator`` already owns; this module only wires them:

- ``guard``     input guardrails; a declined question skips straight to ``finish``
- ``saved``     the saved-answer cache (knowledge-base specialists only)
- ``route``     the router; a clarifying question or an out-of-scope reply skips to ``finish``
- ``specialist`` one node per chosen specialist, started with ``Send`` so two run in parallel
  (each in a copy of the logging context, so session and call ids carry over)
- ``assemble``  one answer passes through; two are combined; a failure becomes an error answer
- ``finish``    the output rules, and the per-part warnings

A node that has produced the final ``Response`` puts it in ``state["response"]``; every later
conditional edge sees it and jumps to ``finish``.

**Chat state.** With a checkpointer, each chat's last state is saved under its thread id, so it
lives outside the Streamlit session. It is off by default (``workflow.checkpointer: none``):
a checkpoint holds the question and the answer text, which the logs and traces never do.

**Tracing.** LangGraph's own LangSmith hooks are not used. The app's tracer sends metadata only
(see ``src/core/tracing.py``), and the nodes are traced through it like every other step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.workflow.orchestrator import Orchestrator

log = get_logger(__name__)

RESET = "__reset__"  # put in ``parts`` by ``route`` so a saved chat state never adds old answers


def _collect(old: list, new: list) -> list:
    """Reducer for ``parts``: specialists append; a reset starts the list again."""
    if new == [RESET]:
        return []
    return [*(old or []), *new]


class State(TypedDict, total=False):
    question: Any
    history: list[dict[str, str]] | None
    profile: Any
    call_id: str
    route: Any  # a Route
    names: tuple[str, ...]
    parts: Annotated[list, _collect]  # AgentAnswer items
    response: Any  # a Response, once a node has produced the final answer


def build_graph(orch: Orchestrator, checkpointer: Any = None):
    """Compile the pipeline around ``orch``'s steps."""

    def guard(state: State) -> dict:
        return {"response": orch.step_guard(state["question"])}

    def saved(state: State) -> dict:
        return {"response": orch.step_saved(state["question"], state.get("history"),
                                            state.get("profile"))}

    def route(state: State) -> dict:
        response, picked, names = orch.step_route(state["question"], state.get("history"))
        return {"response": response, "route": picked, "names": names, "parts": [RESET]}

    def specialist(payload: dict) -> dict:
        part = orch.step_specialist(
            payload["name"], payload["question"], payload.get("history"),
            payload.get("profile"), payload["call_id"],
        )
        return {"parts": [part]}

    def assemble(state: State) -> dict:
        names = state["names"]
        order = {n: i for i, n in enumerate(names)}  # parallel results arrive in any order
        parts = sorted(state.get("parts", []), key=lambda p: order.get(p.agent, 0))
        return {"response": orch.step_assemble(
            state["question"], state.get("profile"), state["route"], names, parts
        )}

    def finish(state: State) -> dict:
        return {"response": orch.step_finish(state["response"])}

    def after(next_node: str):
        def pick(state: State) -> str:
            return "finish" if state.get("response") is not None else next_node
        return pick

    def fan_out(state: State):
        if state.get("response") is not None:
            return "finish"
        names = state["names"]
        if len(names) > 1:
            log.info("fan out agents=%s", ",".join(names))
        return [
            Send("specialist", {
                "name": name, "question": state["question"], "history": state.get("history"),
                "profile": state.get("profile"), "call_id": state["call_id"],
            })
            for name in names
        ]

    graph = StateGraph(State)
    graph.add_node("guard", guard)
    graph.add_node("saved", saved)
    graph.add_node("route", route)
    graph.add_node("specialist", specialist)
    graph.add_node("assemble", assemble)
    graph.add_node("finish", finish)

    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", after("saved"), ["saved", "finish"])
    graph.add_conditional_edges("saved", after("route"), ["route", "finish"])
    graph.add_conditional_edges("route", fan_out, ["specialist", "finish"])
    graph.add_edge("specialist", "assemble")
    graph.add_edge("assemble", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


def build_checkpointer(settings: Any):
    """The saver named in ``workflow.checkpointer``, or None for ``none``."""
    kind = settings.workflow.checkpointer
    if kind == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        log.info("chat state saved in memory")
        return InMemorySaver()
    if kind == "sqlite":
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        path = settings.storage.data_dir / "checkpoints.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("chat state saved to sqlite file=%s", path.name)
        return SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    return None
