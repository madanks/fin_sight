"""Chat helpers for the AI Assistant tab: message shape, history for the model, rendering.

A stored message is a plain dict so it survives in Streamlit's session state:
    user:      {"role": "user", "content": text}
    assistant: {"role": "assistant", "content": text, "kind", "agents", "labels", "sources",
                "data_notes", "warnings", "call_id"}

Privacy: the logs only ever see ids, counts and lengths from here, never message text.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.core.disclaimer import strip_disclaimers
from src.utils.logging import get_logger
from src.web_app.components.approval import proposal_to_dict, render_proposals
from src.web_app.components.layout import FAV_PATH
from src.web_app.components.support import render_answer_reference, render_error

log = get_logger(__name__)

CHAT_KEY = "assistant_messages"
PENDING_KEY = "assistant_pending_question"
HISTORY_MESSAGES = 6  # how many earlier messages the router and specialists see

EXAMPLES = (
    "What is an ETF?",
    "How are long-term capital gains taxed?",
    "What is VTI trading at today?",
    "What is an index fund, and how is selling one taxed?",
)

# Shown when a specialist's part had no data behind it (Response.warnings).
_UNGROUNDED = {
    "market": "I couldn't get live market data for the price part of this answer.",
    "news": "I couldn't get news headlines for the news part of this answer.",
}


def escape_markdown(text: str) -> str:
    """Stop Streamlit from reading "$359.80 ... $400" as a LaTeX formula."""
    return text.replace("$", r"\$")


def history_for_model(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The last few turns as plain role/content pairs (no metadata, no empty messages)."""
    turns = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    return turns[-HISTORY_MESSAGES:]


def message_from_response(response: Any) -> dict[str, Any]:
    """Turn an orchestrator ``Response`` into a storable assistant message."""
    return {
        "role": "assistant",
        # The chat shows no disclaimer lines; the sidebar footer carries the notice.
        "content": strip_disclaimers(response.answer),
        "kind": response.kind,
        "agents": list(response.agents),
        "labels": list(response.labels),
        "sources": [
            {"number": s.number, "title": s.title, "section": s.section, "url": s.url}
            for s in response.sources
        ],
        "data_notes": list(dict.fromkeys(response.data_notes)),  # same source and time: once
        "warnings": list(response.warnings),
        "proposals": [proposal_to_dict(p) for p in response.proposals],
        "call_id": response.call_id,
    }


def _safe_link(url: str) -> str | None:
    return url if isinstance(url, str) and url.startswith(("https://", "http://")) else None


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/menu_book:"):
        for s in sources:
            label = f"{s['title']} - {s['section']}" if s.get("section") else s["title"]
            link = _safe_link(s.get("url", ""))
            text = f"[{s['number']}] " + (f"[{label}]({link})" if link else label)
            st.markdown(escape_markdown(text))


def render_warnings(message: dict[str, Any]) -> None:
    labels = dict(zip(message.get("agents", []), message.get("labels", []), strict=False))
    for warning in message.get("warnings", []):
        kind, _, agent = warning.partition(":")
        if kind == "ungrounded":
            text = _UNGROUNDED.get(agent) or f"The {labels.get(agent, agent)} part has no data."
            st.warning(text, icon=":material/info:")


def render_message(message: dict[str, Any], on_decide=None) -> None:
    """Draw one stored message (user or assistant) in the chat.

    ``on_decide(proposal_id, "approve" | "reject")`` handles the buttons of an approval card.
    """
    role = message.get("role", "assistant")
    # The assistant speaks with the FinSight favicon instead of Streamlit's default robot.
    avatar = str(FAV_PATH) if role == "assistant" and FAV_PATH.exists() else None
    with st.chat_message(role, avatar=avatar):
        if role == "user":
            st.markdown(escape_markdown(message["content"]))
            return
        if message.get("kind") == "error":
            render_error(message["content"], message.get("call_id"))
            return
        labels = message.get("labels") or []
        if labels:
            st.caption("Answered by " + " + ".join(labels))
        st.markdown(escape_markdown(message["content"]))
        render_warnings(message)
        render_proposals(message.get("proposals", []), on_decide)
        for note in message.get("data_notes", []):
            st.caption(escape_markdown(f"Data: {note}"))
        render_sources(message.get("sources", []))
        render_answer_reference(message.get("call_id", ""))
