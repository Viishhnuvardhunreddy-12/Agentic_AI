"""The state that flows through the LangGraph graph and is saved by the checkpointer."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Intent = Literal["chat", "files", "research", "document", "multi_step"]
INTENTS: tuple[Intent, ...] = ("chat", "files", "research", "document", "multi_step")


class AssistantState(TypedDict, total=False):
    # Full conversation. `add_messages` appends new messages instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]
    # Router decision for the current turn.
    intent: Intent
    route_reason: str
    # File agent (Stage 4): the pending plan (serialisable dict) and the user's decision.
    file_plan: dict | None
    file_approved: bool
    # Set by a specialist that received a request meant for another one (e.g. the file
    # agent got "make an Excel sheet"): the graph sends the turn there instead.
    handoff: str | None
    # Document agent: a pending update of an existing document and the user's decision.
    doc_plan: dict | None
    doc_approved: bool
    # The part of a message that web research answers after another step answered the rest
    # ("what's the time and weather in X": the clock gives the time, research the weather).
    followup: str | None
