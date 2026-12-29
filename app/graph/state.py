"""The state that flows through the LangGraph graph and is saved by the checkpointer."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# What the router model may choose. Code may also set "picture", "memory" (saved facts, old chats), "clock"
# (time and date) or "unsupported" (file and folder management, answered with a fixed reply)
# before the router is asked.
Intent = Literal["chat", "research", "document", "multi_step"]
INTENTS: tuple[Intent, ...] = ("chat", "research", "document", "multi_step")


class AssistantState(TypedDict, total=False):
    # Full conversation. `add_messages` appends new messages instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]
    # Route for the current turn: a router intent, or "picture"/"memory"/"clock"/"unsupported" chosen by code.
    intent: str
    route_reason: str
    # Document agent: a pending update of an existing document and the user's decision.
    doc_plan: dict | None
    doc_approved: bool
    # The part of a message that web research answers after another step answered the rest
    # ("what's the time and weather in X": the clock gives the time, research the weather).
    followup: str | None
    # "chat" when the document agent finds the message isn't a document task ("write an email"
    # without asking for a file): the chat node answers it instead. "document" or "chat" from the
    # picture agent: something is to be made from the picture's text. Reset every turn.
    handoff: str | None
