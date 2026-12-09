"""Assemble the LangGraph graph.

    START → supervisor ─┬─ chat ───────┐
                        ├─ files       │
                        ├─ research    ├─→ END
                        ├─ document    │
                        └─ multi_step ─┘
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.nodes import Router, build_nodes
from app.graph.routing import route_after_supervisor
from app.graph.state import INTENTS, AssistantState


def build_graph(
    chat_model: BaseChatModel,
    router: Router,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    max_history_messages: int = 20,
    router_context_messages: int = 4,
) -> CompiledStateGraph:
    nodes = build_nodes(
        chat_model,
        router,
        max_history_messages=max_history_messages,
        router_context_messages=router_context_messages,
    )

    graph = StateGraph(AssistantState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor", route_after_supervisor, {intent: intent for intent in INTENTS}
    )
    for intent in INTENTS:
        graph.add_edge(intent, END)

    return graph.compile(checkpointer=checkpointer)
