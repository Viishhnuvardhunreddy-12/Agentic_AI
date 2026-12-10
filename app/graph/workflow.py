"""Assemble the LangGraph graph.

    START → supervisor ─┬─ chat ──────────────────────────────────────────┐
                        ├─ files → file_plan ─┬─ file_approval ─┬─ file_execute ─┤
                        │                     │  (interrupt)    └────────────────┤
                        │                     ├─ file_execute (safe, workspace) ─┤
                        │                     ├─ document (not a file task) ─────┤
                        │                     └──────────────────────────────────┤
                        ├─ document  (read / write documents) ───────────────────├─→ END
                        ├─ research  (search, read pages, answer with sources) ──┤
                        └─ multi_step  (research, then save as a document) ─────┘
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.nodes import Router, build_nodes
from app.graph.routing import route_after_supervisor
from app.graph.state import INTENTS, AssistantState

if TYPE_CHECKING:
    from app.agents.document_agent import DocumentAgent
    from app.agents.file_agent import FileAgent
    from app.agents.multi_step_agent import MultiStepAgent
    from app.agents.research_agent import ResearchAgent


def build_graph(
    chat_model: BaseChatModel,
    router: Router,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    file_agent: "FileAgent | None" = None,
    document_agent: "DocumentAgent | None" = None,
    research_agent: "ResearchAgent | None" = None,
    multi_step_agent: "MultiStepAgent | None" = None,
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
        if name == "files" and file_agent is not None:
            continue  # replaced by the real file agent below
        if name == "document" and document_agent is not None:
            fn = document_agent.node
        if name == "research" and research_agent is not None:
            fn = research_agent.node
        if name == "multi_step" and multi_step_agent is not None:
            fn = multi_step_agent.node
        graph.add_node(name, fn)

    destinations = {intent: intent for intent in INTENTS}
    if file_agent is not None:
        graph.add_node("file_plan", file_agent.plan_node)
        graph.add_node("file_approval", file_agent.approval_node)
        graph.add_node("file_execute", file_agent.execute_node)
        destinations["files"] = "file_plan"
        graph.add_conditional_edges(
            "file_plan", file_agent.after_plan,
            # "handoff": the file agent found the request isn't a file task (only set when a
            # document agent is wired in, see main.build_file_agent)
            {"approve": "file_approval", "execute": "file_execute", "end": END,
             "handoff": "document"},
        )
        graph.add_conditional_edges(
            "file_approval", file_agent.after_approval, {"execute": "file_execute", "end": END}
        )
        graph.add_edge("file_execute", END)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_after_supervisor, destinations)
    for intent in INTENTS:
        if destinations[intent] == intent:
            graph.add_edge(intent, END)

    return graph.compile(checkpointer=checkpointer)
