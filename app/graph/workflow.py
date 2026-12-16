"""Assemble the LangGraph graph.

    START → supervisor ─┬─ chat ──────────────────────────────────────────┐
                        ├─ files → file_plan ─┬─ file_approval ─┬─ file_execute ─┤
                        │                     │  (interrupt)    └────────────────┤
                        │                     ├─ file_execute (safe, workspace) ─┤
                        │                     ├─ document (not a file task) ─────┤
                        │                     └──────────────────────────────────┤
                        ├─ document ─┬─ (read / write) ──────────────────────├─→ END
                        │            └─ doc_approval ─ doc_execute (update) ──┤
                        ├─ research  (search, read pages, answer with sources) ──┤
                        ├─ multi_step  (research, then document; may update) ───┤
                        ├─ clock (code) ─┬─ (time/date) ─────────────────────────┤
                        │                └─ research ("...and the weather") ─────┤
                        └─ open (code: a folder, file, website or listed app) ──┘
                           (code moves "research" to multi_step when the message
                            also names a document format)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.graph.nodes import Router, build_nodes
from app.graph.routing import route_after_supervisor, upgrade_route
from app.graph.state import INTENTS, AssistantState
from app.timing import timed

if TYPE_CHECKING:
    from app.agents.clock_agent import ClockAgent
    from app.agents.document_agent import DocumentAgent
    from app.agents.file_agent import FileAgent
    from app.agents.multi_step_agent import MultiStepAgent
    from app.agents.open_agent import OpenAgent
    from app.agents.research_agent import ResearchAgent
    from app.graph.live_reply import ReplyStream


def build_graph(
    chat_model: BaseChatModel,
    router: Router,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    file_agent: "FileAgent | None" = None,
    document_agent: "DocumentAgent | None" = None,
    research_agent: "ResearchAgent | None" = None,
    multi_step_agent: "MultiStepAgent | None" = None,
    clock_agent: "ClockAgent | None" = None,
    open_agent: "OpenAgent | None" = None,
    max_history_messages: int = 20,
    router_context_messages: int = 4,
    reply_stream: "ReplyStream | None" = None,
) -> CompiledStateGraph:
    nodes = build_nodes(
        chat_model,
        router,
        max_history_messages=max_history_messages,
        router_context_messages=router_context_messages,
        reply_stream=reply_stream,  # the chat answer, sentence by sentence (CLI, later the web UI)
    )  # the chat node reads the laptop clock itself (app.tools.clock.now_line)

    model_router = nodes["supervisor"]

    def supervisor(state: AssistantState) -> dict:
        # code decides first where it can: time/date questions never reach the router model
        decided = clock_agent.route(state) if clock_agent is not None else None
        if decided is None and open_agent is not None:  # "open my Downloads folder"
            decided = open_agent.route(state)
        if decided is None:
            decided = model_router(state)
        decided = upgrade_route(decided, state) if multi_step_agent is not None else decided
        return {**decided, "followup": decided.get("followup")}  # never left over from a past turn

    nodes["supervisor"] = supervisor

    graph = StateGraph(AssistantState)

    def add_node(name: str, fn) -> None:
        graph.add_node(name, timed(name, fn))  # logs "step <name> took 1.2 s"

    for name, fn in nodes.items():
        if name == "files" and file_agent is not None:
            continue  # replaced by the real file agent below
        if name == "document" and document_agent is not None:
            fn = document_agent.node
        if name == "research" and research_agent is not None:
            fn = research_agent.node
        if name == "multi_step" and multi_step_agent is not None:
            fn = multi_step_agent.node
        add_node(name, fn)

    destinations: dict[str, str] = {intent: intent for intent in INTENTS}
    if clock_agent is not None:
        add_node("clock", clock_agent.node)
        # "time and weather in X": the clock answered the time, research gets the weather
        graph.add_conditional_edges("clock", lambda s: "research" if s.get("followup") else "end",
                                    {"research": "research", "end": END})
        destinations["clock"] = "clock"
    if open_agent is not None:
        add_node("open", open_agent.node)
        graph.add_edge("open", END)
        destinations["open"] = "open"
    if file_agent is not None:
        add_node("file_plan", file_agent.plan_node)
        add_node("file_approval", file_agent.approval_node)
        add_node("file_execute", file_agent.execute_node)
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

    # an update of an existing document pauses for approval after "document" or "multi_step"
    conditional: set[str] = set()
    if document_agent is not None:
        add_node("doc_approval", document_agent.approval_node)
        add_node("doc_execute", document_agent.execute_node)
        for name in ("document", "multi_step"):
            if name == "multi_step" and multi_step_agent is None:
                continue
            # "files": a new document the user wants in a folder -> the usual move approval
            graph.add_conditional_edges(name, document_agent.after_document,
                                        {"approve": "doc_approval", "end": END,
                                         "files": "file_approval" if file_agent is not None else END})
            conditional.add(name)
        graph.add_conditional_edges("doc_approval", document_agent.after_approval,
                                    {"execute": "doc_execute", "end": END})
        graph.add_edge("doc_execute", END)

    graph.add_edge(START, "supervisor")
    def route(state: AssistantState) -> str:
        if state.get("intent") in ("clock", "open") and state["intent"] in destinations:
            return state["intent"]
        return route_after_supervisor(state)

    graph.add_conditional_edges("supervisor", route, destinations)
    for intent in INTENTS:
        if destinations[intent] == intent and intent not in conditional:
            graph.add_edge(intent, END)

    return graph.compile(checkpointer=checkpointer)
