"""Assemble the LangGraph graph.

    START → supervisor ─┬─ chat ──────────────────────────────────────────────┐
                        ├─ document ─┬─ (read / write) ───────────────────────├─→ END
                        │            ├─ doc_approval ─ doc_execute (update) ───┤
                        │            └─ chat (not a document task, no file asked for)
                        ├─ research  (search, read pages, answer with sources) ┤
                        ├─ multi_step  (research, then document; may update) ──┤
                        ├─ picture (code) ─┬─ (look, read, answer) ────────────┤
                        │                  └─ document or chat (make a file or a letter from its text)
                        ├─ memory (code: "remember ...", "forget ...", old chats) ──┤
                        ├─ clock (code) ─┬─ (time/date) ───────────────────────┤
                        │                └─ research ("...and the weather") ───┤
                        └─ unsupported (code: file/folder management, fixed reply)┘
                           (code moves "research" to multi_step when the message
                            also names a document format, and moves "research" back to
                            chat, or multi_step to document, for sums, unit conversions and
                            follow-ups on an earlier answer: app.graph.search_need)

Documents-only since Dec 2026: no file agent and no open tool. Code answers "move/rename/
delete/open/organize ..." requests itself, before the router model is asked. Code also sends a
plain "search ..." request to research, and a unit conversion or a sum to chat (no web search).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from langchain_core.messages import AIMessage, HumanMessage

from app.graph.focus import CURRENT, GENERAL, Judge
from app.graph.nodes import Router, build_nodes
from app.graph.routing import code_route, file_management_reply, route_after_supervisor, upgrade_route
from app.graph.search_need import may_change, previous_turn_saved_a_document, rewrites, skip_needless_research, stands_alone, surely_changes
from app.graph.state import INTENTS, AssistantState
from app.timing import timed

if TYPE_CHECKING:
    from app.agents.clock_agent import ClockAgent
    from app.agents.document_agent import DocumentAgent
    from app.agents.memory_agent import MemoryAgent
    from app.agents.multi_step_agent import MultiStepAgent
    from app.agents.picture_agent import PictureAgent
    from app.agents.research_agent import ResearchAgent
    from app.graph.live_reply import ReplyStream
    from app.graph.telugu import SecondModel


def build_graph(
    chat_model: BaseChatModel,
    router: Router,
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    document_agent: "DocumentAgent | None" = None,
    research_agent: "ResearchAgent | None" = None,
    multi_step_agent: "MultiStepAgent | None" = None,
    clock_agent: "ClockAgent | None" = None,
    memory_agent: "MemoryAgent | None" = None,
    picture_agent: "PictureAgent | None" = None,
    max_history_messages: int = 20,
    router_context_messages: int = 4,
    reply_stream: "ReplyStream | None" = None,
    chat_writing_max_tokens: int | None = None,
    history_tokens: int = 4500,
    telugu: "SecondModel | None" = None,
    need_judge: Judge | None = None,
    work_out: Judge | None = None,
) -> CompiledStateGraph:
    nodes = build_nodes(
        chat_model,
        router,
        max_history_messages=max_history_messages,
        router_context_messages=router_context_messages,
        reply_stream=reply_stream,  # the chat answer, sentence by sentence (CLI, later the web UI)
        history_tokens=history_tokens,
        writing_max_tokens=chat_writing_max_tokens,  # an email or letter, e.g. in Hindi
        facts=memory_agent.store.prompt if memory_agent is not None else None,
        fill=memory_agent.store.fill if memory_agent is not None else None,
        telugu=telugu,  # writes the answer when Telugu is wanted
        work_out=work_out,  # the calculation in a message; code does the arithmetic
    )  # the chat node reads the laptop clock itself (app.tools.clock.now_line)

    model_router = nodes["supervisor"]
    documents = (document_agent.guard.display(document_agent.tools.output_dir)
                 if document_agent is not None else None)

    def supervisor(state: AssistantState) -> dict:
        text, earlier = _last_user_text(state), _has_earlier_answer(state)
        after_doc = previous_turn_saved_a_document(state.get("messages", []))
        # code decides first where it can: a picture, "remember ..." and time/date questions never
        # reach the router model
        decided = picture_agent.route(state) if picture_agent is not None else None
        if decided is None and memory_agent is not None:
            decided = memory_agent.route(state)
        if decided is None and clock_agent is not None:
            decided = clock_agent.route(state)
        if decided is None and picture_agent is not None:  # "and how much was the milk?"; a new subject goes on below
            decided = picture_agent.follow_up(state)
        if decided is None:  # file management, "search ...", conversions and sums
            decided = code_route(text, earlier, after_doc)
        if decided is None:
            decided = model_router(state)
            corrected = upgrade_route(decided, state, after_doc)
            if multi_step_agent is not None or corrected["intent"] != "multi_step":
                decided = corrected
            # the model said research for a sum, a conversion or a follow-up on an earlier answer
            decided = skip_needless_research(decided, text, earlier, after_doc)
            settled = "(code:" in str(decided.get("route_reason"))  # "now write one for my client" isn't about today
            if settled:
                pass
            elif surely_changes(text) and decided["intent"] == "chat" and stands_alone(text):
                decided = {"intent": "research", "route_reason": "code: the answer changes with time"}
            elif (decided["intent"] == "research" and need_judge is not None and (not earlier or stands_alone(text)) and not surely_changes(text)
                  and need_judge(text) == GENERAL):
                decided = {"intent": "chat", "route_reason": f"{decided.get('route_reason', '')} (asked again: general knowledge)"}
            elif decided["intent"] == "chat" and need_judge is not None and may_change(text) and stands_alone(text) and need_judge(text) == CURRENT:
                decided = {"intent": "research", "route_reason": f"{decided.get('route_reason', '')} (asked again: it changes with time)"}
            if decided["intent"] == "chat" and after_doc and rewrites(text):
                decided = {"intent": "document", "route_reason": "the document that was just made, in other words"}
        # never left over from a past turn
        return {**decided, "followup": decided.get("followup"), "handoff": None}

    nodes["supervisor"] = supervisor

    graph = StateGraph(AssistantState)

    def add_node(name: str, fn) -> None:
        graph.add_node(name, timed(name, fn))  # logs "step <name> took 1.2 s"

    for name, fn in nodes.items():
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

    if memory_agent is not None:
        add_node("memory", memory_agent.node)  # pauses for approval on "forget everything"
        graph.add_edge("memory", END)
        destinations["memory"] = "memory"

    if picture_agent is not None:
        add_node("picture", picture_agent.node)
        # "make an Excel sheet from this bill": the document agent gets the text of the picture
        graph.add_conditional_edges("picture", picture_agent.after, {"document": "document", "chat": "chat", "end": END})
        destinations["picture"] = "picture"

    def unsupported(state: AssistantState) -> dict:
        """File and folder management: a fixed reply from code (no model, nothing touched)."""
        return {"messages": [AIMessage(file_management_reply(documents))]}

    add_node("unsupported", unsupported)
    graph.add_edge("unsupported", END)
    destinations["unsupported"] = "unsupported"

    # an update of an existing document pauses for approval after "document" or "multi_step"
    conditional: set[str] = set()
    if document_agent is not None:
        add_node("doc_approval", document_agent.approval_node)
        add_node("doc_execute", document_agent.execute_node)
        for name in ("document", "multi_step"):
            if name == "multi_step" and multi_step_agent is None:
                continue
            graph.add_conditional_edges(name, document_agent.after_document,
                                        {"approve": "doc_approval", "end": END, "chat": "chat"})
            conditional.add(name)
        graph.add_conditional_edges("doc_approval", document_agent.after_approval,
                                    {"execute": "doc_execute", "end": END})
        graph.add_edge("doc_execute", END)

    graph.add_edge(START, "supervisor")
    def route(state: AssistantState) -> str:
        if state.get("intent") in ("memory", "clock", "picture", "unsupported") and state["intent"] in destinations:
            return state["intent"]
        return route_after_supervisor(state)

    graph.add_conditional_edges("supervisor", route, destinations)
    for intent in INTENTS:
        if destinations[intent] == intent and intent not in conditional:
            graph.add_edge(intent, END)

    return graph.compile(checkpointer=checkpointer)


def _last_user_text(state: AssistantState) -> str:
    last = next((m for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)), None)
    return str(last.content) if last is not None else ""


def _has_earlier_answer(state: AssistantState) -> bool:
    """True when the assistant has answered before in this conversation, so a follow-up like
    "give me that in celsius" has its number in the chat already."""
    return any(isinstance(m, AIMessage) and m.content for m in state.get("messages", [])[:-1])
