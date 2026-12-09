"""Graph nodes.

Nodes receive their models through `build_nodes(...)` (dependency injection), so tests
can pass fake models and run without Ollama.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from app.graph.routing import ROUTER_PROMPT, RouteDecision
from app.graph.state import AssistantState

log = logging.getLogger(__name__)

# A router takes the recent conversation and returns a RouteDecision.
Router = Callable[[Sequence[AnyMessage]], RouteDecision]

CHAT_SYSTEM_PROMPT = (
    "You are a helpful personal assistant running fully locally on the user's laptop. "
    "Be concise and friendly. If you do not know something current (news, prices, latest "
    "versions), say so instead of guessing; web research will be available later."
)

# Placeholder replies until each capability is built in its stage.
STUB_REPLIES: dict[str, str] = {
    "files": "📁 File management isn't built yet (Stage 4). I understood this as a file task.",
    "research": "🔎 Web research isn't built yet (Stage 6). I understood this as a research task.",
    "document": "📄 Document tools aren't built yet (Stage 5). I understood this as a document task.",
    "multi_step": "🧩 Multi-step workflows arrive once files, documents and research exist.",
}


def _format_for_router(messages: Sequence[AnyMessage]) -> str:
    lines = []
    for m in messages:
        role = "User" if isinstance(m, HumanMessage) else "Assistant"
        lines.append(f"{role}: {m.content}")
    return "\n".join(lines)


def make_llm_router(llm: BaseChatModel) -> Router:
    """Build a router backed by a real chat model using JSON-schema structured output."""
    structured = llm.with_structured_output(RouteDecision, method="json_schema")

    def route(messages: Sequence[AnyMessage]) -> RouteDecision:
        prompt = [
            SystemMessage(ROUTER_PROMPT),
            HumanMessage(_format_for_router(messages)),
        ]
        result = structured.invoke(prompt)
        if isinstance(result, dict):  # some versions return a dict
            result = RouteDecision.model_validate(result)
        return result

    return route


def build_nodes(
    chat_model: BaseChatModel,
    router: Router,
    *,
    max_history_messages: int = 20,
    router_context_messages: int = 4,
) -> dict[str, Callable[[AssistantState], dict[str, Any]]]:
    """Return the node functions keyed by node name."""

    def supervisor(state: AssistantState) -> dict[str, Any]:
        recent = [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))]
        recent = recent[-router_context_messages:]
        try:
            decision = router(recent)
        except Exception as exc:  # model down, invalid JSON, timeout...
            log.warning("Router failed (%s); falling back to chat", exc)
            return {"intent": "chat", "route_reason": f"router error: {exc}"}
        log.info("route=%s reason=%s", decision.intent, decision.reason)
        return {"intent": decision.intent, "route_reason": decision.reason}

    def chat(state: AssistantState) -> dict[str, Any]:
        history = state["messages"][-max_history_messages:]
        try:
            reply = chat_model.invoke([SystemMessage(CHAT_SYSTEM_PROMPT), *history])
        except Exception as exc:
            log.error("Chat model failed: %s", exc)
            reply = AIMessage(
                "⚠️ I couldn't reach the local model. Is Ollama running? "
                "(check with: systemctl status ollama)"
            )
        return {"messages": [reply]}

    def make_stub(name: str) -> Callable[[AssistantState], dict[str, Any]]:
        def stub(state: AssistantState) -> dict[str, Any]:
            return {"messages": [AIMessage(STUB_REPLIES[name])]}

        stub.__name__ = name
        return stub

    nodes: dict[str, Callable[[AssistantState], dict[str, Any]]] = {
        "supervisor": supervisor,
        "chat": chat,
    }
    for name in STUB_REPLIES:
        nodes[name] = make_stub(name)
    return nodes
