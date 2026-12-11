"""Graph nodes.

Nodes receive their models through `build_nodes(...)` (dependency injection), so tests
can pass fake models and run without Ollama.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from app.graph.routing import ROUTER_PROMPT, RouteDecision
from app.tools.clock import Now, laptop_now, now_line
from app.graph.state import AssistantState

log = logging.getLogger(__name__)

# A router takes the recent conversation and returns a RouteDecision.
Router = Callable[[Sequence[AnyMessage]], RouteDecision]

CHAT_SYSTEM_PROMPT = (
    "You are a helpful personal assistant running fully locally on the user's laptop. "
    "Be concise and friendly: answer a simple question in one or two sentences, and give more "
    "detail only when the user asks for it. Write plain conversational text: no emojis, no decorative "
    "symbols, and avoid markdown formatting unless the user asks for a list or code, because "
    "your replies may be read aloud. If you do not know something current (news, prices, "
    "latest versions), say so instead of guessing and suggest asking you to search the web. "
    "Reply in the language the user writes in (for example English, Telugu or Hindi)."
)

# Placeholder replies until each capability is built in its stage.
STUB_REPLIES: dict[str, str] = {
    "files": "File tools are not configured in this run.",
    "research": "Web research isn't built yet (Stage 6). I understood this as a research task.",
    "document": "Document tools aren't built yet (Stage 5). I understood this as a document task.",
    "multi_step": "Multi-step requests are not configured in this run. Please ask one step at a time.",
}


_STUB_TEXTS = frozenset(STUB_REPLIES.values())

# Pictographs and symbols the prompt forbids but the model still adds ("😊"); they are also
# read out oddly by the voice. Letters of every script, digits and punctuation are kept.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")


def strip_emoji(text: str) -> str:
    cleaned = _EMOJI.sub("", text)
    return re.sub(r"[ \t]+\n", "\n", re.sub(r" {2,}", " ", cleaned)).strip()


def format_for_router(messages: Sequence[AnyMessage]) -> str:
    """Render recent messages for the router, with the last user message set apart.

    Placeholder (stub) replies are dropped: they only say "I understood this as a file
    task" and would bias the router toward repeating the previous intent.
    """
    msgs = [m for m in messages if not (isinstance(m, AIMessage) and m.content in _STUB_TEXTS)]
    last_idx = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=None)
    if last_idx is None:
        return ""
    context = [
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in msgs[:last_idx]
    ]
    parts = []
    if context:
        parts.append("Earlier conversation (context only):\n" + "\n".join(context))
    parts.append(f"LAST USER MESSAGE (classify this):\n{msgs[last_idx].content}")
    return "\n\n".join(parts)


def make_llm_router(llm: BaseChatModel) -> Router:
    """Build a router backed by a real chat model using JSON-schema structured output."""
    structured = llm.with_structured_output(RouteDecision, method="json_schema")

    def route(messages: Sequence[AnyMessage]) -> RouteDecision:
        prompt = [
            SystemMessage(ROUTER_PROMPT),
            HumanMessage(format_for_router(messages)),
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
    now: Now = laptop_now,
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
            # the model's own idea of "now" is its training date (it said "after 2024"):
            # give it the laptop's date and time on every call
            reply = chat_model.invoke([SystemMessage(f"{CHAT_SYSTEM_PROMPT}\n{now_line(now)}"), *history])
            reply = AIMessage(strip_emoji(str(reply.content)))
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
