"""Graph nodes.

Nodes receive their models through `build_nodes(...)` (dependency injection), so tests
can pass fake models and run without Ollama.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from contextlib import closing
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from app.graph.live_reply import LiveReply, ReplyStream
from app.graph.routing import ROUTER_PROMPT, RouteDecision
from app.tools.clock import Now, laptop_now, now_line
from app.graph.state import AssistantState
from app.timing import was_cut_off

log = logging.getLogger(__name__)

# A router takes the recent conversation and returns a RouteDecision.
Router = Callable[[Sequence[AnyMessage]], RouteDecision]

CHAT_SYSTEM_PROMPT = (
    "You are a helpful personal assistant running fully locally on the user's laptop. "
    "What you can do (other parts of this app do it when the user asks): tell the time and date "
    "anywhere; search the web and answer with sources; make new PDF, Word, Excel, Markdown and "
    "text documents (saved in the generated_documents folder, sorted into pdfs, docs, "
    "spreadsheets, mds and texts), also from web research; read and summarise documents; change "
    "documents you made (only after the user approves); talk by voice in English, Hindi and "
    "Telugu. You do NOT move, rename, copy, delete, open or organize files and folders: if asked, "
    "say so in one sentence and never claim you did it. "
    "When asked what you can do, list these briefly. Never say you cannot search the web. "
    "Be concise and friendly: answer a simple question in one or two sentences, and give more "
    "detail only when the user asks for it. Write plain conversational text: no emojis, no decorative "
    "symbols, and avoid markdown formatting unless the user asks for a list or code, because "
    "your replies may be read aloud. Do maths and unit conversions yourself, without the web. "
    "When the number is already in the conversation, for example a temperature from an earlier "
    "search ('give me that in celsius'), use it instead of asking for a search. Answer in one "
    "sentence with the short working and the result rounded to at most two decimals (for "
    "example: 100 degrees Fahrenheit is (100 - 32) x 5/9 = 37.78 degrees Celsius), and write "
    "units as words. If you do not know something current (news, prices, weather, "
    "latest versions), say so instead of guessing and suggest asking you to search the web. "
    "Reply in the language the user writes in (for example English, Telugu or Hindi)."
)

# Placeholder replies until each capability is built in its stage.
STUB_REPLIES: dict[str, str] = {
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


_INTENT = re.compile(r'"intent"\s*:\s*"(\w+)"')


def salvage_route(text: str) -> RouteDecision | None:
    """Ollama writes JSON keys in alphabetical order, so "intent" comes before "reason": when
    a long reason is cut off at the output cap, the intent is still there."""
    m = _INTENT.search(text)
    if not m:
        return None
    try:
        return RouteDecision(intent=m.group(1), reason="(reason cut off)")
    except ValueError:
        return None


_SENTENCE_END = re.compile(r"[.!?\u0964](?=\s|$)")


def trim_to_sentence(text: str) -> str:
    """A reply cut off at the output cap ends mid-sentence: keep the complete sentences."""
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    if not ends or ends[-1] < len(text) * 0.3:
        return text.rstrip() + " ..."
    return text[:ends[-1]].rstrip() + " ..."


def drop_repeats(text: str) -> str:
    """Remove sentences the reply already said (a small model can loop, mostly in Telugu)."""
    seen: set[str] = set()
    lines = []
    for line in text.split("\n"):
        kept = []
        for sent in re.split(r"(?<=[.!?\u0964])\s+", line):
            key = re.sub(r"\W+", " ", sent).strip().lower()
            if key and key in seen and len(key) > 12:
                continue
            seen.add(key)
            kept.append(sent)
        lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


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
        try:
            result = structured.invoke(prompt)
        except ValueError as exc:  # JSON cut off at the output cap (a long "reason")
            salvaged = salvage_route(f"{getattr(exc, 'llm_output', '') or ''} {exc}")
            if salvaged is None:
                raise
            log.info("Route JSON was cut off; using its intent: %s", salvaged.intent)
            return salvaged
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
    reply_stream: ReplyStream | None = None,
) -> dict[str, Callable[[AssistantState], dict[str, Any]]]:
    """Return the node functions keyed by node name. With a `reply_stream`, the chat answer is
    passed on sentence by sentence while the model writes it."""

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
        live = LiveReply(reply_stream.emit if reply_stream else None)
        try:
            # the model's own idea of "now" is its training date (it said "after 2024"):
            # give it the laptop's date and time on every call
            cut_off = False
            prompt = [SystemMessage(f"{CHAT_SYSTEM_PROMPT}\n{now_line(now)}"), *history]
            # closing() ends the HTTP stream as soon as this stops (Ctrl+C), so Ollama stops too
            with closing(chat_model.stream(prompt)) as chunks:
                for chunk in chunks:
                    live.feed(str(chunk.content))  # complete sentences are shown/spoken at once
                    cut_off = cut_off or was_cut_off(chunk)
            if cut_off:
                log.info("Chat reply reached the length cap; it ends at its last full sentence")
            reply = AIMessage(live.finish(cut_off))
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
