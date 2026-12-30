"""How much of the conversation a model sees. Structured answers are longer (30 Dec 2026), and a prompt that doesn't fit
into the model's context would be cut by Ollama, at a place nobody chose."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage


def rough_tokens(text: str) -> int:
    """A careful estimate: about 3.5 English letters per token; Hindi and Telugu letters take about one each."""
    latin = sum(ch.isascii() for ch in text)
    return int(latin / 3.5 + (len(text) - latin)) + 4


def fit_history(messages: Sequence[AnyMessage], budget: int) -> list[AnyMessage]:
    """The newest messages that fit into `budget` tokens, starting with a question. The last one always stays."""
    kept, used, cut = [], 0, False
    for m in reversed(messages):
        used += rough_tokens(str(m.content))
        if kept and used > budget:
            cut = True
            break
        kept.insert(0, m)
    while cut and len(kept) > 1 and not isinstance(kept[0], HumanMessage):
        kept.pop(0)
    return kept
