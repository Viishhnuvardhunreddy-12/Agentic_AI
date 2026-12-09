"""Shared test fixtures. No Ollama or internet needed."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AnyMessage, HumanMessage

from app.graph.routing import RouteDecision


class KeywordRouter:
    """Deterministic stand-in for the LLM router. Records what it was shown."""

    KEYWORDS = {
        "files": ("folder", "move", "organize", "rename"),
        "research": ("latest", "news", "search"),
        "document": ("pdf", "docx", "markdown"),
    }

    def __init__(self) -> None:
        self.calls: list[list[AnyMessage]] = []

    def __call__(self, messages: Sequence[AnyMessage]) -> RouteDecision:
        self.calls.append(list(messages))
        last = next(m for m in reversed(messages) if isinstance(m, HumanMessage))
        text = str(last.content).lower()
        hits = [i for i, kws in self.KEYWORDS.items() if any(k in text for k in kws)]
        if len(hits) > 1:
            return RouteDecision(reason="several capabilities", intent="multi_step")
        if hits:
            return RouteDecision(reason="keyword match", intent=hits[0])
        return RouteDecision(reason="general chat", intent="chat")


@pytest.fixture
def router() -> KeywordRouter:
    return KeywordRouter()


@pytest.fixture
def chat_model() -> FakeListChatModel:
    return FakeListChatModel(responses=[f"reply {i}" for i in range(1, 50)])
