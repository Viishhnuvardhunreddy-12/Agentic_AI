"""Supervisor routing: the intent schema, the router prompt and the edge function.

The router is a single structured-output LLM call with no tools. Its prompt matches the
one validated in benchmarks/model_benchmark.py (5/5 correct on qwen3:4b-instruct-2507).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.graph.state import INTENTS, AssistantState, Intent

ROUTER_PROMPT = """You route requests for a personal assistant. Pick exactly one intent:
- chat: small talk, jokes, opinions, or questions answerable from general knowledge. No tools.
- files: create, move, rename, search, organize or find duplicates of files/folders on this computer.
- research: needs current or external information from the web (news, latest versions, prices, weather).
- document: create, read or summarize a PDF/DOCX/MD/TXT/XLSX file from content the user already gave.
- multi_step: the request needs two or more of the above in sequence (e.g. research then write a report).
Classify only the LAST user message; earlier messages are context.
Reply only with JSON: {"reason": "<one short sentence>", "intent": "<intent>"}."""


class RouteDecision(BaseModel):
    """Structured router output. `reason` comes first so the model reasons before choosing."""

    reason: str = Field(description="One short sentence explaining the choice.")
    intent: Intent


def route_after_supervisor(state: AssistantState) -> Intent:
    """Conditional-edge function: pick the next node from the supervisor's decision."""
    intent = state.get("intent", "chat")
    return intent if intent in INTENTS else "chat"
