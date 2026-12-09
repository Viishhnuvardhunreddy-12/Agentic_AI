"""Supervisor routing: the intent schema, the router prompt and the edge function.

The router is a single structured-output LLM call with no tools. Its prompt matches the
one validated in benchmarks/model_benchmark.py (5/5 correct on qwen3:4b-instruct-2507).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.graph.state import INTENTS, AssistantState, Intent

ROUTER_PROMPT = """You route requests for a personal assistant. Pick exactly one intent:
- chat: small talk, jokes, opinions, or questions answerable from general knowledge. No tools.
- files: act on files/folders that already exist on this computer (move, rename, search, organize,
  find duplicates) or create empty folders/project structures. No web search involved.
- research: needs current or external information from the web (news, latest versions, prices, weather).
- document: create, read or summarize a document file (PDF, Word/DOCX, Markdown/MD, TXT,
  Excel/XLSX spreadsheet) from content the user gave or that is already in the conversation.
- multi_step: the request needs two or more of the above in sequence, e.g. research then write a
  report, or search the web then save a summary file somewhere.
Rules:
- If the request needs the web AND asks to write or save a file, it is multi_step (never research).
- Making a new document (report, sheet, note) is document, not files.
- Classify only the LAST USER MESSAGE. Earlier conversation is context only.
- Use earlier context only when the last message clearly refers back to it ("do that", "put that
  in a PDF", "again"). Otherwise judge the last message on its own, even if it is short, unclear
  or misspelled. Questions about the user themselves (e.g. their name) are chat.
Reply only with JSON: {"reason": "<one short sentence>", "intent": "<intent>"}."""


class RouteDecision(BaseModel):
    """Structured router output. `reason` comes first so the model reasons before choosing."""

    reason: str = Field(description="One short sentence explaining the choice.")
    intent: Intent


def route_after_supervisor(state: AssistantState) -> Intent:
    """Conditional-edge function: pick the next node from the supervisor's decision."""
    intent = state.get("intent", "chat")
    return intent if intent in INTENTS else "chat"
