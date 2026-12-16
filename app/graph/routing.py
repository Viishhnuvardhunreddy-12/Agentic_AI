"""Supervisor routing: the intent schema, the router prompt and the edge function.

The router is a single structured-output LLM call with no tools. Its prompt matches the
one validated in benchmarks/model_benchmark.py (5/5 correct on qwen3:4b-instruct-2507).
"""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage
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


# A research request that also names a document format ("check X and put it in the PDF") needs
# research AND a document. The 4B router sometimes says research (seen on the laptop), and then
# nothing would be saved. Code corrects it; the multi-step agent falls back to research only
# when the parser finds no document request after all.
_DOCUMENT_WORDS = re.compile(
    r"\b(pdf|docx|word (?:file|document|doc)|excel|xlsx|spreadsheet|markdown|text file)\b", re.I)


# A request about what is INSIDE a document ("assign Aarav 96 marks in the excel file", "make an
# Excel sheet with 5 rows", "change the title of the PDF") belongs to the document agent. Seen on
# the laptop: the router said files, and the file agent answered "I cannot open or modify Excel
# files" instead of passing it on. File operations on the document itself (move, rename, copy,
# trash it, folders) stay with the file agent.
_DOC_NOUN = re.compile(
    r"\b(pdf|docx|word\s+(?:file|document|doc)|excel(?:\s+(?:file|sheet))?|xlsx|spreadsheet|sheet|"
    r"markdown|text\s+file|document|report)\b|\.(?:pdf|docx|xlsx|md|txt)\b", re.I)
_CONTENT_WORDS = re.compile(
    r"\b(assign|marks?|scores?|rows?|columns?|cells?|entr(?:y|ies)|values?|titles?|headings?|"
    r"sections?|paragraphs?|fill|enter|edit|update|change|set|replace|insert|add|append|write|"
    r"make|create|generate|summari[sz]e|read|contents?)\b", re.I)
_FILE_OPS = re.compile(
    r"\b(move|moving|rename|copy|organi[sz]e|duplicates?|folders?|director(?:y|ies)|zip|unzip)\b", re.I)
_DELETE = re.compile(r"\b(delete|remove|trash)\b", re.I)
_DELETE_INSIDE = re.compile(
    r"\b(?:from|in)\s+(?:the\s+|my\s+|this\s+|that\s+)?(?:\w+\s+)?"
    r"(?:pdf|excel|sheet|spreadsheet|document|report|docx|word)\b|\b(?:rows?|columns?|entr(?:y|ies)|"
    r"sections?|paragraphs?|lines?)\b", re.I)


def is_document_content_request(text: str) -> bool:
    """True when the message is about a document's CONTENT, not about the file as a whole."""
    if not _DOC_NOUN.search(text) or _FILE_OPS.search(text):
        return False
    if _DELETE.search(text):  # "delete Sita from the sheet" edits it; "delete report.pdf" trashes it
        return bool(_DELETE_INSIDE.search(text))
    return bool(_CONTENT_WORDS.search(text))


def upgrade_route(decision: dict, state: AssistantState) -> dict:
    """Code corrections of the router model's choice for the last user message:
    research + a document format -> multi_step; files + a document's contents -> document."""
    last = next((m for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)), None)
    text = str(last.content) if last is not None else ""
    if decision.get("intent") == "research" and _DOCUMENT_WORDS.search(text):
        reason = f"{decision.get('route_reason', '')} (code: it also asks for a document, so multi_step)"
        return {**decision, "intent": "multi_step", "route_reason": reason.strip()}
    if decision.get("intent") == "files" and is_document_content_request(text):
        reason = f"{decision.get('route_reason', '')} (code: it is about a document's contents, so document)"
        return {**decision, "intent": "document", "route_reason": reason.strip()}
    return decision
