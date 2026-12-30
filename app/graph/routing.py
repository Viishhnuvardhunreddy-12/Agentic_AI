"""Supervisor routing: the intent schema, the router prompt, code checks and the edge function.

The router is a single structured-output LLM call with no tools. Since Dec 2026 the assistant
does research, documents and voice only: there is no "files" intent any more, and code answers
file-management requests ("move report.pdf to Downloads") with a fixed reply before the router.
"""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from app.graph.search_need import needs_no_web, surely_changes
from app.graph.state import INTENTS, AssistantState, Intent

ROUTER_PROMPT = """You route requests for a personal assistant that searches the web and makes
documents. Pick exactly one intent:
- chat: small talk, jokes, opinions, questions answerable from general knowledge, maths and sums,
  unit conversions (temperature, distance, weight, time), definitions and explanations of things
  that don't change, follow-ups about an earlier answer ("convert that to Celsius", "explain it
  simply", "translate it to Hindi"), and writing an email, letter, leave application, message or
  reply for the user (it is shown in the chat). Everything about programming: writing, fixing,
  explaining or converting code, queries, commands and error messages in any language. Plans, lists,
  ideas, tips, recipes, health, study and career advice. Anything the other intents don't cover. No tools.
- research: ONLY when the answer depends on facts that change or that general knowledge can't
  give (current weather, news, prices, exchange rates, scores, latest versions or releases, who
  holds an office now), or
  when the user asks to search, look up or research something.
- document: create, read, summarize or change a document FILE (PDF, Word/DOCX, Markdown/MD, TXT,
  Excel/XLSX spreadsheet) from content the user gave or that is already in the conversation.
  Only when the user asks for a file or a format ("as a PDF", "in Word", "save it", a report, a
  spreadsheet) or names an existing document. Code, a plan, a list or a text without such a word is chat.
- multi_step: needs the web AND a document, e.g. research then write a report, or search the web
  then save a summary file.
Rules:
- Don't search for what you can answer yourself: a calculation, a unit conversion, or a follow-up
  that converts, shortens, explains or rewords an earlier answer ("give me that in celsius",
  "make it shorter") is chat, even when the earlier answer came from a web search.
- If the request needs the web AND asks to write or save a file, it is multi_step (never research).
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
# Excel sheet with 5 rows", "change the title of the PDF") belongs to the document agent, even
# when it starts with "open" (seen on the laptop). Operations on the file as a whole (move,
# rename, copy, trash it, folders) are file management, which the assistant doesn't do.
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
    r"(?:pdf|excel|sheet|spreadsheet|document|report|docx|word)\b|"
    r"\b(?:from|in)\s+(?:the\s+|my\s+)?[\w\-]+\.(?:pdf|docx|xlsx|md|txt|csv)\b|"  # "from marks.xlsx"
    r"\b(?:rows?|columns?|entr(?:y|ies)|sections?|paragraphs?|lines?)\b", re.I)


def is_document_content_request(text: str) -> bool:
    """True when the message is about a document's CONTENT, not about the file as a whole."""
    if not _DOC_NOUN.search(text) or _FILE_OPS.search(text):
        return False
    if _DELETE.search(text):  # "delete Sita from the sheet" edits it; "delete report.pdf" trashes it
        return bool(_DELETE_INSIDE.search(text))
    return bool(_CONTENT_WORDS.search(text))


# File and folder management is not part of the assistant (documents-only, Dec 2026). A request
# that STARTS with a file-management verb gets a fixed reply from code, so the model can never
# claim it moved or opened something. Questions ("how do I move files?") don't start with the
# verb, and requests about a document's contents or that ask for research or a new document
# go to the router as before.
_POLITE = r"(?:(?:please|pls|kindly|can\s+you|could\s+you|would\s+you|will\s+you|i\s+want\s+you\s+to|" \
          r"i\s+need\s+you\s+to|go\s+ahead\s+and|just)\s+)*"
_FILE_REQUEST = re.compile(
    r"^\s*" + _POLITE +
    r"(?:move|rename|copy|delete|remove|trash|organi[sz]e|tidy\s+up|clean\s+up|unzip|zip|launch|"
    r"open(?![\s-]+source\b)|"
    r"(?:create|make|add|set\s+up)\s+(?:[\w-]+\s+){0,3}?(?:sub)?(?:folders?|director(?:y|ies))\b|"
    r"(?:list|show)\s+(?:me\s+)?(?:all\s+)?(?:the\s+|my\s+)*(?:files|folders|everything\s+in)\b|"
    r"find\s+(?:all\s+)?(?:the\s+|my\s+)*duplicates?\b|find\s+duplicate\b)", re.I)
_ASKS_RESEARCH = re.compile(
    r"\b(research|search|look\s+up|find\s+out|latest|news|weather)\b", re.I)
_ASKS_DOCUMENT = re.compile(
    r"\b(make|create|write|generate|put|save|turn|convert|prepare)\b.*" + _DOCUMENT_WORDS.pattern, re.I)


def is_file_management(text: str) -> bool:
    """True for a request to manage files or folders: move, rename, copy, delete, open,
    organize, list, find duplicates, create a folder. The assistant doesn't do these."""
    if not _FILE_REQUEST.search(text) or is_document_content_request(text):
        return False
    if _ASKS_RESEARCH.search(text):
        return False  # "create a folder ML and research X and save the pdf in it"
    folderless = re.sub(r"\b(?:folder|directory)\b", "", text, flags=re.I)
    return not _ASKS_DOCUMENT.search(folderless)


def file_management_reply(documents_dir: str | None = None) -> str:
    """The fixed answer to a file-management request (plain text: it may be spoken)."""
    where = documents_dir or "my documents folder"
    return ("I don't manage files or folders: I can't move, rename, copy, delete, open or organize "
            "them. I search the web and make PDF, Word, Excel, Markdown and text documents. They are "
            f"saved in {where}, in the folders pdfs, docs, spreadsheets, mds and texts. I can also "
            "read a document for you (for example: summarise report.pdf), or change one I made.")


# --- Web search only when it is needed or asked for (Dec 2026) ---------------------------------
# Seen on the laptop: after a weather answer (74 F), "give me the above temperature in the
# celcius" was sent to web research, which searched "convert 74 fahrenheit to celsius". A
# conversion or a sum needs no internet (app.graph.search_need), and the user wants a search
# only when the answer needs one or when they ask for it. Code decides the clear cases before
# the router model; anything unclear still goes to the router, whose prompt says the same.

_SEARCH_START = re.compile(
    r"^\s*" + _POLITE + r"(?:search(?!\s+engines?\b)|research|google|look\s+up|find\s+out|browse)\b", re.I)
_SEARCH_ANYWHERE = re.compile(
    r"\b(?:search|check|look|find|google)\s+(?:\w+\s+){0,3}?(?:on\s+|in\s+)?(?:the\s+)?"
    r"(?:web|internet|online|google)\b|"
    r"\b(?:look\s+(?:it|that|this)\s+up|google\s+(?:it|that|this)|search\s+(?:for\s+)?(?:it|that|this)|"
    r"(?:from|use)\s+the\s+(?:web|internet))\b", re.I)
_MAKES_SOMETHING = re.compile(r"\b(?:save|write|make|create|put|prepare|generate)\b", re.I)


def asks_to_search(text: str) -> bool:
    """True when the user plainly asks for a web search ("search ...", "look up ...", "google
    who wrote Hamlet", "check online whether ..."). With a document in the request ("search X
    and write a PDF", "search report.pdf for ...") the router decides instead."""
    if not (_SEARCH_START.search(text) or _SEARCH_ANYWHERE.search(text)):
        return False
    return not (_DOC_NOUN.search(text) or _MAKES_SOMETHING.search(text))


# --- Writing for the user: in the chat; a file only when one is asked for (Dec 2026) -----------
# Seen on the laptop: "email likho" ("write the email") was saved as email.md, and the user saw
# only "Saved ... (MD, 673 B)" instead of the email. An email, letter, application, message or
# reply is text to read and copy: the chat model writes it. A file is made when the user names
# a format or a file ("as a PDF", "in Word", "save it", "a report", "notes", "a table").
_FILE_WORDS = re.compile(
    r"\b(?:pdf|docx?|xlsx|excel|spreadsheets?|sheets?|markdown|md|txt|text\s+file|files?|documents?|"
    r"reports?|notes|tables?|save|saved|download)\b|"
    r"\bword\s+(?:file|document|doc|format)\b|\b(?:in|as|into)\s+(?:a\s+)?(?:ms\s+)?word\b|"
    r"\.(?:pdf|docx|md|txt|xlsx|csv)\b", re.I)


def asks_for_file(text: str) -> bool:
    """True when the message asks for a document file or names one (a format, "file",
    "document", "save", "report", "notes", "table", or a file name like report.pdf)."""
    return bool(_FILE_WORDS.search(text))


# "make an Excel sheet from this bill", "extract this table to Excel": a file made from a picture.
# "what does this document say" and "how do I make this chart in Excel" are questions about it.
_FORMAT = r"(?:pdf|docx|word|excel|xlsx|spreadsheet|markdown|text\s+file)"
_WANTS_A_FILE = re.compile(
    r"^(?!\s*(?:how|what|why|which|who|when|where|is|are|does|do|did)\b).*?(?:"
    r"\b(?:make|create|generate|prepare|write|save|put|turn|convert|export|add)\b.*"
    r"(?:" + _DOCUMENT_WORDS.pattern + r"|\b(?:in|as|into|to)\s+(?:a\s+)?word\b|\ban?\s+(?:new\s+)?(?:document|file)\b)|"
    r"\b(?:extract|copy|type|get|give\s+me)\b.*\b(?:in|as|into|to)\s+(?:an?\s+)?" + _FORMAT + r"\b)", re.I | re.S)


def wants_a_file(text: str) -> bool:
    """True when the user asks for a new or changed document file, not about one."""
    return bool(_WANTS_A_FILE.search(text))


# Things to write (English, Hindi and Telugu words typed in English letters).
_WRITING_NOUN = (r"(?:e-?mails?|mail|letters?|application|messages?|msg|reply|replies|response|"
                 r"post|caption|tweet|poem|story|essay|speech|wish(?:es)?|greetings?|invitation|"
                 r"note|bio|uttar|jawab|javab|patra|chitthi|chithi|sandesh|kavita|kahani|nibandh)")
_WRITE_VERB = r"(?:write|draft|compose|prepare|create|make|give\s+me|send|frame|type)"
_WRITE_VERB_HINGLISH = (r"(?:likho|likh\s*do|likhdo|likhna|likh\s+ke\s+do|likhiye|likhein|"
                        r"bana\s*do|banao|banaiye|bana\s+ke\s+do|rayi|raayi|rayandi|raasi\s+ivvu)")
_WRITING = re.compile(
    r"\b" + _WRITE_VERB + r"\b(?:\s+\S+){0,6}?\s+" + _WRITING_NOUN + r"\b|"   # "write a leave application"
    r"\b" + _WRITING_NOUN + r"\b.{0,60}?\b" + _WRITE_VERB_HINGLISH + r"\b|"     # "email likho", "uttar likho"
    r"\b" + _WRITE_VERB_HINGLISH + r"\b.{0,60}?\b" + _WRITING_NOUN + r"\b", re.I)


def is_writing_request(text: str) -> bool:
    """True for "write an email/letter/application/message/reply/poem ..." (also Hinglish:
    "email likho", "uttar likho", "message bana do") when no file is asked for and nothing
    has to be looked up on the web first."""
    if not _WRITING.search(text) or asks_for_file(text) or _ASKS_RESEARCH.search(text):
        return False
    return True


# A message about a document ("convert 74 F to C and put it in a PDF") goes to the router even
# when it needs no web: the document agent has to save it (skip_needless_research then turns
# multi_step into document).
_MENTIONS_DOCUMENT = re.compile(r"\b(?:save|saved|file)\b", re.I)


def code_route(text: str, has_earlier_answer: bool = False, after_document: bool = False) -> dict | None:
    """The routes code decides without the router model (the clock is asked before this), or
    None. File management gets the fixed reply; a plain search request always searches; an
    email, letter or message to write goes to chat (no file); a sum, a unit conversion or a
    rewording of an earlier answer goes to chat, without searching."""
    if is_file_management(text):
        return {"intent": "unsupported",
                "route_reason": "code: file and folder management is not part of this assistant"}
    if asks_to_search(text):
        return {"intent": "research", "route_reason": "code: the user asked to search the web"}
    if is_writing_request(text):
        return {"intent": "chat",
                "route_reason": "code: text to write for the user, shown in the chat (no file asked for)"}
    if (needs_no_web(text, has_earlier_answer, after_document)
            and not (_DOC_NOUN.search(text) or _MENTIONS_DOCUMENT.search(text))):
        return {"intent": "chat",
                "route_reason": "code: no web search needed (a sum, a conversion or a follow-up on an earlier answer)"}
    return None


# something new is to be written; "read ..." and "summarise my resume" stay with the document agent, which looks for the file
_NEW_TEXT = re.compile(r"\b(?:write|make|create|generate|prepare|give|build|design|plan|draft|develop|need|want)\b|\b(?:letter|e-?mail|application|message|speech|essay|poem)\b", re.I)


# "now write one for my client about the delay" after an email
_WRITES = re.compile(r"^\W*(?:(?:now|then|ok(?:ay)?|and|also|please|pls|can|could|you)\s+)*(?:write|draft|compose|rewrite|reply)\b|" + _WRITE_VERB_HINGLISH, re.I)


def upgrade_route(decision: dict, state: AssistantState, after_document: bool = False) -> dict:
    """Code correction of the router model's choice for the last user message: research + a document format -> multi_step; a
    document although no file is asked for ("make a html page", "write unit tests") -> chat. The document agent would hand
    that over anyway, but only after a slow step."""
    last = next((m for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)), None)
    text = str(last.content) if last is not None else ""
    if (decision.get("intent") == "document" and not after_document and _NEW_TEXT.search(text) and not asks_for_file(text)
            and not wants_a_file(text)):
        return {**decision, "intent": "chat", "route_reason": f"{decision.get('route_reason', '')} (code: no file is asked for)".strip()}
    if (decision.get("intent") == "research" and _WRITES.search(text) and not asks_for_file(text)
            and not (surely_changes(text) or _ASKS_RESEARCH.search(text))):
        return {**decision, "intent": "chat", "route_reason": f"{decision.get('route_reason', '')} (code: a text to write)".strip()}
    if decision.get("intent") == "research" and _DOCUMENT_WORDS.search(text):
        reason = f"{decision.get('route_reason', '')} (code: it also asks for a document, so multi_step)"
        return {**decision, "intent": "multi_step", "route_reason": reason.strip()}
    return decision
