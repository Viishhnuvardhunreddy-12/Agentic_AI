"""Supervisor routing: the intent schema, the router prompt, code checks and the edge function.

The router is a single structured-output LLM call with no tools. Since Dec 2026 the assistant
does research, documents and voice only: there is no "files" intent any more, and code answers
file-management requests ("move report.pdf to Downloads") with a fixed reply before the router.
"""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from app.graph.state import INTENTS, AssistantState, Intent

ROUTER_PROMPT = """You route requests for a personal assistant that searches the web and makes
documents. Pick exactly one intent:
- chat: small talk, jokes, opinions, and anything that can be answered without the internet:
  general knowledge, explanations, definitions, maths, unit conversions (temperature, length,
  weight), translations, advice, and follow-ups that reuse an earlier answer. No tools.
- research: ONLY when the answer needs the internet: things that change or are happening now
  (news, weather, prices, exchange rates, scores, latest versions, recent events), exact facts
  about specific people, companies or places that may have changed, or when the user asks to
  search, look up or check something online.
- document: create, read, summarize or change a document file (PDF, Word/DOCX, Markdown/MD, TXT,
  Excel/XLSX spreadsheet) from content the user gave or that is already in the conversation.
- multi_step: needs the web AND a document, e.g. research then write a report, or search the web
  then save a summary file.
Rules:
- If the request needs the web AND asks to write or save a file, it is multi_step (never research).
- A follow-up that only converts, calculates, shortens, explains or rewords an earlier answer
  ("give me that in celsius", "make it shorter") is chat, even when the earlier answer came
  from the web.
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
# conversion or a sum needs no internet, and the user wants a search only when the answer needs
# one or when they ask for it. Code decides the clear cases before the router model; anything
# unclear still goes to the router, whose prompt says the same.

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


# Units the assistant converts from general knowledge. No currencies: exchange rates change.
_UNIT = (r"(?:degrees?\s+)?(?:celsius|celcius|celsious|centigrade|fahrenheit|farenheit|fahrenhiet|"
         r"fahrenheight|kelvin|°\s*[cfk]|kilomet(?:er|re)s?|kms?|miles?|met(?:er|re)s?|"
         r"centimet(?:er|re)s?|cms?|millimet(?:er|re)s?|mm|feet|foot|ft|inch(?:es)?|yards?|"
         r"kilograms?|kgs?|kilos?|grams?|pounds?|lbs?|ounces?|oz|tonnes?|tons?|stones?|"
         r"lit(?:er|re)s?|millilit(?:er|re)s?|gallons?|pints?|cups?|mph|km/h|kmph|kph|knots?|"
         r"acres?|hectares?|sq(?:uare)?\s*(?:feet|ft|met(?:er|re)s?|kilomet(?:er|re)s?|km|miles?)|"
         r"bytes?|kb|mb|gb|tb)")
_TO_UNIT = re.compile(r"\b(?:in|to|into)\s+(?:the\s+)?" + _UNIT + r"\b", re.I)    # "in the celcius"
_HOW_MANY_UNIT = re.compile(r"\bhow\s+many\s+" + _UNIT + r"\b", re.I)             # "how many km is ..."
_CONVERT = re.compile(r"\bconvert\b", re.I)
_HAS_UNIT = re.compile(r"(?<![a-z])" + _UNIT + r"\b", re.I)
_SHORT_TEMP = re.compile(r"\d\s*°?\s*[cfk]\s+(?:to|in|into)\s+°?\s*[cfk]\b", re.I)  # "74 F to C"
_SHORT_FOLLOW_UP = re.compile(                                                     # "and in celsius?"
    r"^\s*(?:and|ok|okay|now|also|so|then|what\s+about|how\s+about)?\s*,?\s*(?:in|to|into)\s+"
    r"(?:the\s+)?" + _UNIT + r"\b\s*(?:please|pls)?\s*[?.!]*\s*$", re.I)
_BACK_REFERENCE = re.compile(r"\b(?:above|that|this|it|those|these|previous|earlier|same)\b", re.I)
# The value to convert is not known yet: the weather now, a price, an exchange rate.
_LIVE = re.compile(
    r"\b(?:weather|forecast|rain\w*|humid\w*|climate|hot|cold|warm|current(?:ly)?|right\s+now|"
    r"today'?s?|tonight|tomorrow'?s?|yesterday'?s?|latest|news|price[sd]?|cost\w*|rates?|exchange|"
    r"stocks?|live|online|internet|web|search\w*|look\s+up|google|"
    r"dollars?|usd|rupees?|inr|rs|euros?|eur|yen|dirhams?|currenc\w+|gbp|sterling|bitcoin|crypto\w*)\b|"
    r"[$€£₹¥]|"
    r"\b(?:temperature|temp)\s+(?:in|at|of|for)\s+(?!(?:the\s+)?" + _UNIT + r"\b)", re.I)

_CALC_LEAD = re.compile(r"^\s*" + _POLITE + r"(?:what\s+is|what's|whats|how\s+much\s+is|calculate|"
                        r"compute|solve|evaluate|work\s+out)?\s*", re.I)
_NUM = r"\(?\s*\d[\d,]*(?:\.\d+)?\s*\)?"
_OPERATOR = r"(?:[-+*/×÷^]|\s+x\s+|\s+(?:plus|minus|times|multiplied\s+by|divided\s+by|over)\s+)"
_EXPRESSION = re.compile(r"^" + _NUM + r"(?:\s*" + _OPERATOR + r"\s*" + _NUM + r")+\s*[?=.!]*\s*$", re.I)
_PERCENT_OF = re.compile(r"\d\s*(?:%|percent|per\s+cent)\s+of\s+\d", re.I)       # "15% of 2400"
_ROOT_OF = re.compile(r"\b(?:square|cube)\s+root\s+of\s+\d", re.I)
_DATE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")  # not a subtraction


def is_calculation(text: str) -> bool:
    """True for a unit conversion or a sum that needs no internet: "convert 74 fahrenheit to
    celsius", "give me the above temperature in celsius" (the number is in the earlier answer),
    "and in celsius?", "what is 15% of 2400", "25*48 + 3". False when the value itself must
    come from the web ("the temperature in Tirumala in celsius", "100 dollars to rupees")."""
    if _PERCENT_OF.search(text) or _ROOT_OF.search(text):
        return True
    if _EXPRESSION.match(_CALC_LEAD.sub("", text, count=1)) and not _DATE.search(text):
        return True
    if _LIVE.search(text):
        return False
    if _SHORT_TEMP.search(text) or _SHORT_FOLLOW_UP.match(text):
        return True
    target = _TO_UNIT.search(text) or _HOW_MANY_UNIT.search(text) or (
        _CONVERT.search(text) and _HAS_UNIT.search(text))
    return bool(target) and bool(re.search(r"\d", text) or _BACK_REFERENCE.search(text))


def code_route(text: str) -> dict | None:
    """The routes code decides without the router model (the clock is asked before this), or
    None. File management gets the fixed reply; a plain search request always searches; a
    conversion or a sum is answered by the chat model without searching."""
    if is_file_management(text):
        return {"intent": "unsupported",
                "route_reason": "code: file and folder management is not part of this assistant"}
    if asks_to_search(text):
        return {"intent": "research", "route_reason": "code: the user asked to search the web"}
    if is_calculation(text):
        return {"intent": "chat", "route_reason": "code: a conversion or calculation, no web search needed"}
    return None


def upgrade_route(decision: dict, state: AssistantState) -> dict:
    """Code correction of the router model's choice for the last user message:
    research + a document format -> multi_step."""
    last = next((m for m in reversed(state.get("messages", [])) if isinstance(m, HumanMessage)), None)
    text = str(last.content) if last is not None else ""
    if decision.get("intent") == "research" and _DOCUMENT_WORDS.search(text):
        reason = f"{decision.get('route_reason', '')} (code: it also asks for a document, so multi_step)"
        return {**decision, "intent": "multi_step", "route_reason": reason.strip()}
    return decision
