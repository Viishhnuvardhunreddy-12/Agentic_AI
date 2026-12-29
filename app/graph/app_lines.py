"""The app's own lines, such as "Saved ~/.../report.pdf (PDF, 41 KB).": only code may write them.

Seen on the laptop (29 Dec 2026): after one real "Saved letter_to_rahul.pdf ..." the 4B model
copied the line. The next letter was only a made-up "Saved ..." reply that the web page showed as
a file, and a Word document contained a "Saved ..." line instead of the letter. Two measures:

- the model doesn't see these lines: `without_app_lines` takes them out of the conversation, and
  `documents_note` tells it in the system prompt which documents were made;
- code reads what the model writes: `claims_a_file` finds a sentence that says a file was made (the
  chat never makes one), `without_fake_lines` cleans the text of a new document.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from app.graph.loops import CHECK_TELUGU
from app.memory.promises import NOT_SAVED_NOTE
from app.tools.pictures import NOTE_STARTS

NO_FILE_NOTE = "I haven't made a file for this. If you want one, say: save it as a PDF."
NO_FILE_REPLY = ("I haven't made a file, and I couldn't write the text this time. Please ask again. For a file, "
                 "add for example: as a PDF.")

_FORMATS = r"(?:PDF|DOCX|MD|TXT|XLSX)"
_SAVED_LINE = re.compile(r"\b(?:Saved|Updated)\b\W+(?P<path>\S.*?\.(?:pdf|docx|md|txt|xlsx))\W+\(" + _FORMATS + r",", re.I)
# the model's variants: "Saved ~/x/letters/a.docx (Word document, 12.4 KB)", "Saved as ~/x/a.pdf"
_LIKE_A_SAVED_LINE = re.compile(r"\b(?:Saved|Updated|Created)\b\W+(?:(?:as|to|in)\W+)?[~./]*[\w./ ()-]*/[\w. ()-]+\.(?:pdf|docx|md|txt|xlsx)\b", re.I)
_OTHER_LINES = re.compile(r"^(?:Cancelled\. The document was not changed\.|Saved\. I'll know this in new|Forgotten: |"
                          r"Done\. I've forgotten )")
_A_FILE = r"\b(?:pdf|docx?|xlsx|word|excel|markdown|file|document|spreadsheet)\b"
_MADE = r"(?:saved|created|generated|made|exported|attached|prepared|updated)"
_CLAIMS = (
    _SAVED_LINE, _LIKE_A_SAVED_LINE,
    re.compile(r"\bI(?:\s+have|['’]ve)\s+(?:(?:now|also|just|already)\s+)*" + _MADE + r"\b.*" + _A_FILE, re.I),
    re.compile(_A_FILE + r"\s+(?:has|have)\s+(?:now\s+|just\s+)*been\s+" + _MADE + r"\b", re.I),
)


# notes the chat node adds below an answer (each is a paragraph of its own)
_NOTES = re.compile(r"\n*(?:---\n+)?^(?:" + "|".join(map(re.escape, (
    NO_FILE_NOTE, NOT_SAVED_NOTE, CHECK_TELUGU, "(I stopped here because the text kept repeating itself.", *NOTE_STARTS))) + r")[^\n]*$", re.M)


def without_app_notes(text: str) -> str:
    """An answer without the app's own notes below it: they belong neither into a document nor
    into what the model sees (it would copy them)."""
    return _NOTES.sub("", text).strip() if _NOTES.search(text) else text


def is_app_line(message: AnyMessage) -> bool:
    """True for a reply that only reports what the app did (saved, updated, cancelled, remembered)."""
    text = str(message.content).strip()
    return isinstance(message, AIMessage) and bool(
        (m := _SAVED_LINE.search(text)) and m.start() == 0 or _OTHER_LINES.match(text))


def without_app_lines(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """The conversation for a model that writes text: no app lines, and no request whose only
    answer was one (it is done; the model would answer it again)."""
    kept: list[AnyMessage] = []
    dropped = False  # an app line since the last user message
    for m in [*messages, None]:
        if m is not None and is_app_line(m):
            dropped = True
            continue
        if m is None or isinstance(m, HumanMessage):
            if dropped and kept and isinstance(kept[-1], HumanMessage):
                kept.pop()
            dropped = False
        if isinstance(m, AIMessage) and _NOTES.search(str(m.content)):
            m = AIMessage(without_app_notes(str(m.content)))
        if m is not None:
            kept.append(m)
    return kept


def documents_note(messages: Sequence[AnyMessage]) -> str:
    """For the system prompt: which documents the app made in this conversation. "" for none."""
    made, asked = [], ""
    for m in messages:
        if isinstance(m, HumanMessage):
            asked = re.sub(r"\s+", " ", str(m.content)).strip()[:150]
        elif is_app_line(m) and (found := _SAVED_LINE.search(str(m.content))):
            made.append(f'- {found["path"].rsplit("/", 1)[-1]}, for the request: "{asked}"')
    if not made:
        return ""
    return ("Documents this app already made in this conversation (those requests are done):\n" + "\n".join(made[-5:]) +
            "\nThe app makes files and reports them itself. You write only the text the user asks for now; "
            "never say that a file was made.")


def claims_a_file(sentence: str) -> bool:
    """True for a sentence that says a file was saved or made."""
    return any(p.search(sentence) for p in _CLAIMS)


def without_fake_lines(markdown: str) -> str:
    """The text of a new document without lines that claim a file. "" when nothing but a title is
    left: that is no document."""
    lines = [ln for ln in markdown.splitlines() if not (_SAVED_LINE.search(ln) or _LIKE_A_SAVED_LINE.search(ln))]
    if len(lines) == len(markdown.splitlines()):
        return markdown
    body = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
    return "\n".join(lines).strip() if body else ""
