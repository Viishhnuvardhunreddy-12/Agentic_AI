"""What a message says about files: which formats, and whether it only wants the previous answer saved.

Laptop, 30 Dec 2026: after a letter, "put this document and pdf and give me both the files" was understood by the model as a
new text in one format, and the PDF held nothing but its title. Both are plain to see in the words, so code decides them.
"""

from __future__ import annotations

import re

_FILE_NAME = re.compile(r"\S+\.(?:pdf|docx?|md|txt|xlsx|csv)\b", re.I)
_KIND = r"(?:\s+(?:files?|documents?|docs?|format|version|sheet))?"
_FORMATS = re.compile(
    rf"\b(?:(?P<pdf>pdfs?){_KIND}|(?P<docx>(?:ms\s+)?word|docx?){_KIND}|(?P<xlsx>excel|xlsx|spreadsheets?){_KIND}|"
    rf"(?P<md>markdown|md){_KIND}|(?P<txt>txt|text\s+files?)|(?P<any>documents?))\b", re.I)
_JOINED = re.compile(r"(?:\s|[,&+/]|\b(?:and|also|as|well|in|a|an|the|aur|mariyu|one|another|too|both|then|plus|files?|copy)\b)*", re.I)


def requested_formats(asked: str) -> list[str]:
    """The formats a message asks for, in order: "a document and a pdf" -> docx, pdf. Several only when they stand together
    ("a pdf about word" is one). [] when it names none, or only says "document"."""
    text = _FILE_NAME.sub(" ", asked)
    source = re.search(r"\b(?:convert|turn|change|export)\b.*?\b(?:in)?to\b", text, re.I)
    if source:
        text = text[source.end():]  # "turn the pdf into a word document": only what it becomes
    found: list[str] = []
    end = None
    for m in _FORMATS.finditer(text):
        if end is not None and not _JOINED.fullmatch(text[end:m.start()]):
            break
        found.append(str(m.lastgroup))
        end = m.end()
    if set(found) <= {"any"}:
        return []
    return list(dict.fromkeys("docx" if f == "any" else f for f in found))


# another text than the one above is wanted
_NEW_TEXT = re.compile(r"\b(?:summar\w+|translat\w+|rewrite|explain\w*|describe|description|reports?|notes|essay|tips?|about|short\w*|long\w*|"
                       r"simpl\w+|formal|informal|better|improve|correct|fix|polish|changes?|add|remove|updates?|replace|with(?:out)?|"
                       r"(?:in|into|to)\s+(?:hindi|telugu|english)|(?:hindi|telugu|english)\s+(?:me|mein|lo))\b|"
                       r"\bwrite\b(?!\s+(?:this|that|it|these)\b)", re.I)
_SAVE_IT = re.compile(r"\b(?:save|put|store|export|convert|turn|download|write|give\s+me|get\s+me|send\s+me)\s+(?:me\s+)?"
                      r"(?:this|that|it|these|those|the\s+above|the\s+same)\b", re.I)
_KNOWN = frozenset("a above all also an and answer application as aur both can convert copy could create do documents document done download dono "
                   "email equations export file files format formats for from generate get give i in into is isko ise it kar karo ke kindly last "
                   "letter mail make mariyu me message mujhe need of okay ok one please pls plz poem previous put reply same save send solution "
                   "store story table text that the then these this to too turn two want well with would write you your yeh ye".split())


def saves_previous_answer(asked: str) -> bool:
    """True when a message only wants the answer above in a file ("put this in a pdf", "save as word", "pdf"): then its text
    is saved word for word, not written again."""
    text = _FORMATS.sub(" ", _FILE_NAME.sub(" file ", asked))
    if _NEW_TEXT.search(text):
        return False
    return bool(_SAVE_IT.search(text)) or all(w in _KNOWN for w in re.findall(r"[^\W\d_]+", text.lower()))


def only_a_title(markdown: str, title: str = "") -> bool:
    """True for a text without content: headings, and lines that only repeat them."""
    def bare(line: str) -> str:
        return " ".join(re.findall(r"\w+", line.lower()))
    lines = [ln.strip() for ln in markdown.splitlines() if ln.strip()]
    titles = {bare(ln) for ln in lines if ln.startswith("#")} | {bare(title)}
    return all(ln.startswith("#") or bare(ln) in titles or not bare(ln) for ln in lines)
