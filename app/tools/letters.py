"""Letters saved as files: what the writing model is asked, and tidying what it wrote (no model here).

Seen on the laptop (29 Dec 2026): "write a short letter in Telugu to Rahul as a PDF" became a table
(Title, To, Date, Body) below the heading "Short Letter to Rahul". The same model also wrote "I'm
unable to generate a PDF file directly in this environment" into the PDF. So the model isn't told
about the file any more, and code tidies what it still gets wrong.
"""

from __future__ import annotations

import re

_FORMAT = r"(?:ms\s+)?(?:pdfs?|word|docx?|markdown|md|txt|text)(?:\s+(?:document|file|doc|format))?"
_AS_A_FILE = re.compile(r"[\s,]*(?:\b(?:and|then)\s+)?\b(?:save|store|put|export|download)\s+(?:it|this|that)\b.*$|"
                        r"\s+(?:as|in|into|to)\s+(?:an?\s+|the\s+)?(?:new\s+)?" + _FORMAT + r"(?=\s*(?:$|[,.!?]|\band\b))", re.I)
_A_FORMAT_ABOUT = re.compile(r"\b((?:write|make|create|prepare|generate)\s+(?:me\s+)?(?:an?\s+)?(?:new\s+)?(?:\w+\s+)?)" + _FORMAT +
                             r"(?=\s+(?:about|on|for|with|of|to)\b)", re.I)

_LETTER = re.compile(r"\b(?:letters?(?!\s+(?:of\s+the\s+alphabet|case))|e-?mails?|applications?|chitthi|patra|lekha|uttaram|resignation)\b|"
                     r"चिट्ठी|पत्र|ఉత్తరం|లేఖ", re.I)
_ABOUT_LETTERS = re.compile(r"\b(?:capital|small|upper\s*case|lower\s*case)\s+letters\b|\b(?:about|on)\s+(?:\w+\s+){0,2}(?:e-?mails?|letters?|applications?)\b", re.I)


def without_file_words(asked: str) -> str:
    """"write a letter to Rahul as a PDF" -> "write a letter to Rahul": what to write, not where it goes."""
    text = _AS_A_FILE.sub("", asked.strip())
    text = _A_FORMAT_ABOUT.sub(r"\1document", text)
    return re.sub(r"\s+", " ", text).strip(" ,") or asked.strip()


def is_letter_request(asked: str) -> bool:
    return bool(_LETTER.search(asked)) and not _ABOUT_LETTERS.search(asked)


# ---------------------------------------------------------------- talk about the file
_FILE = r"\b(?:pdf|word|docx?|files?|document\s+editor|google\s+docs|this\s+(?:environment|chat|format))\b"
_ABOUT_ITSELF = re.compile(r"\bI(?:\s+am|['’]m|\s+can(?:not|['’]t)?|\s+do)\b[^.\n]*\b(?:unable|not\s+able|cannot|can['’]t|don['’]t)\b[^.\n]*" + _FILE
                           + r"|\bI(?:\s+cannot|\s+can['’]t)\s+(?:directly\s+)?(?:generate|create|make|export|save|attach)\b[^.\n]*" + _FILE
                           + r"|\bcopy\s+(?:this|the)\s+(?:text|content)\s+into\b", re.I)
_LEAD_IN = re.compile(r"^\W*(?:sure|certainly|of\s+course|here(?:['’]s|\s+is)|below\s+is)\b[^\n]*:\W*$", re.I)
_NOTE = re.compile(r"^\W*(?:note|disclaimer|please\s+note)\b[^\n]*\b(?:this|the)\s+(?:letter|document|text|content|email|draft)\b", re.I)


def without_notes(markdown: str) -> str:
    """The document without the model's remarks about itself: "I'm unable to generate a PDF ...",
    "Here is the letter:", "*Note: this letter is a placeholder*"."""
    parts = re.split(r"\n\s*\n", markdown.strip())
    kept = [p for p in parts if not _ABOUT_ITSELF.search(p)]
    if kept and _LEAD_IN.match(kept[0].strip()):
        kept = kept[1:]
    while kept and _NOTE.match(kept[-1].strip()):
        kept.pop()
    if len(kept) == len(parts):
        return markdown
    while kept and re.fullmatch(r"\s*[-*_]{3,}\s*", kept[0]):
        kept.pop(0)
    while kept and re.fullmatch(r"\s*[-*_]{3,}\s*", kept[-1]):
        kept.pop()
    return "\n\n".join(kept).strip()


# ---------------------------------------------------------------- a form instead of a letter
_FIELDS = {"title": "", "to": "", "from": "", "recipient": "", "sender": "", "date": "date", "subject": "subject",
           "body": "text", "content": "text", "message": "text", "letter": "text", "greeting": "text", "salutation": "text",
           "closing": "text", "signature": "text"}
_FIELD_LINE = re.compile(r"^\W*(?P<name>[A-Za-z]+)\W*:\W*?(?P<value>[^\s*].*|)$")


def _fields(markdown: str) -> list[tuple[str, str]]:
    """The rows of a two-column form, or the "**Date:** ..." lines before "**Body:**". Else []."""
    lines = markdown.strip().splitlines()
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines if ln.strip()]
    if rows and all(ln.strip().startswith("|") for ln in lines if ln.strip()) and all(len(r) == 2 for r in rows):
        return [(a.strip("*: ").lower(), b) for a, b in rows if not re.fullmatch(r":?-+:?", a)]
    found: list[tuple[str, str]] = []
    for i, line in enumerate(lines):
        m = _FIELD_LINE.match(line.strip())
        name = m["name"].lower() if m else ""
        if name not in _FIELDS:
            if line.strip():
                return []  # something else first: a normal letter ("To\nThe Manager ...")
            continue
        if _FIELDS[name] == "text":
            return [*found, (name, "\n".join([m["value"], *lines[i + 1:]]))]
        found.append((name, m["value"]))
    return []


def letter_from_fields(markdown: str) -> str:
    """A letter from a form with the rows Title, To, Date, Body; any other text is returned as it is."""
    fields = _fields(re.sub(r"^\s*#{1,6}\s[^\n]*\n+", "", markdown))
    names = [name for name, _ in fields]
    if not any(_FIELDS.get(n) == "text" for n in names) or any(n not in _FIELDS for n in names):
        return markdown
    parts = []
    for name, value in fields:
        value = re.sub(r"\s*<br\s*/?>\s*", "\n\n", value).strip()
        kind = _FIELDS[name]
        if value and kind:
            parts.append(f"**Subject:** {value}" if kind == "subject" else value)
    return "\n\n".join(parts)


_GREETING = re.compile(r"\A\s*(?:\**(?:Subject|विषय|విషయం)\**\s*:|(?:Dear|Respected|Hi|Hello)\b[^\n]*[,:]\s*\n|"
                       r"(?:आदरणीय|प्रिय|महोदय|श्रीमान|माननीय|ప్రియమైన|గౌరవనీయ)[^\n]*\n)", re.I)


def looks_like_letter(text: str) -> bool:
    return bool(_GREETING.match(text))


def letter_part(text: str) -> str:
    """The letter in a chat answer, without "Sure! Here is ..." before it and the advice after the
    line "---". A text without a letter comes back as it is."""
    for part in re.split(r"\n\s*(?:-{3,}|\*{3,})\s*(?:\n|$)|\n\s*\n(?=[*_(]*Note:)", text):
        paragraphs = re.split(r"\n\s*\n", part.strip())
        for i in range(min(len(paragraphs), 3)):  # the letter, or the one or two lines before it
            letter = "\n\n".join(paragraphs[i:])
            if looks_like_letter(letter):
                return letter
    return text


def keep_lines(text: str) -> str:
    """Single line breaks in a letter are meant ("Yours," / name; an address): mark them as Markdown
    line breaks. Lists and tables have their own lines."""
    lines = text.split("\n")
    special = re.compile(r"\s*(?:[-*+•]\s|\d+[.)]\s|\||#|$)")
    for i in range(len(lines) - 1):
        if not special.match(lines[i]) and not special.match(lines[i + 1]):
            lines[i] = lines[i].rstrip() + "  "
    return "\n".join(lines)


def tidy_letter(markdown: str) -> str:
    """A letter as it is sent: no form, no title above the greeting, its own lines kept."""
    text = letter_from_fields(markdown.strip())
    title = re.match(r"(?:#{1,6}\s+[^\n]+|\*\*[^\n*]*\bletter\b[^\n*]*\*\*)\n+(?=\S)", text, re.I)
    text = text[title.end():] if title else text
    return keep_lines(text.strip())
