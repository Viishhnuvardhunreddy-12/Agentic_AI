"""Facts the user asked the assistant to remember, in data/memory.sqlite (this laptop only).

"remember that my manager is Ravi" -> one row: label "manager", value "Ravi". A new value for
the same label replaces the old one. The facts go into the system prompt of the chat model and
of the document writer, never into web research (`redact` also takes them out of a query).
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.memory.memory_requests import Fact, as_a_name
from app.tools.fuzzy import best_match, normalise

log = logging.getLogger(__name__)

_TABLE = """CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, label TEXT NOT NULL,
    value TEXT NOT NULL, saved_at TEXT NOT NULL)"""

PROMPT_INTRO = (
    "Facts the user asked you to remember. Use them when they fit the request, for example the "
    "user's name in an email instead of a [placeholder]. They are about the user, not about you: say "
    "'your name is ...', never 'my name is ...'. Don't mention them when they don't matter."
)


class MemoryFull(Exception):
    """The facts are sent with every chat message, so their total length is limited."""


_ORDINARY = frozenset(("new", "the", "and", "for"))


def _private_parts(fact: Fact) -> list[str]:
    """What must not be searched for: the value ("Ravi Kumar") and each name in it ("Ravi",
    "Kumar"; from a sentence, "Zentree" in "I work at Zentree"), longest first."""
    words = re.findall(r"\w+", fact.value)
    names = [w for w in (words if fact.label else words[1:])
             if len(w) >= 3 and w[0].isupper() and w.lower() not in _ORDINARY]
    return [fact.value, *names]


# "[Your Name]", "[Manager's Name]", "[आपका नाम]" -> the entry that fills it
_BLANK = re.compile(r"\[([^\[\]\n]{2,60})\](?!\()")
_BLANKS = {"आपका नाम": "name", "मेरा नाम": "name", "मैनेजर का नाम": "manager", "प्रबंधक का नाम": "manager",
           "మీ పేరు": "name", "నా పేరు": "name", "మేనేజర్ పేరు": "manager"}
_SAME = (("name", "full name"), ("manager", "boss", "supervisor", "reporting manager", "line manager"),
         ("job title", "designation", "position", "role"), ("company", "organization", "organisation", "employer"),
         ("phone", "phone number", "mobile", "mobile number", "contact number"),
         ("email", "email address", "email id", "mail id"))


def _blank_label(blank: str) -> tuple[str, bool]:
    """The entry a blank asks for, and whether it asks for a name. "" for "[Name]" alone and
    "[Recipient's Name]": those are someone else, or unclear."""
    if blank.strip() in _BLANKS:
        return _BLANKS[blank.strip()], True
    words = re.sub(r"^(?:insert|enter|add|fill in)\s+", "", blank.strip().lower().replace("’", "'"))
    mine = re.match(r"(?:your|my)\s+(.+)", words)
    words = mine.group(1) if mine else words
    if words in ("name", "full name"):
        return ("name" if mine else ""), True
    person = re.fullmatch(r"(.+?)(?:'s)?\s+(?:full\s+)?name", words)
    return (person.group(1), True) if person else (words, False)


def fact_key(fact: Fact) -> str:
    return normalise(fact.label) if fact.label else "= " + normalise(fact.value)


class MemoryStore:
    def __init__(self, path: Path, *, max_chars: int = 2000) -> None:
        self.path = path
        self.max_chars = max_chars

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """One short connection per use: the web page runs each turn in another thread."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as conn:
            conn.execute("PRAGMA secure_delete=ON")  # a forgotten value is overwritten in the file
            conn.execute(_TABLE)
            with conn:  # commit, or roll back on an error
                yield conn

    def all(self) -> list[Fact]:
        if not self.path.exists():
            return []
        with self._db() as conn:
            return [Fact(label, value) for label, value in
                    conn.execute("SELECT label, value FROM facts ORDER BY id")]

    def save(self, fact: Fact) -> str | None:
        """Save a fact. Returns the value it replaces, or None when it is new."""
        key = fact_key(fact)
        with self._db() as conn:
            row = conn.execute("SELECT value FROM facts WHERE key = ?", (key,)).fetchone()
            others = conn.execute("SELECT COALESCE(SUM(LENGTH(label) + LENGTH(value)), 0) FROM facts "
                                  "WHERE key != ?", (key,)).fetchone()[0]
            if others + len(fact.label) + len(fact.value) > self.max_chars:
                raise MemoryFull(f"{self.max_chars} characters")
            conn.execute(
                "INSERT INTO facts (key, label, value, saved_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET label = excluded.label, value = excluded.value, "
                "saved_at = excluded.saved_at",
                (key, fact.label, fact.value, datetime.now(timezone.utc).isoformat(timespec="seconds")))
        return row[0] if row else None

    def find(self, what: str) -> Fact | None:
        """The one fact meant by "manager", "manger", "Ravi" or "short emails"."""
        facts, key = self.all(), normalise(what)
        if not key:
            return None
        for f in facts:
            if key in (normalise(f.label), normalise(f.value)):
                return f
        label = best_match(what, [f.label for f in facts])
        if label:
            return next(f for f in facts if f.label == label)
        inside = [f for f in facts if len(key) >= 3 and f" {key} " in f" {normalise(f.value)} "]
        if len(inside) == 1:
            return inside[0]
        value = best_match(what, [f.value for f in facts])
        return next((f for f in facts if f.value == value), None)

    def forget(self, fact: Fact) -> None:
        with self._db() as conn:
            conn.execute("DELETE FROM facts WHERE key = ?", (fact_key(fact),))

    def forget_all(self) -> int:
        with self._db() as conn:
            return conn.execute("DELETE FROM facts").rowcount

    def prompt(self) -> str:
        """The facts for a system prompt, "" when there are none. A damaged file is logged and
        ignored here, so it can never stop the chat."""
        try:
            facts = self.all()
        except sqlite3.Error as exc:
            log.warning("Saved facts can't be read (%s): %s", self.path, exc)
            return ""
        if not facts:
            return ""
        lines = [f"- The user's {f.label}: {f.value}" if f.label else f'- The user said: "{f.value}"'
                 for f in facts]
        return "\n".join([PROMPT_INTRO, *lines])

    def fill(self, text: str) -> str:
        """Put saved facts into the blanks of a text: "Dear [Manager's Name]" -> "Dear Ravi". The
        prompt asks the model for this, but a small model often leaves the blank. Unknown or
        unclear blanks stay for the user."""
        if "[" not in text:
            return text
        try:
            saved = {normalise(f.label): f.value for f in self.all() if f.label}
        except sqlite3.Error:
            return text

        def value(m: re.Match[str]) -> str:
            label, is_name = _blank_label(m.group(1))
            same = next((group for group in _SAME if label in group), (label,))
            found = next((saved[k] for k in (label, *same) if k in saved), None)
            if found is None:
                return m.group()
            return as_a_name(found) if is_name else found

        return _BLANK.sub(value, text)

    def redact(self, query: str, said: str) -> str:
        """Take saved values out of a web search query, unless the user wrote them (`said`)."""
        try:
            facts = self.all()
        except sqlite3.Error:
            return query
        spoken = f" {normalise(re.sub(r'[^\w\u0900-\u0D7F]+', ' ', said))} "
        for part in sorted((p for f in facts for p in _private_parts(f)), key=len, reverse=True):
            if f" {normalise(part)} " not in spoken:
                query = re.sub(r"(?<!\w)" + re.escape(part) + r"(?!\w)", " ", query, flags=re.I)
        return re.sub(r"\s+", " ", query).strip()
