"""Saved chats: list, search and delete them. Read from data/checkpoints.sqlite (Dec 2026).

There is no second copy or index of the chats: a search reads the last state of each
conversation, so a deleted chat is really gone. No model: a
search is word matching with spelling tolerance, and the reply quotes the chat itself.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from app.tools.fuzzy import best_match, corrected_note
from app.tools.pictures import PictureStore, pictures_in
from app.tools.plain_math import plain_math

log = logging.getLogger(__name__)

# ---------------------------------------------------------------- memory turns
_MEMORY = "memory"  # marks replies about saved facts and old chats


def memory_reply(text: str) -> AIMessage:
    """A reply about saved facts or old chats. It is marked, so that web research never sees it
    and a search of old chats doesn't find earlier searches."""
    return AIMessage(text, additional_kwargs={_MEMORY: True})


def is_memory_reply(message: AnyMessage) -> bool:
    return isinstance(message, AIMessage) and bool(message.additional_kwargs.get(_MEMORY))


def without_memory_turns(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """The conversation without "remember ...", "what did we discuss ..." and their replies."""
    kept: list[AnyMessage] = []
    for m in messages:
        if is_memory_reply(m):
            if kept and isinstance(kept[-1], HumanMessage):
                kept.pop()
        else:
            kept.append(m)
    return kept


# ---------------------------------------------------------------- reading the chats
@dataclass(frozen=True)
class Conversation:
    id: str
    messages: list[AnyMessage]
    started: datetime
    updated: datetime

    @property
    def title(self) -> str:
        first = next((str(m.content) for m in self.messages if isinstance(m, HumanMessage)), "")
        return shorten(first, 60) or "(empty)"


def shorten(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:") + "..."


_FIRST_AND_LAST = """
SELECT c.thread_id, c.checkpoint_id = t.last, c.type, c.checkpoint FROM checkpoints c JOIN (
    SELECT thread_id, MIN(checkpoint_id) AS first, MAX(checkpoint_id) AS last FROM checkpoints
    WHERE checkpoint_ns = '' GROUP BY thread_id ORDER BY last DESC LIMIT ?
) t ON c.thread_id = t.thread_id AND c.checkpoint_ns = '' AND c.checkpoint_id IN (t.first, t.last)
ORDER BY t.last DESC, c.checkpoint_id"""


def load_conversations(db_path: Path, limit: int | None = None) -> list[Conversation]:
    """Saved conversations, newest first. One that can't be read is logged and left out."""
    if not db_path.exists():
        return []
    with closing(sqlite3.connect(db_path, timeout=5)) as conn:
        try:
            rows = conn.execute(_FIRST_AND_LAST, (-1 if limit is None else limit,)).fetchall()
        except sqlite3.OperationalError:  # no conversation saved yet
            return []
    serde = JsonPlusSerializer()
    started: dict[str, datetime] = {}
    chats = []
    for thread_id, is_last, kind, blob in rows:
        try:
            state = serde.loads_typed((kind, blob))
            when = datetime.fromisoformat(state["ts"]).astimezone()
            started.setdefault(thread_id, when)
            if is_last:
                messages = [m for m in state["channel_values"].get("messages", [])
                            if isinstance(m, (HumanMessage, AIMessage))]
                chats.append(Conversation(thread_id, messages, started[thread_id], when))
        except Exception as exc:  # one damaged chat must not hide the others
            log.warning("Conversation %s can't be read: %s", thread_id, exc)
    return chats


def delete_conversation(checkpointer: Any, thread_id: str, pictures: PictureStore | None = None) -> bool:
    """Delete one conversation for good, with its pictures. False when there is none with that name. SQLite
    overwrites deleted rows (`secure_delete`); the checkpoint then also removes them from its
    write-ahead file, so no text is left behind while the app keeps running."""
    saved = checkpointer.get_tuple({"configurable": {"thread_id": thread_id}}) if thread_id else None
    if saved is None:
        return False
    if pictures is not None:
        pictures.remove(pictures_in(saved.checkpoint["channel_values"].get("messages", [])))
    conn = getattr(checkpointer, "conn", None)  # the in-memory checkpointer in tests has none
    if conn is not None:
        conn.execute("PRAGMA secure_delete=ON")
    checkpointer.delete_thread(thread_id)
    if conn is not None:
        with checkpointer.lock:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    return True


# ---------------------------------------------------------------- search
@dataclass(frozen=True)
class Found:
    conversation: Conversation
    question: str  # the user's message where the topic came up
    answer: str    # the start of the assistant's answer to it


@dataclass(frozen=True)
class SearchResult:
    found: list[Found] = field(default_factory=list)
    total: int = 0
    note: str = ""  # "I took 'nipha' to mean 'nipah'."


_WORD = re.compile(r"[\w\u0900-\u097F\u0C00-\u0C7F]+")
_SMALL_WORDS = frozenset(
    "a an and are about at by can did do does for from has have how i in is it me my of on or our "
    "that the this to was we were what when where which who why with you your".split())


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _same(asked: str, word: str) -> bool:
    """"email" and "emails" count as the same word."""
    short, long = sorted((asked, word), key=len)
    return short == long or (len(short) >= 4 and len(long) - len(short) <= 3 and long.startswith(short))


def period(when: str, now: datetime) -> tuple[datetime, datetime]:
    """Start and end of "today", "yesterday", "this week" (from Monday), "last month", ..."""
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    monday, first = today - timedelta(days=today.weekday()), today.replace(day=1)
    return {
        "today": (today, now),
        "yesterday": (today - timedelta(days=1), today),
        "this week": (monday, now),
        "last week": (monday - timedelta(days=7), monday),
        "this month": (first, now),
        "last month": ((first - timedelta(days=1)).replace(day=1), first),
    }[when]


def _exchanges(messages: Sequence[AnyMessage]) -> list[tuple[str, str]]:
    """(question, answer) pairs; several replies to one question belong together."""
    pairs: list[tuple[str, str]] = []
    for m in without_memory_turns(messages):
        text = str(m.content)
        if isinstance(m, HumanMessage):
            pairs.append((text, ""))
        elif pairs:
            question, answer = pairs[-1]
            pairs[-1] = (question, f"{answer}\n{text}".strip())
    return pairs


def _excerpt(answer: str, words: set[str], limit: int = 300) -> str:
    """The answer from the first sentence that mentions the topic, without its source list."""
    answer = re.split(r"\n\s*Sources:\s*\n", answer, maxsplit=1)[0]
    sentences = [s for s in re.split(r"(?<=[.!?।])\s+|\n+", answer) if s.strip()]
    start = next((i for i, s in enumerate(sentences)
                  if any(_same(q, w) for q in words for w in _words(s))), 0)
    text = re.sub(r"\*\*|(?m:^\s*#{1,6}\s+)", "", plain_math(" ".join(sentences[start:])))
    return shorten(text, limit)


def search_conversations(chats: Sequence[Conversation], topic: str, when: str = "", *,
                         now: datetime | None = None, limit: int = 3) -> SearchResult:
    """The conversations about `topic` (and from the period `when`), best match first: the most
    topic words in one question and its answer, then the newest. Without a topic: the newest."""
    if when:
        start, end = period(when, now or datetime.now().astimezone())
        chats = [c for c in chats if c.started < end and c.updated >= start]
    pairs = [(c, _exchanges(c.messages)) for c in chats]
    pairs = [(c, p) for c, p in pairs if p]  # chats with only memory questions say nothing new
    asked = [w for w in dict.fromkeys(_WORD.findall(topic.lower())) if w not in _SMALL_WORDS]
    if not asked:
        if topic.strip():
            return SearchResult()
        found = [Found(c, shorten(p[0][0], 100), "") for c, p in pairs]
        return SearchResult(found[:limit], len(found))

    indexed = [(c, [(q, a, _words(f"{q} {a}")) for q, a in p]) for c, p in pairs]
    vocabulary = {w for _, p in indexed for _, _, ws in p for w in ws}
    notes, spellings = [], {}  # topic word -> the words in the chats that count as it
    for word in asked:
        used = word
        same = {v for v in vocabulary if _same(word, v)}
        if not same:  # it occurs nowhere, so it may be misspelt
            used = best_match(word, vocabulary) or word
            same = {v for v in vocabulary if _same(used, v)}
        if used != word:
            notes.append(corrected_note(word, used))
        spellings[used] = same

    scored = []
    for c, exchanges in indexed:
        hits = [sum(not same.isdisjoint(ws) for same in spellings.values()) for _, _, ws in exchanges]
        best = max(hits)
        if best:
            q, a, _ = exchanges[hits.index(best)]
            scored.append((best, c, Found(c, shorten(q, 100), _excerpt(a, set(spellings)))))
    top = max((s[0] for s in scored), default=0)
    if top * 2 < len(spellings):  # one common word out of three isn't the topic
        return SearchResult()
    found = [f for best, _, f in sorted(scored, key=lambda s: s[1].updated, reverse=True) if best == top]
    return SearchResult(found[:limit], len(found), " ".join(notes))
