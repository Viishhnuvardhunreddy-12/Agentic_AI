"""Memory agent: saved facts and old chats, by code (no model, no internet).

    supervisor --(code: "remember that ...", "forget ...", "what did we discuss ...")--> memory --> END

It is asked FIRST, before the clock and the router model. Rules (docs/superpowers/specs/
2026-12-29-memory-design.md): a fact is saved only from the user's own message and only when
they ask; "forget everything" needs approval; replies are marked (`memory_reply`) so web
research never sees them; the audit log records that something happened, never the content.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.memory.conversations import (SearchResult, load_conversations, memory_reply, search_conversations)
from app.memory.memory_requests import (Fact, MemoryRequest, clean_label, is_secret, parse_facts,
                                        parse_memory_request)
from app.memory.memory_store import MemoryFull, MemoryStore
from app.security.audit import AuditLog
from app.tools.fuzzy import corrected_note, normalise

log = logging.getLogger(__name__)

NO_SECRETS = ("I don't save passwords, PINs, card numbers or codes, because this memory isn't encrypted. "
              "What you typed is still in this conversation; delete the conversation if you don't want "
              "it kept.")
NO_REMINDERS = ("I can't set reminders or alarms. I can remember facts about you, for example: "
                "remember that my manager is Ravi.")
WHAT_TO_REMEMBER = "What should I remember? For example: remember that my manager is Ravi."
NOTHING_SAVED = ("I haven't saved anything about you yet. Tell me, for example: remember that my "
                 "manager is Ravi.")
HOW_TO_DELETE = ("To delete a conversation, point at it in the list on the web page and press Delete. "
                 "In the terminal, type /delete for this conversation, or /threads and then /delete with its "
                 "number. I ask you to confirm first.")

# "what is my manager's name", "who is my manager", "mera naam kya hai"
_ASKS_FACT = re.compile(r"^\s*(?:(?:do\s+you\s+(?:know|remember)|tell\s+me)\s+)?(?:(?:what(?:['’]s|\s+is|\s+are)|"
                        r"who(?:['’]s|\s+is|\s+are))\s+)?(?:my|mera|meri)\s+(?P<label>[\w'’ -]{1,50}?)"
                        r"(?:\s+is|\s+(?:kya|kaun)\s+hai)?\s*[?.!]*\s*$", re.I)


def describe(fact: Fact) -> str:
    return f"Your {fact.label}: {fact.value}" if fact.label else f'You said: "{fact.value}"'


def _day(when: datetime) -> str:
    return f"{when.day} {when:%B %Y}"


def _user_texts(state: dict) -> list[str]:
    return [str(m.content) for m in state.get("messages", []) if isinstance(m, HumanMessage)]


class MemoryAgent:
    def __init__(self, store: MemoryStore, audit: AuditLog, chats_db: Path) -> None:
        self.store = store
        self.audit = audit
        self.chats_db = chats_db

    # ---------------------------------------------------------------- routing
    def route(self, state: dict) -> dict | None:
        """A routing decision made by code, or None when the message isn't about the memory."""
        text = (_user_texts(state) or [""])[-1]
        request = parse_memory_request(text)
        if request is not None:
            return {"intent": "memory", "route_reason": f"code: memory request ({request.action})"}
        if self._asks_saved_fact(text):
            return {"intent": "chat", "route_reason": "code: a question about a saved fact"}
        return None

    def _asks_saved_fact(self, text: str) -> bool:
        m = _ASKS_FACT.match(text)
        if not m:
            return False
        try:
            labels = {normalise(f.label) for f in self.store.all() if f.label}
        except sqlite3.Error:
            return False
        return normalise(clean_label(m.group("label"))) in labels

    # ---------------------------------------------------------------- the node
    def node(self, state: dict, config: RunnableConfig) -> dict[str, Any]:
        thread = config.get("configurable", {}).get("thread_id", "")
        texts = _user_texts(state)
        request = parse_memory_request(texts[-1]) or MemoryRequest("list")
        try:
            text = self._answer(request, state["messages"], texts, thread)
        except sqlite3.Error as exc:
            log.error("Memory file failed: %s", exc)
            text = f"I couldn't use my memory file ({self.store.path.name}): {exc}."
        return {"messages": [memory_reply(text)]}

    def _answer(self, req: MemoryRequest, messages: list[AnyMessage], texts: list[str], thread: str) -> str:
        if req.action == "save":
            return self._save(list(req.facts), texts[-1], thread)
        if req.action == "save_previous":
            before = texts[-2] if len(texts) > 1 else ""  # the user's message, never the assistant's
            return self._save(parse_facts(before), before, thread)
        if req.action == "list":
            return self._list()
        if req.action == "forget":
            return self._forget(req.text, messages, thread)
        if req.action == "forget_all":
            return self._forget_all(thread)
        if req.action == "search":
            return self._search(req, messages, thread)
        return NO_REMINDERS if req.action == "reminder" else HOW_TO_DELETE

    # ---------------------------------------------------------------- facts
    def _save(self, facts: list[Fact], said: str, thread: str) -> str:
        if not facts:
            return WHAT_TO_REMEMBER
        if is_secret(said):
            self.audit.record("memory_refused", thread_id=thread, reason="looks like a password or code")
            return NO_SECRETS
        lines, full = [], False
        for fact in facts:
            try:
                old = self.store.save(fact)
            except MemoryFull:
                full = True
                break
            changed = fact.label and old and normalise(old) != normalise(fact.value)
            lines.append(f"- {describe(fact)}" + (f" (it was {old})" if changed else ""))
        if lines:
            self.audit.record("memory_saved", thread_id=thread, count=len(lines))
        saved = "Saved. I'll know this in new conversations too:\n" + "\n".join(lines) if lines else ""
        if full:
            note = ("My memory is full, so I couldn't save " + ("everything" if lines else "that") +
                    ". Ask \"what do you remember about me?\" and tell me what to forget first.")
            return f"{saved}\n{note}".strip()
        return saved

    def _list(self) -> str:
        facts = self.store.all()
        if not facts:
            return NOTHING_SAVED
        name = facts[0].label or facts[0].value
        return ("This is what you asked me to remember:\n" + "\n".join(f"- {describe(f)}" for f in facts) +
                f"\nTo remove one, say for example: forget {'my' if facts[0].label else 'that'} {name}.")

    def _forget(self, what: str, messages: list[AnyMessage], thread: str) -> str:
        fact = self.store.find(what)
        if fact is None:
            labels = ", ".join(f.label for f in self.store.all() if f.label)
            return (f"I have nothing saved about '{what}'." +
                    (f" I remember: {labels}." if labels else ""))
        self.store.forget(fact)
        self.audit.record("memory_forgotten", thread_id=thread, count=1)
        described = describe(fact)
        reply = f"Forgotten: {described[0].lower()}{described[1:]}."
        misspelt = fact.label and normalise(what) not in (normalise(fact.label), normalise(fact.value))
        if misspelt:
            reply += f" {corrected_note(what, fact.label)}"
        earlier = normalise(" ".join(str(m.content) for m in messages[:-1]))
        if normalise(fact.value) in earlier:  # the chat model still reads this conversation
            reply += (" It is still mentioned earlier in this conversation; a new conversation "
                      "won't know it.")
        return reply

    def _forget_all(self, thread: str) -> str:
        """Asks first. LangGraph runs this again from the start after the answer: no model here."""
        facts = self.store.all()
        if not facts:
            return NOTHING_SAVED
        listed = "\n".join(f"- {describe(f)}" for f in facts)
        decision = interrupt({
            "type": "approval",
            "summary": f"Forget everything you asked me to remember:\n{listed}\n"
                       "Your conversations and documents are kept.",
        })
        if not (isinstance(decision, dict) and decision.get("approved")):
            self.audit.record("rejected", thread_id=thread, tool="memory_forget_all")
            return "OK, I kept everything."
        count = self.store.forget_all()
        self.audit.record("memory_forgotten", thread_id=thread, count=count)
        return f"Done. I've forgotten {count} {'entry' if count == 1 else 'entries'}."

    # ---------------------------------------------------------------- old chats
    def _search(self, req: MemoryRequest, messages: list[AnyMessage], thread: str) -> str:
        chats = load_conversations(self.chats_db)
        result = search_conversations([c for c in chats if c.id != thread], req.text, req.when)
        self.audit.record("chat_search", thread_id=thread, found=result.total)
        about = f' about "{req.text}"' if req.text else ""
        when = f" from {req.when}" if req.when else ""
        if not result.found:
            here = search_conversations([c for c in chats if c.id == thread], req.text)
            if req.text and here.found:
                return f"We talked{about} only in this conversation."
            return f"I found no earlier chat{about}{when}."
        return "\n\n".join([self._heading(result, about, when), *self._entries(result)])

    @staticmethod
    def _heading(result: SearchResult, about: str, when: str) -> str:
        shown, n = len(result.found), result.total
        head = f"I found {n} earlier {'chat' if n == 1 else 'chats'}{about}{when}"
        head += f". The newest {shown}:" if n > shown else ":"
        return f"{result.note} {head}" if result.note else head

    @staticmethod
    def _entries(result: SearchResult) -> list[str]:
        out = []
        for k, f in enumerate(result.found, 1):
            lines = [f'{k}. "{f.question}" ({_day(f.conversation.updated)})']
            if f.answer:
                lines.append(f"My answer: {f.answer}")
            lines.append(f"/open {f.conversation.id}")  # a command here, a button on the web page
            out.append("\n".join(lines))
        return out

