"""Memory agent: saved facts and old chats, by code (no model, no internet).

    supervisor --(code: "remember that ...", "forget ...", "what did we discuss ...")--> memory --> END

    "what is my name": answered by code from the saved facts. When nothing is saved: says so and asks; a fact given in answer to that
    is saved, because the user was asked for it.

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

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.memory.conversations import (Conversation, SearchResult, is_memory_reply, load_conversations, memory_reply,
                                      search_conversations)
from app.memory.memory_requests import (ABOUT_THE_USER, Fact, MemoryRequest, as_a_name, clean_label,
                                        is_secret, only_facts, parse_facts, parse_memory_request,
                                        stated_facts)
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
_WHO_AM_I = re.compile(r"^\s*(?:do\s+you\s+know\s+)?who\s+(?:am\s+i|i\s+am)\s*[?.!]*\s*$", re.I)
_ASKS_FACT = re.compile(r"^\s*(?:(?:(?:(?:do|can|could)\s+)?(?:yo)?u\s+(?:still\s+)?(?:know|remember|tell\s+me)|tell\s+me|pls\s+tell\s+me)\s+)?"
                        r"(?:(?:wh?at(?:['’]?s|\s+is|\s+are|\s+r)?|who(?:['’]?s|\s+is|\s+are)?)\s+)?(?:my|mera|meri)\s+(?P<label>[\w'’ -]{1,50}?)"
                        r"(?:\s+is|\s+(?:kya|kaun)\s+(?:hai|h))?(?:\s+again)?\s*[?.!]*\s*$", re.I)
_A_QUESTION = re.compile(r"\?|\b(?:wh?ats?|whos?|know|remember|tell|kya|kaun)\b", re.I)  # "my name" alone isn't one
_ASKED = re.compile(r"^I don't have your (?P<label>.+) saved\.")
# a one-word answer to "who is my manager?" is a name, unless it is one of these
_NOT_AN_ANSWER = frozenset("yes no nah nope ok okay nothing none cancel stop skip later why what how who when where "
                           "hi hello hey thanks help clear reset joke weather time date news new quit exit".split())


def tell_fact(fact: Fact, question: str) -> str:
    """"Your name is Viishhnu." Said by code: the 4B model answered "My name is Viishhnu"."""
    hinglish = re.match(r"\s*(?:mera|meri)\b", question, re.I)
    if hinglish:
        yours = "Aapki" if hinglish.group().strip().lower() == "meri" else "Aapka"
        return f"{yours} {'naam' if fact.label == 'name' else fact.label} {fact.value} hai."
    several = fact.label.endswith("s") and not fact.label.endswith("ss")  # "working hours"
    return f"Your {fact.label} {'are' if several else 'is'} {fact.value}."


def not_saved(label: str) -> str:
    example = "my name is Ravi" if label.endswith("name") else f"my {label} is ..."
    return (f"I don't have your {label} saved. Tell me here, for example: {example}. I'll keep it for new "
            "chats too.")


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
        request = self._request(state)
        if request is None:
            return None
        return {"intent": "memory", "route_reason": f"code: memory request ({request.action})"}

    def _request(self, state: dict) -> MemoryRequest | None:
        """What the newest message asks of the memory, also from what was said before it."""
        texts = _user_texts(state) or [""]
        text = texts[-1]
        request = parse_memory_request(text)
        if request is not None and request.action == "update":
            # "change my name to X" may be about an email: only an entry that exists is changed
            return request if any(normalise(f.label) in self._saved() for f in request.facts) else None
        if request is not None:
            return request
        answer = self._answers_my_question(state.get("messages", []), text)
        if answer:
            return MemoryRequest("save", answer)
        label = self._asked_label(text)
        if not label:
            return None
        known = self._said_here(texts[:-1]).get(label) or self._saved().get(label)
        if known is not None:
            return MemoryRequest("fact", (known,))
        # "what is my name" is about a saved fact, "what is my horoscope" is not
        return MemoryRequest("not_saved", text=label) if label in ABOUT_THE_USER else None

    def _said_here(self, texts: list[str]) -> dict[str, Fact]:
        """What the user told in this chat without saving it; what was said last counts. An entry
        saved or forgotten later in the chat is left to the store."""
        said: dict[str, Fact] = {}
        for text in texts:
            request = parse_memory_request(text)
            if request is None or request.action == "update":
                facts = request.facts if request else stated_facts(text)
                said |= {normalise(f.label): f for f in facts if normalise(f.label) in ABOUT_THE_USER}
            elif request.action == "forget_all":
                said.clear()
            for label in [request.text, *(f.label for f in request.facts)] if request else []:
                if request.action != "update" or normalise(label) in self._saved():
                    said.pop(normalise(label), None)
        return said

    @staticmethod
    def _asked_label(text: str) -> str:
        """"what is my manager's name" -> "manager"; "" for other messages."""
        if _WHO_AM_I.match(text):
            return "name"
        m = _ASKS_FACT.match(text) if _A_QUESTION.search(text) else None
        return normalise(clean_label(m.group("label"))) if m else ""

    def _saved(self) -> dict[str, Fact]:
        try:
            return {normalise(f.label): f for f in self.store.all() if f.label}
        except sqlite3.Error:
            return {}

    @staticmethod
    def _answers_my_question(messages: list[AnyMessage], text: str) -> tuple[Fact, ...]:
        """Facts given right after "I don't have your name saved. Tell me here ..."."""
        before = messages[-2] if len(messages) > 1 else None
        asked = _ASKED.match(str(before.content)) if isinstance(before, AIMessage) and is_memory_reply(before) else None
        if not asked:
            return ()
        if only_facts(text):
            return tuple(stated_facts(text))
        word = text.strip(" .!")
        if re.fullmatch(r"[^\W\d_]{2,30}", word) and word.lower() not in _NOT_AN_ANSWER:
            return (Fact(asked.group("label"), as_a_name(word)),)
        return ()

    # ---------------------------------------------------------------- the node
    def node(self, state: dict, config: RunnableConfig) -> dict[str, Any]:
        thread = config.get("configurable", {}).get("thread_id", "")
        texts = _user_texts(state)
        request = self._request(state) or MemoryRequest("list")
        try:
            text = self._answer(request, state["messages"], texts, thread)
        except sqlite3.Error as exc:
            log.error("Memory file failed: %s", exc)
            text = f"I couldn't use my memory file ({self.store.path.name}): {exc}."
        return {"messages": [memory_reply(text)]}

    def _answer(self, req: MemoryRequest, messages: list[AnyMessage], texts: list[str], thread: str) -> str:
        if req.action == "fact":
            return tell_fact(req.facts[0], texts[-1])
        if req.action == "not_saved":
            return not_saved(req.text)
        if req.action in ("save", "update"):
            return self._save(list(req.facts), texts[-1], thread)
        if req.action == "save_previous":
            before = texts[-2] if len(texts) > 1 else ""  # the user's message, never the assistant's
            asked = parse_memory_request(before)  # "set my name as X" has its facts already
            return self._save(list(asked.facts) if asked and asked.facts else parse_facts(before), before, thread)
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
            # this chat without the question itself, which names the topic too (the saved copy may
            # or may not have it already: it is written while this runs)
            now = datetime.now().astimezone()
            here = search_conversations([Conversation(thread, list(messages[:-1]), now, now)], req.text)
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

