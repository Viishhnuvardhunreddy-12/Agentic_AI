"""Clock agent: time and date questions answered from the laptop clock, by code.

    supervisor --(code: time/date question)--> clock --> END

The check runs BEFORE the router model, so these questions are answered instantly and
always correctly. A place the time-zone database doesn't know goes to web research.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.security.audit import AuditLog
from app.tools.clock import (SEARCH_NOTE, ClockQuestion, Now, answer, asked_to_search, laptop_now,
                             parse_clock_question)


def last_user_text(state: dict) -> str:
    return next((str(m.content) for m in reversed(state.get("messages", []))
                 if isinstance(m, HumanMessage)), "")


class ClockAgent:
    def __init__(self, audit: AuditLog, now: Now = laptop_now) -> None:
        self.audit = audit
        self.now = now

    def question(self, state: dict) -> ClockQuestion | None:
        return parse_clock_question(last_user_text(state))

    def route(self, state: dict) -> dict | None:
        """A routing decision made by code, or None to let the router model decide."""
        q = self.question(state)
        if q is None:
            return None
        if q.place_unknown:
            return {"intent": "research",
                    "route_reason": f"code: time in '{q.place}', which isn't in the time-zone database"}
        return {"intent": "clock", "route_reason": "code: a time or date question (laptop clock)"}

    def node(self, state: dict, config: RunnableConfig) -> dict[str, Any]:
        q = self.question(state)
        if q is None:  # can't happen via route(); answer the date anyway rather than fail
            q = ClockQuestion("en", "time")
        text = answer(q, self.now)
        if q.zones and asked_to_search(last_user_text(state)):
            text += SEARCH_NOTE[q.language]  # say why there was no web search
        self.audit.record("clock", thread_id=config.get("configurable", {}).get("thread_id", ""),
                          wants=q.wants, place=q.place, zones=[z for _, z in q.zones])
        return {"messages": [AIMessage(text)]}
