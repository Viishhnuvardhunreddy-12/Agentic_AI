"""Clock agent: time and date questions answered from the laptop clock, by code.

    supervisor --(code: time/date question)--> clock --> END
    supervisor --(code: "time and weather in X")--> clock --> research (weather only) --> END

The check runs BEFORE the router model, so these questions are answered instantly and
always correctly. A place the time-zone database doesn't know goes to web research.
"Time and weather" is split by code: the clock answers the time, and `followup` carries the
rest ("What is the weather in X?") to web research.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.security.audit import AuditLog
from app.tools.clock import (NEED_PLACE, SEARCH_NOTE, ClockQuestion, Now, SplitQuestion, answer,
                             asked_to_search, laptop_now, parse_clock_question, split_clock_question)


def last_user_text(state: dict) -> str:
    return next((str(m.content) for m in reversed(state.get("messages", []))
                 if isinstance(m, HumanMessage)), "")


class ClockAgent:
    def __init__(self, audit: AuditLog, now: Now = laptop_now) -> None:
        self.audit = audit
        self.now = now

    def question(self, state: dict) -> ClockQuestion | None:
        return parse_clock_question(last_user_text(state))

    def split(self, state: dict) -> SplitQuestion | None:
        return split_clock_question(last_user_text(state))

    def route(self, state: dict) -> dict | None:
        """A routing decision made by code, or None to let the router model decide."""
        split = self.split(state)
        if split is not None:
            if split.rest:
                return {"intent": "clock", "followup": split.rest,
                        "route_reason": f"code: time from the laptop clock, then research: {split.rest}"}
            return {"intent": "clock", "route_reason": f"code: time question; {split.topic} needs a place"}
        q = self.question(state)
        if q is None:
            return None
        if q.place_unknown:
            return {"intent": "research",
                    "route_reason": f"code: time in '{q.place}', which isn't in the time-zone database"}
        return {"intent": "clock", "route_reason": "code: a time or date question (laptop clock)"}

    def node(self, state: dict, config: RunnableConfig) -> dict[str, Any]:
        split = self.split(state)
        q = split.clock if split else self.question(state)
        if q is None:  # can't happen via route(); answer the date anyway rather than fail
            q = ClockQuestion("en", "time")
        text = answer(q, self.now)
        if split is not None and not split.rest:
            text += NEED_PLACE[q.language].format(topic=split.topic)
        elif q.zones and asked_to_search(last_user_text(state)) and split is None:
            text += SEARCH_NOTE[q.language]  # say why there was no web search
        self.audit.record("clock", thread_id=config.get("configurable", {}).get("thread_id", ""),
                          wants=q.wants, place=q.place, zones=[z for _, z in q.zones],
                          then_research=bool(split and split.rest))
        return {"messages": [AIMessage(text)]}
