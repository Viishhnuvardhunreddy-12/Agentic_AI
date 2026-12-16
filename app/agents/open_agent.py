"""Open agent: "open my Downloads folder", "open that PDF", "open Firefox", "open youtube.com".

    supervisor --(code: the whole message asks to open one thing)--> open --> END

Like the clock, code decides BEFORE the router model, and no model is involved at all: the
target comes from the user's own words, and app.tools.opener checks it (allowed folders only,
viewable file types only, apps from a fixed list, no shell). Opening changes nothing, so it
needs no approval; it is audit-logged as "open".
"""

from __future__ import annotations

from typing import Any

import re

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.agents.clock_agent import last_user_text
from app.agents.document_agent import last_saved_document
from app.security.audit import AuditLog
from app.security.permissions import PermissionDenied
from app.tools.opener import OpenError, Opener, OpenRequest, describe, named_target, parse_open_request


class OpenAgent:
    def __init__(self, opener: Opener, audit: AuditLog) -> None:
        self.opener = opener
        self.audit = audit

    def request(self, state: dict) -> OpenRequest | None:
        req = parse_open_request(last_user_text(state)) or self._follow_up(state)
        return req if req is not None and self.opener.handles(req) else None

    @staticmethod
    def _follow_up(state: dict) -> OpenRequest | None:
        """Just a name after an open that didn't work ("open downloadds folder" -> "I can't
        find ..." -> "Downloads"): open that name. Seen on the laptop: the bare name went to the
        file agent, which can't open anything."""
        msgs = [m for m in state.get("messages", []) if isinstance(m, (HumanMessage, AIMessage))]
        if len(msgs) < 3 or not isinstance(msgs[-1], HumanMessage) or not isinstance(msgs[-2], AIMessage):
            return None
        text = str(msgs[-1].content).strip().strip(".!")
        before = msgs[-3]
        if (not isinstance(before, HumanMessage) or str(msgs[-2].content).startswith("Opened")
                or parse_open_request(str(before.content)) is None):
            return None
        if not text or "?" in text or len(text) > 60 or len(text.split()) > 5:
            return None
        text = re.sub(r"^(?:i\s+mean|i\s+meant|it'?s|its|the|my|no,?)\s+", "", text, flags=re.I).strip()
        return OpenRequest(named_target(text), text) if text else None

    def route(self, state: dict) -> dict | None:
        """A routing decision made by code, or None to let the router model decide."""
        req = self.request(state)
        if req is None:
            return None
        return {"intent": "open", "route_reason": f"code: open '{req.target}'"}

    def node(self, state: dict, config: RunnableConfig) -> dict[str, Any]:
        thread = config.get("configurable", {}).get("thread_id", "")
        req = self.request(state)
        if req is None:  # can't happen via route()
            return {"messages": [AIMessage("What should I open?")]}
        previous = last_saved_document(state.get("messages", []))
        try:
            opened = self.opener.open(req, previous)
        except (OpenError, PermissionDenied) as exc:
            self.audit.record("open", thread_id=thread, target=req.target, ok=False, error=str(exc))
            return {"messages": [AIMessage(str(exc))]}
        except OSError as exc:  # the program couldn't be started
            self.audit.record("open", thread_id=thread, target=req.target, ok=False, error=str(exc))
            return {"messages": [AIMessage(f"Opening it didn't work: {exc}")]}
        self.audit.record("open", thread_id=thread, target=req.target, ok=True, opened=opened.what,
                          kind=opened.kind)
        return {"messages": [AIMessage(describe(opened))]}
