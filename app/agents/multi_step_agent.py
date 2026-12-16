"""Multi-step agent (Stage 6): "find X on the web and put it in a PDF" in one message.

    multi_step ─> END      (one node; it calls the other agents in order)

1. Plan:     the document agent's parser reads the message (one small structured call).
             - reads a file, or converts an existing file  -> document agent only, no web
             - writes a new document                       -> research, then save the answer
             - adds to an existing document                -> research, then update it
                                                              (after the user approves)
             - no document asked for                       -> research only
             If the parser fails, code looks for a format word (PDF, Word, Excel, ...).
2. Research: the research agent searches, reads pages and answers with numbered sources.
3. Save:     the document agent saves that cited answer as the requested file. If the
             research failed, nothing is saved (no document written from the model's memory).

File and folder management (move, rename, delete, organize) is not part of the assistant
(documents-only, Dec 2026): such a request gets the fixed reply. "...and save it in /reports"
saves the document in its type folder, and the reply says so.
Steps run inside this node with plain code, so the order is decided by code, not the model.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from app.agents.document_agent import DocRequest
from app.graph.routing import file_management_reply
from app.security.audit import AuditLog

if TYPE_CHECKING:
    from app.agents.document_agent import DocumentAgent
    from app.agents.research_agent import ResearchAgent

log = logging.getLogger(__name__)

# format words -> file format, checked in this order ("word document" before "document")
_FORMATS: list[tuple[str, str]] = [
    (r"\bpdf\b", "pdf"),
    (r"\b(excel|xlsx|spreadsheet|sheet)\b", "xlsx"),
    (r"\b(word|docx)\b", "docx"),
    (r"\b(markdown|\.md|md file)\b", "md"),
    (r"\b(text file|txt|\.txt)\b", "txt"),
    (r"\b(document|report file|file)\b", "docx"),
]
_FILE_OPS = re.compile(r"\b(move|rename|trash|delete|organi[sz]e)\b", re.I)


def format_from_words(text: str) -> str | None:
    """The document format named in the user's words, or None."""
    for pattern, fmt in _FORMATS:
        if re.search(pattern, text, re.I):
            return fmt
    return None


class MultiStepAgent:
    def __init__(self, research: "ResearchAgent", document: "DocumentAgent", audit: AuditLog) -> None:
        self.research = research
        self.document = document
        self.audit = audit

    def node(self, state: dict, config: RunnableConfig) -> dict[str, Any]:
        thread = config.get("configurable", {}).get("thread_id", "")
        asked = next((str(m.content) for m in reversed(state["messages"])
                      if isinstance(m, HumanMessage)), "")
        req = self._plan(state, asked)
        steps = self._steps(req, asked)
        self.audit.record("multi_step_plan", thread_id=thread, steps=steps,
                          format=req.format if req else None)
        log.info("multi_step plan: %s", steps)

        if steps == ["files"]:  # moving, renaming, ...: not something this assistant does
            docs = self.document.guard.display(self.document.tools.output_dir)
            return self._reply(file_management_reply(docs))
        if steps == ["document"]:
            return self.document.handle(state, config, req=req)

        # a document gets a fuller, paragraphed overview; a chat answer stays short
        answer, ok = self.research.run(state, config, for_document="document" in steps)
        out: list[AIMessage] = [AIMessage(answer)]
        if "document" in steps:
            if not ok:
                out.append(AIMessage("I didn't save a document because the research didn't work."))
            else:
                assert req is not None
                # "write" makes a new file; "update" adds the answer to an existing one,
                # which then pauses for approval (doc_plan in the result)
                action = "update" if req.action == "update" else "write"
                save = req.model_copy(update={"action": action, "source": "previous_reply",
                                              "path": req.path if action == "update" else ""})
                result = self.document.handle(state, config, req=save, previous_text=answer)
                return {**result, "messages": out + result.get("messages", [])}
        return {"messages": out}

    # ------------------------------------------------------------------ planning
    def _plan(self, state: dict, asked: str) -> DocRequest | None:
        """The document request in the message (one model call), or a guess from format words."""
        try:
            req = self.document.parse_request(state)
        except Exception as exc:  # bad JSON or model down: code decides from the words
            log.warning("Multi-step parse failed (%s); using format words", exc)
            req = None
        if req is not None and req.action in ("write", "update") and req.format == "none":
            fmt = format_from_words(asked)
            req = req.model_copy(update={"format": fmt or "docx"})
        if req is None or req.action == "not_document":
            if _FILE_OPS.search(asked):
                return None  # a file change is part of it: handled by _steps
            fmt = format_from_words(asked)
            if fmt is None:
                return None
            req = DocRequest(action="write", format=fmt, source="previous_reply",
                             path="", title="", filename="")
        return req

    @staticmethod
    def _steps(req: DocRequest | None, asked: str) -> list[str]:
        if req is None:
            return ["files"] if _FILE_OPS.search(asked) else ["research"]
        if req.action == "read" or req.source == "file":
            return ["document"]  # works on an existing file: nothing to look up on the web
        return ["research", "document"]

    @staticmethod
    def _reply(text: str) -> dict[str, Any]:
        return {"messages": [AIMessage(text)]}


__all__ = ["MultiStepAgent", "format_from_words"]
