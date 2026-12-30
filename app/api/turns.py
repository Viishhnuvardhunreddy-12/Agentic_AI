"""One assistant turn for the web UI, as a stream of events (Stage 8).

The same graph as the terminal chat: same router, agents, checks and approvals. The turn runs
in a worker thread; its events go to the browser as Server-Sent Events:

    {"type": "route", "intent": ..., "reason": ...}    which agent handles it
    {"type": "part", "text": ...}                       a sentence of a live chat answer
    {"type": "progress", "text": ...}                   what a slow step is doing ("Searching ...")
    {"type": "reply", "text": ...}                      a whole reply (research, documents...); about a
                                                        picture also "picture" and "picture_text"
    {"type": "approval", "summary": ...}                a plan waits for Approve / Decline
    {"type": "stopped"} / {"type": "error", "text": ...}
    {"type": "done", "seconds": ..., "steps": ...}

Only one turn runs at a time (one model on a 4 GB GPU). The Stop button ends a live chat answer
at its next sentence: the model's HTTP stream is closed, so Ollama stops writing too. A research
or document turn stops at its next progress note (between two steps, not inside a model call).
Each reply is sent as soon as its step is done (the clock's time before the weather search).
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.types import Command

from app.graph.live_reply import ReplyStream
from app.main import new_replies, new_reply_messages, run_graph
from app.timing import describe_steps, take_steps
from app.tools.pictures import picture_message, picture_of, text_of
from app.tools.plain_math import plain_math

log = logging.getLogger(__name__)

Event = dict[str, Any]


def plain_fields(text: str) -> dict[str, str]:
    """The reply with formulas as signs, for the Copy button; only when it differs."""
    plain = plain_math(text)
    return {} if plain == text else {"plain": plain}


def picture_fields(message: AnyMessage) -> dict[str, str]:
    """What the page shows with an answer about a picture: its name and the text read in it."""
    return ({"picture": picture_of(message)} if picture_of(message) else {}) | (
        {"picture_text": text_of(message)} if text_of(message) else {})


class AnswerStopped(BaseException):
    """Raised in the chat node when the user presses Stop. A BaseException, like Ctrl+C, so the
    node's own error handling doesn't turn it into a reply."""


class Busy(Exception):
    """Another turn is still running."""


class TurnRunner:
    def __init__(self, graph: Any, reply_stream: ReplyStream) -> None:
        self.graph = graph
        self.reply_stream = reply_stream
        self._lock = threading.Lock()
        self._stop = threading.Event()

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def stop(self) -> None:
        self._stop.set()

    @contextmanager
    def idle(self) -> Iterator[None]:
        """No turn runs inside this block (deleting a conversation: a running turn would write
        it back). Raises Busy while one is running."""
        if not self._lock.acquire(blocking=False):
            raise Busy("The assistant is still working on the last message.")
        try:
            yield
        finally:
            self._lock.release()

    def send(self, thread_id: str, text: str, picture: str = "") -> Iterator[Event]:
        """`picture`: the name of a picture kept in the PictureStore."""
        return self._start(thread_id, {"messages": [picture_message(text, picture) if picture else HumanMessage(text)]})

    def answer_approval(self, thread_id: str, approved: bool) -> Iterator[Event]:
        return self._start(thread_id, Command(resume={"approved": approved}))

    def _start(self, thread_id: str, payload: Any) -> Iterator[Event]:
        if not self._lock.acquire(blocking=False):
            raise Busy("The assistant is still working on the last message.")
        self._stop.clear()
        events: queue.Queue[Event | None] = queue.Queue()
        worker = threading.Thread(target=self._run, args=(thread_id, payload, events.put),
                                  name="turn", daemon=True)
        worker.start()
        return _drain(events)

    def _run(self, thread_id: str, payload: Any, emit: Callable[[Event | None], None]) -> None:
        config = {"configurable": {"thread_id": thread_id}}
        parts: list[str] = []

        def on_piece(piece: str) -> None:
            if self._stop.is_set():
                raise AnswerStopped()
            parts.append(piece)
            emit({"type": "part", "text": piece})

        def on_progress(note: str) -> None:
            if self._stop.is_set():
                raise AnswerStopped()
            emit({"type": "progress", "text": note})

        sent = 0  # replies of this turn already sent

        def send_new(state: dict) -> None:
            nonlocal sent
            streamed = "".join(parts).strip()
            for message in new_reply_messages(state)[already + sent:]:
                reply = str(message.content)
                sent += 1
                if streamed and reply == streamed:
                    streamed = ""  # the browser already has it, piece by piece
                    parts.clear()
                    emit({"type": "reply_end", **plain_fields(reply), **picture_fields(message)})
                    continue
                emit({"type": "reply", "text": reply, **plain_fields(reply), **picture_fields(message)})

        take_steps()
        started = time.monotonic()
        self.reply_stream.listener = on_piece
        self.reply_stream.progress_listener = on_progress
        try:
            # after an approval, the replies from before the pause are already on the page
            # (seen on the laptop: the research answer and "Saved ..." appeared twice)
            already = 0
            if isinstance(payload, Command):
                snapshot = self.graph.get_state(config)
                already = len(new_replies(snapshot.values)) if snapshot else 0
            result = run_graph(self.graph, payload, config,
                               lambda intent, reason: emit({"type": "route", "intent": intent,
                                                            "reason": reason}),
                               on_state=send_new)
            send_new(result)
            if result.get("__interrupt__"):
                value = result["__interrupt__"][0].value
                emit({"type": "approval", "summary": str(value.get("summary", ""))})
        except AnswerStopped:
            emit({"type": "stopped"})
        except Exception as exc:  # the page must always get an answer
            log.exception("Web turn failed")
            emit({"type": "error", "text": f"Something went wrong: {exc}"})
        finally:
            self.reply_stream.listener = None
            self.reply_stream.progress_listener = None
            emit({"type": "done", "seconds": round(time.monotonic() - started, 1),
                  "steps": describe_steps(take_steps())})
            emit(None)
            self._lock.release()


def _drain(events: queue.Queue[Event | None]) -> Iterator[Event]:
    while True:
        event = events.get()
        if event is None:
            return
        yield event


def sse(events: Iterator[Event]) -> Iterator[str]:
    """Server-Sent Events framing."""
    for event in events:
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
