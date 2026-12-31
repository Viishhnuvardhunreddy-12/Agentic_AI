"""Live replies: show and speak a chat answer sentence by sentence while the model writes it.

Seen on the laptop: a Hindi chat reply took 27 s, and nothing appeared or was said until the
end. With live replies the first sentence appears (and is spoken) after a second or two.

Only the chat answer is live. Research and document answers are not: code checks them first
(dates, numbers, citations, task talk), and a sentence must not be shown before it is checked.

`LiveReply` cuts the model's text into sentences and cleans each one as it completes (no
emojis, no repeated sentences, and whatever `edit` changes or drops); the saved reply is exactly the pieces it passed on, so what
the user saw and heard is what the conversation keeps. `ReplyStream` is the hook between the
chat node and whoever shows the pieces (the CLI now, the web UI in Stage 8). The node runs in
the caller's thread, so Ctrl+C stops the model's HTTP stream directly (Ollama then stops).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from app.graph.layout import open_formula

log = logging.getLogger(__name__)

Listener = Callable[[str], None]

_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
# a sentence ends at . ! ? or the Devanagari danda followed by a space, or at a line break; it is
# complete once the next sentence has started. "3.5" (no space) and "e.g. near" (next word in
# lower case) are not ends. Hindi and Telugu have no capitals, so any other letter counts.
_BOUNDARY = re.compile(r"(?:[.!?।]+[\"')\]]*\s+(?=[^\sa-z])|\n\s*(?=\S))")
_LETTER = re.compile(r"[^\W\d_]")


class ReplyStream:
    """Passes live reply pieces to a listener set by the caller for one turn (or to no one).
    Also passes progress notes ("Searching the web for ...") from the slower agents, so a
    research or document answer doesn't mean a minute with nothing on the screen."""

    def __init__(self) -> None:
        self.listener: Listener | None = None
        self.progress_listener: Listener | None = None

    def emit(self, piece: str) -> None:
        if self.listener is not None and piece:
            self.listener(piece)

    def progress(self, note: str) -> None:
        if self.progress_listener is not None and note:
            self.progress_listener(note)


def tell(progress: Listener | None, note: str) -> None:
    """Send a progress note. A failing listener is logged, never fatal; a BaseException from
    it (the web UI's Stop, Ctrl+C) still ends the turn, between two steps."""
    if progress is None:
        return
    try:
        progress(note)
    except Exception:
        log.warning("Progress listener failed", exc_info=True)


def _clean(piece: str, in_code: bool = False) -> str:
    """Without emojis and extra spaces. Code stays exactly as it was written: a kite of stars came out as one column (31 Dec 2026)."""
    parts = piece.split("```")  # one piece can hold the end of the code and the sentence after it
    return "```".join(part if in_code ^ (i % 2 == 1) else _clean_text(part) for i, part in enumerate(parts))


def _clean_text(text: str) -> str:
    text = _EMOJI.sub("", text)
    text = re.sub(r"(?<=\S) {2,}(?=\S)", " ", text)  # not at the start of a line: lists need it
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text)


# a formula, a table row or a list item may come twice; only a repeated sentence is a loop
_MAY_REPEAT = re.compile(r"[$\\=|`]|^\s*(?:[-*•]|\d+[.)])\s")


def _key(sentence: str) -> str:
    return re.sub(r"\W+", " ", sentence).strip().lower()


class LiveReply:
    """Feed it the model's text as it arrives; it passes on complete, cleaned sentences."""

    def __init__(self, emit: Listener | None = None, edit: Callable[[str], str] | None = None) -> None:
        """`edit` gets each complete sentence before anyone sees it and returns what to pass on
        ("" drops it)."""
        self._emit = emit
        self._edit = edit
        self._buffer = ""
        self._seen: set[str] = set()
        self._code = False  # inside a ``` block
        self.pieces: list[str] = []

    @property
    def text(self) -> str:
        return "".join(self.pieces).strip()

    @property
    def in_code(self) -> bool:
        return self._code

    def _pass_on(self, piece: str) -> None:
        piece = _clean(piece, self._code)
        if self._edit is not None:
            piece = self._edit(piece)
        if not self.pieces:
            piece = piece.lstrip()
        elif self.pieces[-1][-1:].isspace():
            piece = piece.lstrip(" \t")  # a removed emoji left a space at the start
        in_code = self._code or "```" in piece
        self._code ^= piece.count("```") % 2 == 1
        key = _key(piece)
        if key and key in self._seen and len(key) > 12 and not in_code and not _MAY_REPEAT.search(piece):
            return  # a small model can loop and say the same sentence again (mostly in Telugu)
        self._seen.add(key)
        if piece:
            self.pieces.append(piece)
            if self._emit is not None:
                self._emit(piece)

    def add(self, note: str) -> None:
        """A line of the app's own after the model's reply (not edited)."""
        piece = f"\n\n{note}" if self.pieces else note
        self.pieces.append(piece)
        if self._emit is not None:
            self._emit(piece)

    def feed(self, text: str) -> None:
        self._buffer += text
        start = 0
        for m in _BOUNDARY.finditer(self._buffer):
            if not _LETTER.search(self._buffer[start:m.end()]):
                continue  # "1. " or "2." alone is a list number, not a sentence
            if open_formula(self._buffer[start:m.end()]):
                continue  # half a matrix is no use to anyone (seen on the laptop, 30 Dec 2026)
            self._pass_on(self._buffer[start:m.end()])
            start = m.end()
        self._buffer = self._buffer[start:]

    def finish(self, cut_off: bool = False) -> str:
        """Pass on what is left and return the whole reply. A reply cut off at the output cap
        ends with " ..." after its last complete sentence (or after all of it, when the
        complete sentences are less than 30% of the text)."""
        rest = _clean(self._buffer, self._code)
        self._buffer = ""
        if not cut_off:
            if rest.strip():
                self._pass_on(rest.rstrip())
            return self.text
        done = "".join(self.pieces)
        if not done.strip() or len(done) < 0.3 * (len(done) + len(rest)):
            self._pass_on(rest.rstrip() + " ...")
        else:
            self._pass_on("..." if done[-1:].isspace() else " ...")
        return self.text
