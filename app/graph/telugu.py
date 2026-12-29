"""A second local model that writes Telugu.

The default qwen3:4b-instruct can't: letters became nonsense or the same two words until the cap
(laptop and cloud, 29 Dec 2026). Gemma 4 E2B (Apache-2.0, `gemma4:e2b-it-qat`, a 4.3 GB download)
writes natural Telugu at about the same speed. It is used only when Telugu is wanted: everything
else, and all routing, stays with the first model. Ollama keeps one model in memory, so a switch
costs a few seconds.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from app.graph.loops import CHECK_TELUGU, WentInCircles, mostly_telugu
from app.graph.search_need import is_rewording
from app.tools.weekdays import DAYS, TELUGU_DAYS

log = logging.getLogger(__name__)

_LANGUAGE = r"(telugu|hindi|english)"
# "in Telugu", "to English", "telugu lo", "hindi me"; the last one in the message counts
_TARGET = re.compile(rf"\b(?:in|into|to)\s+(?:simple\s+|proper\s+|pure\s+|good\s+)?{_LANGUAGE}\b|"
                     rf"\b{_LANGUAGE}\s+(?:lo|loki|me|mein|mai|mei|main)\b|"
                     r"(తెలుగు)\s*లో|(ఇంగ్లీష్|ఇంగ్లీషు|హిందీ)\s*లో", re.I)
_TELUGU_TEXT = re.compile(r"\btelugu\s+(?:letter|e-?mail|mail|message|poem|story|reply|translation|version|text|note|wish|"
                          r"wishes|caption|song|speech|essay|application)s?\b", re.I)
_ASKED = re.compile(r"</(?:document|source|sheet)>.*?\n\s*(Question|Request): (.*?)(?:\n\s*\n|\Z)", re.S)


def _question(text: str) -> tuple[str, str]:
    """(what the user asked, the Telugu document it is about). A prompt can carry a file or web
    pages: only the question decides, but a rewritten Telugu document stays Telugu."""
    found = _ASKED.findall(text)
    if not found:
        return text, ""
    kind, asked = found[-1]
    document = text.partition("</document>")[0].partition("<document>")[2] if kind == "Request" else ""
    return asked, document if mostly_telugu(document) else ""


def wants_telugu(messages: Sequence[AnyMessage]) -> bool:
    """True when the answer to the newest message should be in Telugu."""
    last = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage)), None)
    if last is None:
        return False
    asked, document = _question(str(messages[last].content))
    targets = [next(filter(None, groups)).lower() for groups in _TARGET.findall(asked)]
    if targets:
        return targets[-1] in ("telugu", "తెలుగు")
    if document or _TELUGU_TEXT.search(asked) or _in_telugu_script(asked):
        return True
    before = next((str(m.content) for m in reversed(messages[:last]) if isinstance(m, AIMessage)), "")
    return is_rewording(asked) and mostly_telugu(before)


def _in_telugu_script(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 3 and sum("\u0C00" <= c <= "\u0C7F" for c in letters) > 0.5 * len(letters)


# the real Gemma 4 wrote "Dear [Manager's Name]" and "Thank you" around a Telugu text, and
# "Saturday" for "Sunday" (weekdays.py checks the day again)
TELUGU_PROMPT = ("Write the whole answer in Telugu, in Telugu script: also the subject, the greeting, the closing and "
                 "the [placeholders]. Use simple everyday Telugu. Start with the answer itself: don't repeat the "
                 "request and don't add a heading like Question or Answer. Keep names, dates and days exactly as the user gave "
                 "them: " + ", ".join(f"{en} = {te}" for en, te in zip(DAYS, TELUGU_DAYS)) + ".")


def in_telugu(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """The prompt for the second model: the usual one plus the language."""
    first, *rest = messages
    if isinstance(first, SystemMessage):
        return [SystemMessage(f"{first.content}\n{TELUGU_PROMPT}"), *rest]
    return [SystemMessage(TELUGU_PROMPT), *messages]


class SecondModel:
    """The Telugu model, if the user has pulled it. `installed` gives Ollama's model names; it is
    asked again until the model is there, so a pull works without a restart."""

    def __init__(self, name: str, installed: Callable[[], set[str]], make: Callable[..., BaseChatModel]) -> None:
        self.name = name.strip()
        self._installed = installed
        self._make = make
        self._ready = False

    def ready(self) -> bool:
        if self.name and not self._ready:
            try:
                names = self._installed()
            except Exception as exc:  # Ollama down: the first model will report it
                log.warning("Can't list the models: %s", exc)
                return False
            self._ready = self.name in names or f"{self.name}:latest" in names
        return self._ready

    def model(self, max_tokens: int | None = None) -> BaseChatModel:
        return self._make(model=self.name, max_tokens=max_tokens)

    def note(self) -> str:
        """Below a Telugu text by the first model; "" when the second one can write it."""
        if self.ready():
            return ""
        return CHECK_TELUGU + (f" For good Telugu, run: ollama pull {self.name}" if self.name else "")


def by_language(first: Callable, second: Callable, telugu: SecondModel) -> Callable:
    """A model call that goes to `second` when Telugu is wanted (and to `first` if that fails)."""
    def call(messages: Sequence[AnyMessage]) -> str:
        if wants_telugu(messages) and telugu.ready():
            try:
                return second(in_telugu(messages))
            except WentInCircles:
                raise
            except Exception as exc:
                log.warning("The Telugu model failed (%s); using the first model", exc)
        return first(messages)

    return call
