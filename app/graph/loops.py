"""A small model can go round in circles until its output cap. Found with the laptop's own model in
the cloud session (29 Dec 2026): a Telugu letter became the same two words 60 times. Such a text is
stopped while it is written, and never saved or shown."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage

_TAIL = 1500        # characters looked at: a loop goes on until the end
_CHECK_EVERY = 120  # new characters between two looks


class WentInCircles(Exception):
    """The model repeated itself. The message is safe to show the user."""


def goes_in_circles(text: str) -> bool:
    """True when the end of the text repeats itself: the same 1-6 words at least six times in a row, a
    whole sentence three times in a row, or mostly sentences that were already there. Lists and tables may repeat ("Yes", "50")."""
    text = re.sub(r"\$\$.*?(?:\$\$|\Z)|\\begin\{.*?\\end\{\w+\}", " ", text[-_TAIL:], flags=re.S)  # matrices repeat themselves
    if re.search(r"(?m)^\s*(?:[-*•|]|\d+[.)]\s)", text):
        return False
    words = text.split()
    for n in range(1, 7):
        run = 1
        for i in range(n, len(words) - n + 1, n):
            run = run + 1 if words[i:i + n] == words[i - n:i] else 1
            if run >= 6 and len(" ".join(words[i:i + n])) * run >= 24:
                return True
    sentences = [s.strip() for s in re.split(r"[.!?।\n]+", text) if len(s.strip()) > 5]
    if any(a == b == c and len(a) >= 15 for a, b, c in zip(sentences, sentences[1:], sentences[2:])):
        return True  # a whole sentence three times in a row
    return len(sentences) >= 6 and len(set(sentences)) <= 0.4 * len(sentences)


# the default model's Telugu reads like nonsense even when it doesn't loop
CHECK_TELUGU = "Please check the Telugu before you use it: this small model makes many mistakes in Telugu."


def mostly_telugu(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) > 20 and sum("\u0C00" <= c <= "\u0C7F" for c in letters) > 0.4 * len(letters)


def stopped_note(asked: str) -> str:
    return f"(I stopped here because the text kept repeating itself. {what_to_do(asked)})"


def what_to_do(asked: str) -> str:
    """The end of the message to the user."""
    if re.search(r"telugu|తెలుగు|[\u0C00-\u0C7F]", asked, re.I):
        return "This small model can't write longer Telugu texts reliably. English and Hindi work better."
    return "Please ask again, perhaps for a shorter text."


def stream_text(llm: BaseChatModel, messages: Sequence[AnyMessage], also: Callable[[str], bool] | None = None) -> Iterator[Any]:
    """The model's chunks; raises WentInCircles as soon as it repeats itself (Ollama then stops too). `also`: another sign
    that the text went wrong; then the chunks just end."""
    text, checked = "", 0
    with closing(llm.stream(list(messages))) as chunks:
        for chunk in chunks:
            text += str(chunk.content)
            if len(text) - checked >= _CHECK_EVERY:
                checked = len(text)
                if goes_in_circles(text):
                    raise WentInCircles("The text went round in circles.")
                if also is not None and also(text):
                    yield chunk
                    return
            yield chunk
