"""Spelling tolerance for names (no model, no new package): "downloadds" -> Downloads,
"documnets" -> Documents, "firefx" -> firefox, "mark" -> Marks, "hyderbad" -> Hyderabad.

Seen on the laptop: "open downloadds folder" -> "I can't find downloadds". The model copes with
misspelt ordinary words itself; what fails is a misspelt NAME (a folder, file, app, column or
place) reaching code that looks it up exactly. So wherever code looks a name up and finds
nothing, it asks `best_match` for the one existing name that is clearly closest, and the reply or
the approval says which name it used, so the user can see the correction.

Python's own difflib is enough for this: the lists are short (folder names, columns, apps) or
searched once (file names, at most 20,000). A dictionary spell checker wouldn't help, because
these names (gd.pdf, Aarav, gen_ai) are not dictionary words.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable

_SEP = re.compile(r"[\s_\-.]+")


def normalise(name: str) -> str:
    """Lower case, with spaces, underscores, dashes and dots counted as one separator."""
    return _SEP.sub(" ", name.strip().lower()).strip()


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, normalise(a), normalise(b)).ratio()


def best_match(word: str, choices: Iterable[str], *, cutoff: float = 0.8,
               margin: float = 0.05, min_length: int = 4) -> str | None:
    """The ONE choice closest to `word`, or None when nothing is close enough, when two choices
    are about equally close (then guessing could pick the wrong file), or when the word is too
    short to judge. An exact match (ignoring case and separators) always wins."""
    key = normalise(word)
    if not key:
        return None
    unique = list(dict.fromkeys(c for c in choices if c))
    for c in unique:
        if normalise(c) == key:
            return c
    if len(key) < min_length:
        return None
    matcher = difflib.SequenceMatcher()
    matcher.set_seq2(key)  # difflib caches facts about the second sequence: set it once
    floor = cutoff - margin
    scored = []
    digitless = re.sub(r"\d+", "#", key)
    for c in unique:
        if re.sub(r"\d+", "#", normalise(c)) == digitless:
            continue  # report1 vs report2, chapter_3 vs chapter_4: different things, not a typo
        matcher.set_seq1(normalise(c))
        # cheap upper bounds first, so long file lists stay fast
        if matcher.real_quick_ratio() >= floor and matcher.quick_ratio() >= floor:
            r = matcher.ratio()
            if r >= floor:
                scored.append((r, c))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < cutoff:
        return None
    if len(scored) > 1 and scored[1][0] > scored[0][0] - margin and normalise(scored[1][1]) != normalise(scored[0][1]):
        return None  # two names about equally close: don't guess
    return scored[0][1]


def corrected_note(written: str, used: str) -> str:
    return f"I took '{written}' to mean '{used}'."
