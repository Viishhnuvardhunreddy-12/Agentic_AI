"""A reply in the terminal: formulas as signs, headings and key words in bold instead of ## and **."""

from __future__ import annotations

import re

from app.tools.plain_math import PlainMath

_ON, _OFF = "\033[1m", "\033[0m"


class TerminalText:
    """Gets a reply whole or piece by piece; code blocks stay as they are."""

    def __init__(self, bold: bool) -> None:
        self._bold = bold
        self._signs = PlainMath()
        self._code = False

    def _strong(self, text: str) -> str:
        return f"{_ON}{text}{_OFF}" if self._bold else text

    def __call__(self, piece: str) -> str:
        parts = re.split(r"(```)", self._signs(piece))
        for i, part in enumerate(parts):
            if part == "```":
                self._code = not self._code
            elif not self._code:
                part = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*$", lambda m: self._strong(m[1].replace("**", "")), part)
                parts[i] = re.sub(r"\*\*([^*\n]+)\*\*", lambda m: self._strong(m[1]), part)
        return "".join(parts)
