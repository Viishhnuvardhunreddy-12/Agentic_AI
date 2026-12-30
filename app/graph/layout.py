"""How answers are laid out: one text for all prompts, and formulas written in one way.

A reply keeps its structure (Markdown, formulas in LaTeX). Each place shows it in its own way: the web page
typesets it, the terminal, the voice and the documents turn formulas into signs (app/tools/plain_math.py).
"""

from __future__ import annotations

import re

from app.tools.plain_math import BLOCK, INLINE, has_latex, is_formula, plain_line

MATHS_LAYOUT = (
    "Write every formula in LaTeX: $x^2$ inside a sentence, and a calculation on its own line between $$ and $$. Solve step by "
    "step: a heading for each step (## Step 1: Name of the step), one sentence that says why, then the calculation. Only "
    "after such steps, end with **Answer:** and the complete result: every value with its name, for example **Answer:** $x = 3$ or $x = 0.5$.")
SHORT_OR_LONG = (
    "Layout: a question for a fact (a number, a date, a name, a yes or no) and small talk get one or two plain sentences and "
    "nothing more: no heading, no list. A longer answer (to explain, solve, plan or list something) is written in Markdown "
    "and easy to scan: first one sentence with the answer or what it is about, then short sections with ## headings, numbered "
    "steps for things done in order, - bullet points for lists, a ``` code block for code, and **bold** for a few key words "
    "only. A comparison is one Markdown table with a column for each thing and a row for each point, and below it one "
    "sentence that says when to choose which. Paragraphs have at most three sentences. No emojis.")
LAYOUT = (
    SHORT_OR_LONG + " Maths: " + MATHS_LAYOUT + " An email, letter or message is plain text without headings or bold.")

_ENVIRONMENT = re.compile(r"\\begin\{(\w+\*?)\}.*?\\end\{\1\}", re.S)
_HELD = 2500  # characters after which an unfinished formula is shown anyway


def open_formula(text: str) -> bool:
    """True when a formula has begun and not ended: it is shown when it is complete."""
    if len(text) > _HELD:
        return False
    text = re.sub(r"`[^`\n]*`", "", text)
    return (text.count("$$") % 2 == 1 or text.count("\\[") > text.count("\\]")
            or len(re.findall(r"\\begin\{", text)) > len(re.findall(r"\\end\{", text)))


class TidyMath:
    """Formulas in one way: $...$ in a sentence, $$...$$ on their own. LaTeX outside a formula becomes signs. Gets an
    answer piece by piece; code stays, and so does everything when the user asked for LaTeX."""

    def __init__(self, asked: str = "") -> None:
        self._off = bool(re.search(r"\b(?:la)?tex\b", asked, re.I))
        self._code = False

    def __call__(self, piece: str) -> str:
        if self._off or not re.search(r"[\\$]", piece) and "```" not in piece:
            return piece
        parts = re.split(r"(```|`[^`\n]+`)", piece)
        for i, part in enumerate(parts):
            if part == "```":
                self._code = not self._code
            elif i % 2 == 0 and not self._code:
                parts[i] = self._tidy(part)
        return "".join(parts)

    @staticmethod
    def _tidy(text: str) -> str:
        formulas: list[str] = []

        def keep(formula: str) -> str:
            formulas.append(formula)
            return f"\uE010{len(formulas) - 1}\uE011"

        def block(m: re.Match) -> str:
            if m[3] is not None:
                return keep(f"${m[3]}$")
            return keep(m[0] if m[1] is not None else f"$${m[2]}$$")

        text = BLOCK.sub(block, text)
        text = INLINE.sub(lambda m: keep(f"${m[1].strip()}$") if is_formula(m[1]) else m[0], text)
        text = _ENVIRONMENT.sub(lambda m: keep(f"$${m[0]}$$"), text)
        if has_latex(text):
            text = "\n".join(plain_line(line) for line in text.split("\n"))
        return re.sub("\uE010(\\d+)\uE011", lambda m: formulas[int(m[1])], text)
