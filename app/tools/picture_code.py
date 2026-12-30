""""Give me the python code to draw this": is code wanted, what was read in the parts of the picture, and does the
code hold it all? Nothing here runs the code: the assistant only writes it, the user runs it.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Sequence

from app.tools.plain_math import plain_math

_LANGUAGE = (r"(?:python|matplotlib|numpy|plotly|html|css|java\s?script|js|java|type\s?script|react|c\+\+|c#|sql|matlab|php|bash|kotlin|swift|"
             r"golang|rust)")
_CODE = r"(?:" + _LANGUAGE + r"|(?<!bar )(?<!pin )(?<!zip )(?<!qr )(?<!area )(?<!coupon )(?<!promo )(?<!postal )(?<!ifsc )(?:code|script|program))"
_WANTED = re.compile(
    r"\b(?:give|write|make|create|generate|build|convert|turn|translate|draw|plot|render|reproduce|recreate|need|want|provide|send|show\s+me|get)\b.*?"
    r"\b" + _CODE + r"(?!\w)|"
    r"^\W*(?:the\s+)?" + _LANGUAGE + r"\s+(?:code|script|program)\b|"
    r"\b" + _CODE + r"\s+(?:likho|likh\s*do|bana\s*do|banao|do|dedo|rayi|ivvu)\b", re.I | re.S)
_ABOUT_CODE = re.compile(r"^\W*(?:what|which|why|who|where|when|how\s+(?!can\s+i\s+draw)|does|do|is|are|explain|describe|summari[sz]e)\b|"
                         r"\b(?:summary|explanation|meaning|output)\s+of\b", re.I)
_DOCUMENT = re.compile(r"\b(?:pdf|word\s+(?:file|document)|docx|excel|xlsx|spreadsheet)\b", re.I)


def asks_for_code(text: str) -> bool:
    """True when the user wants a program made from the picture, not something about a program in it."""
    return bool(_WANTED.search(text)) and not _ABOUT_CODE.search(text) and not _DOCUMENT.search(text)


_CHANGE = re.compile(r"^\W*(?:(?:please|pls|now|ok(?:ay)?|then|and|also|can|could|you)\s+)*(?:make|change|add|remove|delete|use|fix|correct|repair|draw|put|"
                     r"increase|decrease|rename|replace|set|show|hide|label|colou?r|move|shorten|continue)\b|"
                     r"\b(?:error|traceback|exception|doesn'?t\s+(?:work|run)|not\s+(?:working|running))\b", re.I)


def changes_code(text: str) -> bool:
    """"Make the lines thicker", "fix it", "I get an error": right after an answer with code."""
    return bool(_CHANGE.search(text)) and not _DOCUMENT.search(text)


_REFUSES = re.compile(
    r"\bI\s*(?:cannot|can\s*not|can['’]t|am\s+(?:unable|not\s+able)|['’]m\s+(?:unable|not\s+able)|do\s+not\s+have\s+the|don['’]t\s+have\s+the)\b"
    r".{0,60}?\b(?:provide|write|create|generate|translate|make|draw|produce|give|help|fulfil+|reproduce|capabilit\w+|ability)\b|"
    r"\bI\s+can\s+only\s+answer\s+questions\b", re.I | re.S)


def refuses(answer: str) -> bool:
    """A small model that says it can't, although it can (seen on the laptop, 30 Dec 2026)."""
    return bool(_REFUSES.search(answer[:400]))


# ---------------------------------------------------------------- what was read in the parts
_POINT = re.compile(r"\(\s*[-−+]?\d+(?:\.\d+)?\s*,\s*[-−+]?\d+(?:\.\d+)?\s*\)")


def _bare(formula: str) -> str:
    """For comparing: without signs that only lay out, x^2 = x**2 = x²; numbers with at most four places."""
    text = plain_math(formula).lower().replace("−", "-").replace("²", "2").replace("³", "3")
    text = re.sub(r"\d+\.\d+", lambda m: f"{float(m[0]):.4f}".rstrip("0").rstrip("."), text)
    return re.sub(r"[\s$^*{}\\·×_]|\\left|\\right", "", text)


def _is_whole(line: str) -> bool:
    """A complete equation or a point, not half of one from the edge of a part."""
    bare = _bare(line)
    left, equals, right = bare.partition("=")
    if equals:
        return bool(left and right) and left[0] not in "+)/" and right[-1] not in "+-(/="
    return bool(re.fullmatch(_POINT, bare))


def whole_numbers(copy: str, read: str) -> str:
    """0.7071 where the text reader found 0.70711: the model sometimes leaves out the last digits."""
    there = set(re.findall(r"\d+\.\d+", read))

    def complete(m: re.Match) -> str:
        longer = {n for n in there if n.startswith(m[0]) and 0 < len(n) - len(m[0]) <= 2}
        return longer.pop() if len(longer) == 1 and len(m[0].split(".")[1]) >= 3 else m[0]
    return re.sub(r"\d+\.\d+", complete, copy)


def merge_copies(copies: Sequence[str], colours: Sequence[Sequence[str]], read: str = "") -> str:
    """One text from the copies of the parts: each line once. For a graph only whole formulas and points, with the
    measured colour in brackets where a part has as many colours as formulas. Such a list is complete: what the
    model says about the other parts only counts when a second part or the text reader (`read`) has it too, because it
    invents formulas for curves (30 Dec 2026)."""
    parts = [[line.strip().removeprefix("- ").strip() for line in copy.splitlines() if line.strip()] for copy in copies]
    whole = [[line for line in lines if _is_whole(line)] for lines in parts]
    if sum(map(len, whole)) < 3:
        seen: set[str] = set()
        return "\n".join(line for lines in parts for line in lines if not (line.lower() in seen or seen.add(line.lower())))
    known = [_bare(line) for lines in whole for line in lines]
    measured = [bool(lines) and len(found) == len(lines) for lines, found in zip(whole, colours)]
    seen_in = Counter(bare for lines in whole for bare in {_bare(line) for line in lines})
    reader = _bare(read)
    merged, there = [], set()
    for lines, found, is_list in zip(whole, colours, measured):
        names = list(found) if is_list else [""] * len(lines)
        for line, colour in zip(lines, names):
            bare = _bare(line)
            half = "=" in bare and any(k != bare and k.endswith(bare) and k[-len(bare) - 1] in "+-0123456789xyz)" for k in known)
            witness = is_list or not any(measured) or seen_in[bare] > 1 or bare in reader
            if bare not in there and not half and witness:
                there.add(bare)
                merged.append(f"{line} ({colour})" if colour else line)
    return "\n".join(merged)


# ---------------------------------------------------------------- does the code hold it all?
_BLOCK = re.compile(r"```[ \t]*([\w+#-]*)[^\n]*\n(.*?)(?:```|\Z)", re.S)


def syntax_error(reply: str) -> str:
    """What is wrong with the Python code in a reply, "" when it reads well. The code is only read, never run."""
    for language, code in _BLOCK.findall(reply):
        if language.lower() in ("python", "py", "python3"):
            try:
                ast.parse(code)
            except (SyntaxError, ValueError) as exc:
                return f"line {getattr(exc, 'lineno', None) or '?'}: {getattr(exc, 'msg', None) or exc}"
    return ""


def code_notes(reply: str, page: str) -> list[str]:
    """What the user should know before running it."""
    blocks = [(language.lower(), code) for language, code in _BLOCK.findall(reply)]
    if not blocks:
        return []
    notes = []
    if wrong := syntax_error(reply):
        notes.append(f"(This program has a mistake in {wrong}. Say: fix it.)")
    code = _bare_code(" ".join(c for _, c in blocks))
    lost = []
    for line in page.splitlines():
        formula = re.sub(r"\s*\([a-z]+\)\s*$", "", line.strip())
        if _is_whole(formula) and "=" in formula:
            left, _, right = _bare(formula).partition("=")
            if max(left, right, key=len) not in code:
                lost.append(plain_math(formula))
    if lost:
        notes.append(f"(I can't find this in the program: {'; '.join(lost)}. Say: add {lost[0]})")
    return notes


def _bare_code(code: str) -> str:
    return re.sub(r"[\s$^*{}\\]", "", code.lower().replace("²", "2").replace("³", "3"))
