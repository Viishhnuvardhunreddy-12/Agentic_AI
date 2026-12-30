""""Give me the python code to draw this": is code wanted, what was read in the parts of the picture, and does the
code hold it all? Nothing here runs the code: the assistant only writes it, the user runs it.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Sequence

from app.tools.fuzzy import best_match
from app.tools.graph_program import Item, Look, read_item
from app.tools.plain_math import plain_math

_LANGUAGE = (r"(?:python|matplotlib|numpy|plotly|html|css|java\s?script|js|java|type\s?script|react|c\+\+|cpp|c#|sql|matlab|php|bash|kotlin|swift|"
             r"golang|rust|c(?=\s+(?:code|program|language|script)))")
_CODE = r"(?:" + _LANGUAGE + r"|(?<!bar )(?<!pin )(?<!zip )(?<!qr )(?<!area )(?<!coupon )(?<!promo )(?<!postal )(?<!ifsc )(?:code|script|program))"
_WANTED = re.compile(
    r"\b(?:give|write|make|create|generate|build|convert|turn|translate|draw|plot|render|reproduce|recreate|need|want|provide|send|show\s+me|get)\b.*?"
    r"\b" + _CODE + r"(?!\w)|"
    r"^\W*(?:the\s+)?" + _LANGUAGE + r"\s+(?:code|script|program|function|query|class|command|method|page)\b|"
    r"\b(?:write|code|program)\s+(?:it|this|that|the\s+\w+)?\s*in\s+c\b|"
    r"\b" + _CODE + r"\s+(?:likho|likh\s*do|bana\s*do|banao|do|dedo|rayi|ivvu)\b", re.I | re.S)
_ABOUT_CODE = re.compile(r"^\W*(?:what|which|why|who|where|when|how\s+(?!can\s+i\s+draw)|does|do|is|are|explain|describe|summari[sz]e)\b|"
                         r"\b(?:summary|explanation|meaning|output)\s+of\b", re.I)
_DOCUMENT = re.compile(r"\b(?:pdf|word\s+(?:file|document)|docx|excel|xlsx|spreadsheet)\b", re.I)


def is_about_code(text: str) -> bool:
    """"What does this code do?", "how do I run it": a question, not a wish for a program."""
    return bool(_ABOUT_CODE.search(text))


def asks_for_code(text: str) -> bool:
    """True when the user wants a program made from the picture, not something about a program in it."""
    return bool(_WANTED.search(text)) and not _ABOUT_CODE.search(text) and not _DOCUMENT.search(text)


_NAMES = [(r"c\+\+|\bcpp\b|\bc\s?plus\s?plus\b", "C++"), (r"\bc#|\bc\s?sharp\b", "C#"), (r"\b(?:python|py|matplotlib|numpy|plotly)\b", "Python"),
          (r"\b(?:java\s?script|js|canvas)\b", "JavaScript"), (r"\btype\s?script\b", "TypeScript"), (r"\breact\b", "React"), (r"\bjava\b", "Java"),
          (r"\bhtml\b", "HTML"), (r"\bcss\b", "CSS"), (r"\bsql\b", "SQL"), (r"\bmatlab\b", "MATLAB"), (r"\bphp\b", "PHP"), (r"\bbash\b", "Bash"),
          (r"\bkotlin\b", "Kotlin"), (r"\bswift\b", "Swift"), (r"\bgolang\b", "Go"), (r"\brust\b", "Rust"),
          (r"\bc\s+(?:code|program|language|script)\b|\b(?:write|code|program)\s+(?:it|this|that|the\s+\w+)?\s*in\s+c\b|\bcode\b.*\bin\s+c\b", "C")]


def wanted_language(text: str) -> str:
    """The programming language a message names, "" for none. "C" alone could be Celsius or a vitamin."""
    return next((name for pattern, name in _NAMES if re.search(pattern, text, re.I)), "")


_IN_C = re.compile(r"\b(?:in|into|to)\s+c\b(?!\s*(?:\+|#|\d))|\bc\s+(?:me|mein|mai|lo)\b", re.I)


def language_for(text: str, last_answer: str) -> str:
    """The language a message names; right after a program "now in c" is the language, not Celsius."""
    return wanted_language(text) or ("C" if "```" in last_answer and _IN_C.search(text) and not re.search(r"\d", text) else "")


def program_language(reply: str) -> str:
    """The language of the program in an answer."""
    m = _BLOCK.search(reply)
    return "" if m is None else {"c": "C", "cpp": "C++", "c++": "C++", "cs": "C#", "go": "Go"}.get(m[1].lower()) or wanted_language(m[1])


_ORDINARY = frozenset(
    "a above all an and any as attached axes axis below by c can chart code colors colours complete copy could cpp create curve curves do draw drawing drawn draws "
    "equation equations exact exactly existing figure following for formula formulas from full functions generate get give given graph graphs have here how i image images "
    "in into is it its language lines make matplotlib me my need now numpy of on our photo pic picture please plot plots plotted plotting pls points program provide "
    "python recreate render reproduce same script see send share show shown so that the their then there these this to turn us use used using want what which "
    "will with work working would write you your thing version again also instead language should go x y me mein lo likho do dedo bana banao".split())


def only_the_drawing(question: str) -> bool:
    """True when the program should just draw what is in the picture: no other wish ("dashed lines", "with a title")."""
    words = re.findall(r"[^\W\d_]+", question.lower())
    known = [w for w in _ORDINARY if len(w) >= 4]

    def misspelt(word: str) -> bool:  # "pyhton"; but "pointers" isn't "points", and "compile" isn't "complete"
        near = best_match(word, known, cutoff=0.83)
        return near is not None and abs(len(near) - len(word)) <= 1

    return not is_about_code(question) and not re.search(r"\d", question) and all(w in _ORDINARY or misspelt(w) for w in words)


_RANGE = re.compile(r"(?:\b(?:from|between|range|of)\s+)*[-−–]\s*(\d+(?:\.\d+)?)\s*(?:to|until|till|and|\.\.+|,)\s*\+?(\d+(?:\.\d+)?)(?![\w.])", re.I)
_LOOK_WORDS = re.compile(r"\b(?:x|y|a|bit|little|more|much|range|window|limits?|again|but|now|instead|line|bigger|the)\b", re.I)


def wished_look(question: str, now: Look) -> Look | None:
    """What code can change by itself: thicker or thinner lines, other axes. None when the user wishes something else too."""
    limit, width, rest = now.limit, now.width, re.sub(r"(?<!\w)" + _LANGUAGE + r"(?!\w)", " ", question, flags=re.I)
    if m := _RANGE.search(rest):
        if float(m[1]) != float(m[2]) or not float(m[1]):
            return None
        limit, rest = float(m[1]), rest[:m.start()] + rest[m.end():]
    for pattern, change in ((r"\b(?:thick(?:er)?|bold(?:er)?|wider)\b", 1.8), (r"\b(?:thin(?:ner)?)\b", 1 / 1.8)):
        if re.search(pattern, rest, re.I):
            width, rest = min(12.0, max(0.5, round(width * change, 1))), re.sub(pattern, " ", rest, flags=re.I)
    if limit is not None and (m := re.search(r"\bzoom\s+(in|out)\b", rest, re.I)):
        limit, rest = limit * (2 if m[1].lower() == "out" else 0.5), rest[:m.start()] + rest[m.end():]
    return Look(limit, width) if only_the_drawing(_LOOK_WORDS.sub(" ", rest)) else None


def wants_a_program(text: str, last_answer: str) -> bool:
    """Is a whole program the answer: a new one, or the last one changed ("now in java", "make it faster")?"""
    if is_about_code(text) or _DOCUMENT.search(text):
        return False
    names_one = bool(language_for(text, last_answer)) and not re.search(r"\b(?:what|why|how|which|error|exception|difference|vs|versus|learn|better)\b|\?", text, re.I)
    return asks_for_code(text) or names_one or "```" in last_answer and changes_code(text)


_CHANGE = re.compile(r"^\W*(?:(?:please|pls|now|ok(?:ay)?|then|and|also|can|could|you)\s+)*(?:make|change|add|remove|delete|use|fix|correct|repair|draw|put|"
                     r"increase|decrease|rename|replace|set|show|hide|label|colou?r|move|shorten|continue|zoom|thick\w*|thin\w*|bold\w*|axes|with|without)\b|"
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


_NUMBER_LINE = re.compile(r"[\s$]*([-−]?\d+(?:\.\d+)?)[\s$]*")


def without_counting(text: str) -> str:
    """Without the numbers along an axis: five and more lines with nothing but a number, always the same step apart. The
    picture model sometimes goes on counting (from 6 to -179, 30 Dec 2026)."""
    lines, kept, run = text.split("\n"), [], []

    def close() -> None:
        kept.extend([] if len(run) >= 5 else (line for line, _ in run))
        run.clear()

    for line in lines:
        m = _NUMBER_LINE.fullmatch(line)
        if m is None:
            close()
            kept.append(line)
            continue
        value = float(m[1].replace("−", "-"))
        if len(run) >= 2 and abs((value - run[-1][1]) - (run[1][1] - run[0][1])) > 1e-6:
            last = run[-1]
            close()
            if kept and kept[-1] == last[0]:
                kept.pop()
                run.append(last)
        run.append((line, value))
    close()
    return "\n".join(kept).strip()


def keeps_counting(text: str) -> bool:
    """The end of a text is a long run of such numbers."""
    tail = text.rstrip().rsplit("\n", 13)[1:-1]  # the last line may not be finished
    return len(tail) == 12 and not without_counting("\n".join(tail))


def formula_lines(copy: str) -> list[str]:
    return [line for ln in copy.splitlines() if (line := ln.strip().removeprefix("- ").strip()) and _is_whole(line)]


def is_measured(copy: str, colours: Sequence[str]) -> bool:
    """A list with a coloured sign for each formula: then it is complete."""
    return bool(colours) and len(formula_lines(copy)) == len(colours)


def _is_whole(line: str) -> bool:
    """A complete equation or a point, not half of one from the edge of a part."""
    if read_item(line) is not None:  # also "11x^3 - 2x + 1.9", which a graph calculator draws without "y ="
        return True
    bare = _bare(line)
    left, equals, right = re.sub(r"\\(?:leq?|geq?|lt|gt)|[<>≤≥]", "=", bare).partition("=")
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
    measured = [is_measured(copy, found) for copy, found in zip(copies, colours)]
    others = [line for lines in parts for line in lines if not _is_whole(line) and len(line) > 2 and not _NUMBER_LINE.fullmatch(line)]
    if not any(measured) and (not any(whole) or sum(map(len, whole)) < 3 and others):
        seen: set[str] = set()
        return "\n".join(line for lines in parts for line in lines if not (line.lower() in seen or seen.add(line.lower())))
    known = [_bare(line) for lines in whole for line in lines]
    seen_in = Counter(bare for lines in whole for bare in {_bare(line) for line in lines})
    reader = _bare(read)
    merged, there = [], set()
    for lines, found, is_list in zip(whole, colours, measured):
        names = list(found) if is_list else [""] * len(lines)
        for line, colour in zip(lines, names):
            bare = _bare(line)
            half = any(k != bare and k.endswith(bare) and k[-len(bare) - 1] in "+-0123456789xyz)" for k in known) if "=" in bare else (
                any(k != bare and k.startswith(bare) for k in known))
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


# ---------------------------------------------------------------- the answer with a program written by code
_HOW = {
    "Python": ("python", "graph.py", "python3 graph.py", "It needs matplotlib. If that is missing: sudo apt install python3-matplotlib"),
    "C": ("c", "graph.c", "gcc graph.c -o graph -lm && ./graph",
          "It writes the drawing into the file graph.svg, which opens in your browser. If gcc is missing: sudo apt install gcc"),
    "C++": ("cpp", "graph.cpp", "g++ graph.cpp -o graph && ./graph",
            "It writes the drawing into the file graph.svg, which opens in your browser. If g++ is missing: sudo apt install g++"),
    "Java": ("java", "Graph.java", "java Graph.java",
             "It writes the drawing into the file graph.png. If java is missing: sudo apt install default-jdk"),
    "JavaScript": ("html", "graph.html", "xdg-open graph.html", "It draws in the browser; nothing has to be installed."),
    "HTML": ("html", "graph.html", "xdg-open graph.html", "It draws in the browser; nothing has to be installed.")}


def program_reply(program: str, language: str, items: Sequence[Item]) -> str:
    """The answer around a program from app.tools.graph_program."""
    fence, name, run, more = _HOW[language]
    curves, points = sum(i.kind != "point" for i in items), sum(i.kind == "point" for i in items)
    what = " and ".join(f"{n} {word}{'s' if n > 1 else ''}" for n, word in ((curves, "formula"), (points, "point")) if n)
    assumed = "".join(f" I read {i.shown} as y = {i.shown}." for i in items if i.assumed)
    return (f"This {language} program draws the {what} from your picture.{assumed}\n\n```{fence}\n{program}```\n\n"
            f"Save it as {name} and run it with this command:\n\n```bash\n{run}\n```\n\n{more}")


def _bare_code(code: str) -> str:
    return re.sub(r"[\s$^*{}\\]", "", code.lower().replace("²", "2").replace("³", "3"))
