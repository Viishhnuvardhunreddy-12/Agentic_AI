"""LaTeX in a model's answer as signs people can read: "$\\lambda^2 \\le 4$" -> "λ² ≤ 4".

Seen on the laptop (30 Dec 2026): an answer about a maths picture showed "$\\lambda=4$". The web page typesets
formulas; the terminal, the voice, PDF, Word and text files show them as signs, and this module makes them.
"""

from __future__ import annotations

import re

_GREEK = dict(zip(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi varphi chi psi "
    "omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega".split(),
    "α β γ δ ε ε ζ η θ ϑ ι κ λ μ ν ξ π ρ σ τ υ φ φ χ ψ ω Γ Δ Θ Λ Ξ Π Σ Φ Ψ Ω".split()))
_SIGNS = {"times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
          "approx": "≈", "equiv": "≡", "sim": "~", "propto": "∝", "infty": "∞", "to": "→", "rightarrow": "→", "leftarrow": "←",
          "Rightarrow": "⇒", "implies": "⇒", "iff": "⇔", "Leftrightarrow": "⇔", "in": "∈", "notin": "∉", "subset": "⊂",
          "cup": "∪", "cap": "∩", "forall": "∀", "exists": "∃", "sum": "Σ", "prod": "Π", "int": "∫", "partial": "∂",
          "nabla": "∇", "ldots": "...", "dots": "...", "cdots": "...", "degree": "°", "circ": "°", "angle": "∠", "perp": "⊥",
          "parallel": "∥", "therefore": "∴", "because": "∵", "prime": "′", "langle": "⟨", "rangle": "⟩", "vert": "|", "mid": "|"}
_NAMES = "sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln exp lim max min det dim ker gcd rank arg".split()
_SPACES = {",": " ", ";": " ", ":": " ", "!": "", " ": " ", "quad": "  ", "qquad": "   "}
_UP = dict(zip("0123456789+-=()abcdefghijklmnoprstuvwxyzTABDEGHIJKLMNOPRUVW",
               "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ᵃᵇᶜᵈᵉᶠᵍʰⁱʲᵏˡᵐⁿᵒᵖʳˢᵗᵘᵛʷˣʸᶻᵀᴬᴮᴰᴱᴳᴴᴵᴶᴷᴸᴹᴺᴼᴾᴿᵁⱽᵂ"))
_DOWN = dict(zip("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"))
_DOUBLE = dict(zip("RNZQCP", "ℝℕℤℚℂℙ"))
_ROOT = {"": "√", "2": "√", "3": "∛", "4": "∜"}

_CARET, _UNDER = "\uE000", "\uE001"  # a ^ or _ that stays, until the formula is done

_ARG = r"\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"  # {...} with up to two levels inside
_KNOWN = "|".join(sorted([*_GREEK, *_SIGNS, *_NAMES, "frac", "dfrac", "tfrac", "sqrt", "text", "mathrm", "mathbf", "mathbb", "left", "right",
                          "begin", "quad", "qquad", "boldsymbol", "vec", "hat", "bar", "overline"], key=len, reverse=True))
_COMMAND = re.compile(rf"\\(?:{_KNOWN})(?![A-Za-z])")
_PATH = re.compile(r"\b[A-Za-z]:\\")
# "$...$" is a formula only when it looks like one: "$5 and the other $10" is money
INLINE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)\$(?![\d$])")
_FORMULA = re.compile(r"[\\^_={}<>]|^[A-Za-z]'?$|^[A-Za-z0-9]+\s*[-+*/]\s*[A-Za-z0-9]+$|^[A-Za-z]\([^)]*\)$|^-?\d+(?:\.\d+)?$|^\(.*\)$")
BLOCK = re.compile(r"\$\$\s*(.+?)\s*\$\$|\\\[\s*(.+?)\s*\\\]|\\\(\s*(.+?)\s*\\\)", re.S)
_POWER = re.compile(r"(?<=[A-Za-z0-9)\]])\^(-?\d+)(?![\w.])")


def _group(text: str) -> str:
    """Brackets around a part that is more than one number or name: (a+b)/c, but 1/2."""
    text = text.strip()
    whole = text.startswith("(") and text.endswith(")") and text.count("(") == 1
    return text if whole or re.fullmatch(r"[\w.]+|[^\W\d_]?[⁰-⁹]*", text) and not re.fullmatch(r"\d+[^\W\d_]+", text) else f"({text})"


def _small(text: str, signs: dict[str, str], mark: str) -> str:
    text = text.strip()
    if text in ("°", "′"):
        return text
    if text and all(ch in signs for ch in text.replace(" ", "")):
        return "".join(signs[ch] for ch in text.replace(" ", ""))
    return f"{mark}{text}" if re.fullmatch(r"\w+", text) else f"{mark}({text})"


def _matrix(match: re.Match) -> str:
    kind, body = match.group(1), match.group(2)
    grid = "matrix" in kind or kind == "array"
    rows = [(", " if grid else " ").join(cell.strip() for cell in row.split("&")) for row in re.split(r"\\\\(?:\[[^\]]*\])?", body) if row.strip()]
    return "[" + "; ".join(rows) + "]" if grid else "\n".join(re.sub(r" {2,}", " ", r).strip() for r in rows)


_WHOLE_LINE = re.compile(r"(?![=<>])(?=.*(?:[=<>≤≥≈⇒→]|\\(?:le|ge|leq|geq|neq|approx|to|Rightarrow|implies)\b)).*[^=+\-*/({,]$")


def _formula(text: str) -> str:
    """One formula, without its delimiters."""
    text = re.sub(r"\\begin\{(\w+)\*?\}(?:\{[lcr| ]*\})?(.*?)\\end\{\w+\*?\}", _matrix, text, flags=re.S)
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) > 1 and "\\\\" not in text and not all(_WHOLE_LINE.match(ln) for ln in lines):
        text = " ".join(lines)  # one formula over several lines; the lines of a calculation stay lines
    text = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg|displaystyle|limits)(?![A-Za-z])\.?", "", text)
    text = re.sub(r"\\mathbb\s*\{([A-Z])\}", lambda m: _DOUBLE.get(m[1], m[1]), text)
    text = re.sub(r"\\([,;:! ]|q?quad(?![A-Za-z]))", lambda m: _SPACES[m[1]], text)
    text = re.sub(rf"(?<=[\w)])\s*\\({'|'.join(_NAMES)})(?![A-Za-z])", r" \\\1", text)
    text = re.sub(rf"\\({'|'.join(_NAMES)})(?![A-Za-z])\s*(?=[\\A-Za-z0-9])", r"\1 ", text)
    text = re.sub(rf"\\({'|'.join(_GREEK)}) (?=[A-Za-z])", lambda m: _GREEK[m[1]], text)  # "\lambda x" is λx
    text = re.sub(r"\\([A-Za-z]+)", lambda m: _GREEK.get(m[1]) or _SIGNS.get(m[1]) or (m[1] if m[1] in _NAMES else m[0]), text)
    for _ in range(4):  # from the inside out
        before = text
        text = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mathsf|operatorname|boldsymbol|textbf|vec|hat|bar|overline|underline)\s*" + _ARG, r"\1", text)
        text = re.sub(r"\\sqrt\s*(?:\[(\w*)\])?\s*" + _ARG, lambda m: (_ROOT.get(m[1] or "") or f"{m[1]}√") + _group(m[2]), text)
        text = re.sub(r"\\[dt]?frac\s*" + _ARG + r"\s*" + _ARG, lambda m: f"{_group(m[1])}/{_group(m[2])}", text)
        text = re.sub(r"\^(?:" + _ARG + r"|(\S))", lambda m: _small(m[1] if m[1] is not None else m[2], _UP, _CARET), text)
        text = re.sub(r"_(?:" + _ARG + r"|([A-Za-z0-9]))", lambda m: _small(m[1] if m[1] is not None else m[2], _DOWN, _UNDER), text)
        if text == before:
            break
    text = re.sub(r"\\([%$#&_{}|])", r"\1", text).replace(_CARET, "^").replace(_UNDER, "_")
    return re.sub(r"\\([A-Za-z]+)", r"\1", text).replace("\\\\", "\n")


def is_formula(inside: str) -> bool:
    """Is it a formula between two $ signs? "$5 and the other $10" is money. With a space on one side only it must
    clearly look like a formula."""
    if inside[:1].isspace() != inside[-1:].isspace():
        return bool(re.search(r"[\\^_=]", inside))
    return bool(_FORMULA.search(inside.strip()))


def has_latex(text: str) -> bool:
    return bool(_COMMAND.search(text))


def plain_line(line: str) -> str:
    """LaTeX commands in a line without $ signs, or in a formula that was cut in two."""
    if _COMMAND.search(line) and not _PATH.search(line):
        return _formula(re.sub(r"\$\$?|\\[()\[\]]", "", line))
    return line


def _line_formulas(text: str) -> str:
    text = BLOCK.sub(lambda m: _formula(next(g for g in m.groups() if g is not None)), text)
    text = INLINE.sub(lambda m: _formula(m[1].strip()) if is_formula(m[1]) else m[0], text)
    return "\n".join(_POWER.sub(lambda m: "".join(_UP[ch] for ch in m[1]), plain_line(line)) for line in text.split("\n"))


class PlainMath:
    """Rewrites an answer piece by piece (it arrives sentence by sentence). Code blocks and `code` stay, and so
    does everything when the user asked for LaTeX."""

    def __init__(self, asked: str = "") -> None:
        self._off = bool(re.search(r"\b(?:la)?tex\b", asked, re.I))
        self._code = False

    def __call__(self, piece: str) -> str:
        if self._off or not re.search(r"[\\$^]", piece) and "```" not in piece:
            return piece
        parts = re.split(r"(```|`[^`\n]+`)", piece)
        for i, part in enumerate(parts):
            if part == "```":
                self._code = not self._code
            elif i % 2 == 0 and not self._code:
                parts[i] = _line_formulas(part)
        return "".join(parts)


def plain_math(text: str, asked: str = "") -> str:
    return PlainMath(asked)(text)


def for_document(markdown: str) -> str:
    """A text for PDF, Word or a text file: a formula on its own line stays there, also one of several lines."""
    def own_lines(m: re.Match) -> str:
        if m[3] is not None:
            return m[0]
        lines = [ln.strip() for ln in _formula(m[1] if m[1] is not None else m[2]).split("\n") if ln.strip()]
        return "\n\n" + "  \n".join(lines) + "\n\n"

    parts = re.split(r"(```.*?```)", markdown, flags=re.S)
    return "".join(p if i % 2 else plain_math(BLOCK.sub(own_lines, p)) for i, p in enumerate(parts))


# ---------------------------------------------------------------- a page of maths in a picture
# "2x =", "λ =", ") =": a short name or a number, not "Total =" or "OLLAMA_HOST="
_EQUATION = re.compile(r"(?:(?<![\w.])(?:\d*[^\W\d_]{1,2}\d?|\d+)|[)\]²³])\s*=(?![=>])\s*[-−(\[\w√∫Σ]")
_MATHS_WORDS = re.compile(r"\b(?:equations?|matri(?:x|ces)|eigen\w*|derivatives?|integrals?|theorem|lemma|proof|polynomial|quadratic|determinants?|"
                          r"vectors?|calculus|algebra|trigonometr\w*|unit circle|hypotenuse|formulas?|maths?)\b", re.I)
_ASKS_MATHS = re.compile(r"\b(?:solve|equations?|formulas?|maths?|integrals?|derivatives?|theorem|proof)\b", re.I)
_CODE = re.compile(r"[{};]\s*$|==|=>|\b(?:def|import|return|const|let|var|function|class|print|echo|SELECT)\b|</|\w\(\)", re.M)


def looks_like_maths(text: str, asked: str = "") -> bool:
    """True for a page of formulas (as the text reader or the picture model wrote it), not for bills or code."""
    text = plain_math(text)
    if not text or _CODE.search(text):
        return False
    equations = len(_EQUATION.findall(text))
    return equations >= 2 or bool(equations and _MATHS_WORDS.search(text)) or bool(
        _ASKS_MATHS.search(asked) and re.search(r"\d\s*[-+−×x*/^=]\s*\d|[=√∫Σ]", text))


_RESULT = re.compile(r"(?<![\w²³)+\-−*/×^.])(?<![+\-−*/×^]\s)([^\W\d_])\s*=\s*([-−]?)\s?(\d+(?:\.\d+)?)(?![\w.]*\d|\s*[-+−*/×^(²³])")


def _results(text: str) -> set[tuple[str, float]]:
    return {(name, float(number) * (-1 if sign else 1)) for name, sign, number in _RESULT.findall(plain_math(text))}


def contradicts(sentence: str, page: str) -> bool:
    """True when a sentence gives a result of the page with the other sign: "λ = -2" for "λ = 2"."""
    printed = _results(page)
    return any((name, -value) in printed and (name, value) not in printed for name, value in _results(sentence) if value)
