"""Exact arithmetic for the chat (no model, no eval).

Seen with the real model (30 Dec 2026): "emi for 5 lakh loan at 9% for 3 years" got the right formula and the wrong result, 16,054.50 for
15,899.87, because the model worked out 1.0075^36 in its head. So the model only writes down the calculation, and this module works it
out. The expression is read by the formula reader of app.tools.graph_program: numbers, + - * / ^, brackets and a few functions, nothing else.
"""

from __future__ import annotations

import math
import re

from app.tools.graph_program import MAX_FORMULA, NotUnderstood, _Reader, _tidy, _uses, _value

_BIG = 10**15


def calculate(expression: str) -> float | None:
    """The value of an expression with numbers only, None when it isn't one or has no value."""
    text = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", expression).replace("**", "^").replace("₹", "").strip().rstrip("=").strip()
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)
    if not text or len(text) > MAX_FORMULA or not re.search(r"\d", text):
        return None
    try:
        tree = _Reader(_tidy(text)).whole()
        if _uses(tree, "x") or _uses(tree, "y"):
            return None
        value = _value(tree, 0.0, 0.0)
    except (NotUnderstood, RecursionError, ValueError, OverflowError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) and abs(value) < _BIG else None


_WORDS = {"lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5, "crore": 10**7, "crores": 10**7, "cr": 10**7, "k": 1000, "thousand": 1000, "million": 10**6}
_WITH_WORD = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")\b", re.I)


def with_plain_numbers(text: str) -> str:
    """"40 lakh" -> "4000000": the model wrote 400000."""
    return _WITH_WORD.sub(lambda m: f"{float(m[1].replace(',', '')) * _WORDS[m[2].lower()]:.10g}", text)


_N = r"(\d[\d,]*(?:\.\d+)?)"
_DEGREES = r"\s*(?:°|deg(?:rees?)?)?\s*"
_C, _F = r"(?:c|cel[sc]ius|celcius|centigrade)", r"(?:f|fahrenheit|farenheit|fahranheit)"
_TO = r"\s*(?:to|in|into|=|kitna)\s*(?:is\s*)?(?:°|deg(?:rees?)?)?\s*"
_C_TO_F = re.compile(rf"(-?){_N}{_DEGREES}{_C}\b{_TO}{_F}\b", re.I)
_F_TO_C = re.compile(rf"(-?){_N}{_DEGREES}{_F}\b{_TO}{_C}\b", re.I)
_RATE = re.compile(rf"{_N}\s*(?:%|percent|per\s+cent|pc\b)", re.I)
_YEARS = re.compile(rf"{_N}\s*[- ]?(?:years?|yrs?|y|saal)\b", re.I)
_MONTHS = re.compile(rf"{_N}\s*[- ]?(?:months?|mahine)\b", re.I)


def known_calculation(text: str) -> str:
    """What always follows the same formula is written down by code: a temperature, the monthly payment of a loan. The model wrote 7 years as
    72 months. `text`: with plain numbers. "" for anything else."""
    if m := _C_TO_F.search(text):
        return f"{m[1]}{m[2]} * 9 / 5 + 32"
    if m := _F_TO_C.search(text):
        return f"({m[1]}{m[2]} - 32) * 5 / 9"
    if not re.search(r"\bemi\b|\bmonthly\s+(?:payment|instal+ment)", text, re.I):
        return ""
    rate, years, months = _RATE.search(text), _YEARS.search(text), _MONTHS.search(text)
    if rate is None or (years is None) == (months is None):
        return ""
    used = {m.span(1) for m in (rate, years, months) if m is not None}
    amounts = [m[1] for m in re.finditer(_N, text) if m.span(1) not in used]
    if len(amounts) != 1:
        return ""
    n, r = (f"({years[1]}*12)" if years else months[1]), f"({rate[1]}/12/100)"
    return f"{amounts[0].replace(',', '')} * {r} * (1 + {r})^{n} / ((1 + {r})^{n} - 1)"


_CONSTANTS = frozenset((0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 16, 24, 28, 30, 31, 32, 36, 52, 60, 90, 100, 180, 273, 360, 365, 366, 1000, 1024, 3600, 5280, 86400, 10**4, 10**5, 10**6, 10**7))


def comes_from(expression: str, text: str) -> bool:
    """Is every whole number of the calculation in the message (or a constant like 12 months)? Otherwise the model worked something out itself."""
    def whole(s: str) -> set[float]:
        return {float(n.replace(",", "")) for n in re.findall(r"(?<![\d.])\d[\d,]*(?![\d.]*\.\d)", s)}

    return whole(expression) <= whole(text) | _CONSTANTS | {float(int(float(n))) for n in re.findall(r"\d+\.\d+", text)}


def shown_in(value: float, text: str) -> bool:
    """Is the result in a text, perhaps rounded?"""
    numbers = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text.replace("{,}", ",")) if n.strip(",")}
    return any(abs(n - round(abs(value), places)) < 1e-9 * max(1.0, abs(value)) for n in numbers for places in (0, 1, 2, 3, 4))


def is_only_a_number(expression: str) -> bool:
    return not re.search(r"\d\D*[-+*/^×÷]\D*\d|[a-z]\s*\(|%", expression.strip().lstrip("-"))


def as_written(value: float) -> str:
    """15899.866 -> "15899.87", 172.72 -> "172.72", 0.000123 -> "0.000123", 12.0 -> "12"."""
    if value == 0 or abs(value - round(value)) < 1e-9 * max(1.0, abs(value)):
        return str(round(value))
    return f"{value:.2f}" if abs(value) >= 1 else f"{value:.4g}"
