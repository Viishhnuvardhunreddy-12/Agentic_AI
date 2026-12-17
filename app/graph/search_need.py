"""Code check: does a message the router sent to web research really need the web?

The small router model sometimes sends simple things to research, e.g. "give me the above
temperature in celsius" after a weather answer, which searched the web for "convert 74
fahrenheit to celsius" (seen on the laptop, Dec 2026). The model can do sums and unit
conversions itself, and a follow-up about an earlier answer already has what it needs in the
conversation. So research is kept only when the answer depends on facts that change (weather,
prices, exchange rates, news, latest versions) or when the user asks to search.

This only ever turns research into chat (and multi_step into document): it never adds a search.
"""

from __future__ import annotations

import re

# The user asks for the web in so many words: always honoured.
_ASKS_TO_SEARCH = re.compile(
    r"\b(search|research|google|look\s*(?:it\s+)?up|find\s+out|browse|on\s+the\s+(?:web|internet)|"
    r"online|web|internet|sources?|cite|latest|news)\b", re.I)

# Things that change: answering them from memory would be guessing.
_LIVE = re.compile(
    r"\b(weather|forecast|rain|humidity|price|prices|cost|rate|rates|exchange|currenc(?:y|ies)|"
    r"stocks?|shares?|market|bitcoin|crypto|score|scores|match|today|tonight|tomorrow|yesterday|"
    r"current|currently|right\s+now|this\s+(?:week|month|year)|release|version|update)\b|"
    r"\b(?:usd|inr|eur|gbp|jpy|aed|dollars?|rupees?|euros?|yen|dirhams?)\b|[$€£₹¥]", re.I)

# Units the model can convert by itself (money is NOT here: exchange rates change).
_UNIT = (r"(?:cel[cs]ius|centigrade|fa[h]?ren[h]?(?:ei|ie|i)t|kelvin|°\s*[cf]|"  # typos too: "celcius"
         r"km|kms|kilomet(?:er|re)s?|met(?:er|re)s?|cm|mm|centimet(?:er|re)s?|millimet(?:er|re)s?|"
         r"miles?|feet|foot|ft|inch(?:es)?|yards?|"
         r"kg|kgs|kilos?|kilograms?|grams?|pounds?|lbs?|ounces?|oz|tons?|tonnes?|"
         r"lit(?:er|re)s?|ml|millilit(?:er|re)s?|gallons?|cups?|"
         r"mph|km/?h|kmph|hours?|minutes?|seconds?|"
         r"acres?|hectares?|square\s+(?:feet|met(?:er|re)s?|km|kilomet(?:er|re)s?)|sq\s*(?:ft|m))")
_CONVERT_TO = re.compile(
    r"(?:\bconvert\b.*|\b(?:in|to|into)\s+(?:the\s+)?)" + r"\b" + _UNIT + r"\b|"
    r"\d\s*°?\s*[cf]\b.*\b(?:in|to|into)\s+°?\s*[cf]\b", re.I)  # "74 F to C"
_HAS_NUMBER = re.compile(r"\d")
# "the above temperature", "convert that", "the same in Celsius": refers to an earlier answer
_REFERS_BACK = re.compile(
    r"\b(above|that|this|it|those|these|same|previous|earlier|last\s+answer|you\s+said)\b", re.I)

# Sums: "25 * 4", "what is 15% of 240", "square root of 144", "12 plus 30"
_ARITHMETIC = re.compile(
    r"\d\s*(?:[+*x×÷^]|\*\*)\s*\d|\d\s+[-/]\s+\d|"  # "2026-12-17" is a date, "8 - 3" a sum
    r"\d\s*(?:%|percent)\s+of\b|"
    r"\b(?:square\s+root|cube\s+root|sqrt|factorial)\b|"
    r"\d\s+(?:plus|minus|times|divided\s+by|multiplied\s+by|into)\s+\d", re.I)

# Rewording an earlier answer: no new facts needed
_REWORK_EARLIER = re.compile(
    r"\b(explain|simplify|shorten|summari[sz]e|rephrase|reword|translate)\b.*"
    r"\b(above|that|this|it|your\s+(?:answer|reply)|in\s+(?:simple|short|hindi|telugu|english))\b",
    re.I)


def needs_no_web(text: str, has_earlier_answer: bool = True) -> bool:
    """True when the message can be answered without the web: a sum, a unit conversion, or a
    rewording of an earlier answer, and the user didn't ask to search and it isn't about
    something that changes (weather, prices, rates, news...)."""
    if not text or _ASKS_TO_SEARCH.search(text):
        return False
    if _ARITHMETIC.search(text) and not _LIVE.search(text):
        return True
    if _CONVERT_TO.search(text):
        if _HAS_NUMBER.search(text) and not _LIVE.search(text):
            return True  # "convert 74 fahrenheit to celsius"
        if has_earlier_answer and _REFERS_BACK.search(text):
            return True  # "give me the above temperature in celsius": the number is in the chat
        return False      # "temperature in Tirumala in celsius" still needs the weather
    return has_earlier_answer and bool(_REWORK_EARLIER.search(text))


def skip_needless_research(decision: dict, text: str, has_earlier_answer: bool = True) -> dict:
    """Code correction of the route: research -> chat, multi_step -> document, when the message
    doesn't need the web (see needs_no_web)."""
    intent = decision.get("intent")
    if intent not in ("research", "multi_step") or not needs_no_web(text, has_earlier_answer):
        return decision
    new = "chat" if intent == "research" else "document"
    reason = f"{decision.get('route_reason', '')} (code: no web search needed, so {new})"
    return {**decision, "intent": new, "route_reason": reason.strip()}
