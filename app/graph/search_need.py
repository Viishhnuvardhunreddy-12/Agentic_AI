"""Code check: does a message need the web?

The small router model sometimes sends simple things to research, e.g. "give me the above
temperature in celsius" after a weather answer, which searched the web for "convert 74
fahrenheit to celsius" (seen on the laptop, Dec 2026). The model can do sums and unit
conversions itself, and a follow-up about an earlier answer already has what it needs in the
conversation. So the web is used only when the answer depends on facts that change (weather,
prices, exchange rates, news, latest versions) or when the user asks to search.

`needs_no_web` is used twice: before the router (`routing.code_route`: such a message goes
straight to chat, no model call) and after it (`skip_needless_research`: the model said research
anyway -> chat, multi_step -> document). It only ever removes a search, never adds one; a plain
"search ..." request is sent to research by `routing.asks_to_search`.
"""

from __future__ import annotations

import re

# The user asks for the web in so many words: always honoured.
_ASKS_TO_SEARCH = re.compile(
    r"\b(search|research|google|look\s*(?:it\s+)?up|find\s+out|browse|on\s+the\s+(?:web|internet)|"
    r"online|web|internet|sources?|cite|latest|news)\b", re.I)

# Units the model can convert by itself (money is NOT here: exchange rates change). Misspellings
# too ("celcius", "farenheit"). No bare "ml": "top 5 courses in ML" is not a conversion.
_UNIT = (r"(?:degrees?\s+)?(?:cel[cs]i?o?us|centigrade|fa[h]?ren[h]?(?:ei|ie|i)t|fahrenheight|kelvin|"
         r"°\s*[cfk]|"
         r"km|kms|kilomet(?:er|re)s?|met(?:er|re)s?|cm|mm|centimet(?:er|re)s?|millimet(?:er|re)s?|"
         r"miles?|feet|foot|ft|inch(?:es)?|yards?|"
         r"kg|kgs|kilos?|kilograms?|grams?|pounds?|lbs?|ounces?|oz|tons?|tonnes?|stones?|"
         r"lit(?:er|re)s?|millilit(?:er|re)s?|gallons?|pints?|cups?|"
         r"mph|km/?h|kmph|kph|knots?|hours?|minutes?|seconds?|"
         r"acres?|hectares?|square\s+(?:feet|met(?:er|re)s?|km|kilomet(?:er|re)s?|miles?)|sq\s*(?:ft|m)|"
         r"bytes?|kb|mb|gb|tb)")
_CONVERT_TO = re.compile(
    r"\bconvert\b.*?(?<![a-z])" + _UNIT + r"\b|"                      # "convert 10 pounds to kg"
    r"\b(?:in|to|into)\s+(?:the\s+)?" + _UNIT + r"\b|"                # "in the celcius"
    r"\bhow\s+many\s+" + _UNIT + r"\b|"                               # "how many km is 26 miles"
    r"\d\s*°?\s*[cfk]\b.*\b(?:in|to|into)\s+°?\s*[cfk]\b", re.I)      # "74 F to C"
_HAS_NUMBER = re.compile(r"\d")
# "the above temperature", "convert that", "the same in Celsius": refers to an earlier answer
_REFERS_BACK = re.compile(
    r"\b(above|that|this|it|those|these|same|previous|earlier|last\s+answer|you\s+said)\b", re.I)
_SHORT_FOLLOW_UP = re.compile(                                           # "and in celsius?"
    r"^\s*(?:and|ok|okay|now|also|so|then|what\s+about|how\s+about)?\s*,?\s*(?:in|to|into)\s+"
    r"(?:the\s+)?" + _UNIT + r"\b\s*(?:please|pls)?\s*[?.!]*\s*$", re.I)

# Things that change: answering them from memory would be guessing. "temperature in Tirumala" is
# the weather; "the above temperature in celsius" is not (a unit follows "in").
_LIVE = re.compile(
    r"\b(weather|forecast|rain\w*|humid\w*|hot|cold|warm|price|prices|cost|rate|rates|exchange|"
    r"currenc(?:y|ies)|stocks?|shares?|market|bitcoin|crypto|score|scores|match|today'?s?|tonight|"
    r"tomorrow'?s?|yesterday'?s?|current|currently|right\s+now|this\s+(?:week|month|year)|release|"
    r"version|update)\b|"
    r"\b(?:usd|inr|eur|gbp|jpy|aed|rs|dollars?|rupees?|euros?|yen|dirhams?|sterling)\b|[$€£₹¥]|"
    r"\b(?:temperature|temp)\s+(?:in|at|of|for)\s+(?!(?:the\s+)?" + _UNIT + r"\b)", re.I)

# Sums: "25 * 4", "8 - 3", "what is 15% of 240", "square root of 144", "12 plus 30"
_ARITHMETIC = re.compile(
    r"\d\s*(?:[+*×÷^]|\*\*)\s*\d|\d\s+[-/x]\s+\d|"  # "2026-12-17" is a date, "8 - 3" a sum
    r"\d\s*(?:%|percent|per\s+cent)\s+of\s+\d|"
    r"\b(?:square\s+root|cube\s+root|sqrt|factorial)\b|"
    r"\d\s+(?:plus|minus|times|divided\s+by|multiplied\s+by|into|over)\s+\d", re.I)
# A message that is only a sum: "what's 8-3?", "3x4" (but "1920x1080 monitors" is not one)
_CALC_LEAD = re.compile(
    r"^\s*(?:(?:please|pls|can\s+you|could\s+you)\s+)*(?:what\s+is|what's|whats|how\s+much\s+is|"
    r"calculate|compute|solve|evaluate|work\s+out)?\s*", re.I)
_NUM = r"\(?\s*\d[\d,]*(?:\.\d+)?\s*\)?"
_BARE_SUM = re.compile(r"^" + _NUM + r"(?:\s*[-+*/×÷^x]\s*" + _NUM + r")+\s*[?=.!]*\s*$", re.I)
_DATE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")

# Rewording an earlier answer: no new facts needed
_REWORK_EARLIER = re.compile(
    r"\b(explain|simplify|shorten|summari[sz]e|rephrase|reword|translate)\b.*"
    r"\b(above|that|this|it|your\s+(?:answer|reply)|in\s+(?:simple|short|hindi|telugu|english))\b|"
    r"\bmake\s+(?:it|that|this)\s+(?:shorter|simpler|clearer|easier)\b|"
    # the same in another language: "hindi me likho" (Hinglish), "telugu lo rayi", "in english"
    r"\b(?:in|into)\s+(?:hindi|telugu|english)\b|"
    r"\b(?:hindi|telugu|english|angrezi)\s+(?:me|mein|mai|mei|main|lo|loki)\b",
    re.I)

# "Saved <path> (PDF, 41 KB)." / "Updated ...": the line the document agent ends a turn with
_SAVED_LINE = re.compile(r"\b(?:Saved|Updated) .+?\.(?:pdf|docx|md|txt|xlsx) \((?:PDF|DOCX|MD|TXT|XLSX),")


def previous_turn_saved_a_document(messages) -> bool:
    """True when the assistant's replies to the previous user message saved or changed a
    document. Then "hindi me likho" means that document (the document agent rewrites it), not
    a chat answer the chat model could reword."""
    msgs = list(messages)
    last_user = max((i for i, m in enumerate(msgs) if getattr(m, "type", "") == "human"), default=None)
    for m in reversed(msgs[:last_user] if last_user is not None else msgs):
        if getattr(m, "type", "") == "human":
            return False
        if getattr(m, "type", "") == "ai" and _SAVED_LINE.search(str(m.content)):
            return True
    return False


def is_rewording(text: str) -> bool:
    """True for a request to rewrite an earlier answer: explain it simply, shorten it,
    translate it, "hindi me likho"."""
    return bool(_REWORK_EARLIER.search(text))


_POST = (r"(?:ceo|cto|cfo|chairman|chairperson|president|vice\s+president|prime\s+minister|pm|cm|chief\s+minister|minister|governor|mayor|(?:king|queen)(?=\s+of)|pope|captain|coach|"
         r"owner|mp|mla)")
_RELEASE = r"(?:versions?|releases?|updates?|models?|lts|prices?|rates?|news|scores?|rankings?|salary|population|status)"
_SURELY_NOW = re.compile(
    r"\bwho(?:['’]?s|\s+is|\s+are)?\s+(?:now\s+)?(?:the\s+)?(?:(?:current|new|present)\s+)?(?:\w+\s+){0,2}?" + _POST + r"\b|\bwho\s+(?:owns|runs|leads|heads)\b|"
    r"\b(?:latest|current|newest|most\s+recent)\s+(?:\S+\s+){0,4}?" + _RELEASE + r"\b|"
    r"\b" + _RELEASE + r"\s+(?:\S+\s+){0,3}?(?:latest|newest|now|today|right\s+now)\b|"
    r"\b(?:today|tomorrow|tonight|yesterday)['’]?s?\b.*\b(?:news|weather|match|score|price|rate|holiday)\b|"
    r"\b(?:news|weather|match|score|price|rate|holiday|traffic)\b.*\b(?:today|tomorrow|tonight|yesterday|now|on\s+\w+day|this\s+(?:week|weekend|month|year))\b", re.I)


def surely_changes(text: str) -> bool:
    """Certain without asking a model: "who is the ceo of google", "latest java version", "is there a holiday on monday". An old answer from
    the model's memory would be worse than one search too many."""
    return bool(_SURELY_NOW.search(text))


def may_change(text: str) -> bool:
    """Words of today ("current", "latest", "version", "price"): worth asking whether the web is needed."""
    return bool(_LIVE.search(text) or re.search(r"\b(?:latest|newest|now|nowadays|recent(?:ly)?|new|aaj|abhi|20[2-9]\d)\b", text, re.I))


def rewrites(text: str) -> bool:
    """"Make it shorter", "in hindi": the text itself is to change, not to be explained."""
    return is_rewording(text) and not re.search(r"\b(?:explain|summari[sz]e|what|why|how)\b", text, re.I)


_POINTS_BACK = re.compile(r"\b(?:it|its|he|him|his|she|her|they|them|their|this|that|these|those|there|then|same|above|previous|also|too|more|else|again|another|"
                          r"uska|uski|iska|iski|wo|woh|yeh)\b|^\W*(?:and|but|or|what\s+about|how\s+about|aur)\b", re.I)


def stands_alone(text: str) -> bool:
    """Can a message be understood without the ones before it? "How old is he" can't."""
    return len(text.split()) >= 4 and not _POINTS_BACK.search(text)


def _is_sum(text: str) -> bool:
    if _ARITHMETIC.search(text):
        return True
    return bool(_BARE_SUM.match(_CALC_LEAD.sub("", text, count=1))) and not _DATE.search(text)


def needs_no_web(text: str, has_earlier_answer: bool = True, after_document: bool = False) -> bool:
    """True when the message can be answered without the web: a sum, a unit conversion, or a
    rewording of an earlier answer, and the user didn't ask to search and it isn't about
    something that changes (weather, prices, rates, news...). `after_document`: the previous
    turn saved a document, so a rewording is about that document, not a chat answer."""
    if not text or _ASKS_TO_SEARCH.search(text) or _LIVE.search(text):
        return False
    if _is_sum(text):
        return True
    if _CONVERT_TO.search(text):
        if _HAS_NUMBER.search(text):
            return True  # "convert 74 fahrenheit to celsius"
        # "give me the above temperature in celsius", "and in celsius?": the number is in the chat
        return has_earlier_answer and bool(_REFERS_BACK.search(text) or _SHORT_FOLLOW_UP.match(text))
    return has_earlier_answer and not after_document and bool(_REWORK_EARLIER.search(text))


def skip_needless_research(decision: dict, text: str, has_earlier_answer: bool = True,
                           after_document: bool = False) -> dict:
    """Code correction of the router model's route: research -> chat, multi_step -> document,
    when the message doesn't need the web (see needs_no_web)."""
    intent = decision.get("intent")
    if intent not in ("research", "multi_step") or not needs_no_web(text, has_earlier_answer, after_document):
        return decision
    new = "chat" if intent == "research" else "document"
    reason = f"{decision.get('route_reason', '')} (code: no web search needed, so {new})"
    return {**decision, "intent": new, "route_reason": reason.strip()}
