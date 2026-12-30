"""Clock (no model, no internet): answers "what time / what date is it" from the laptop clock.

The chat model doesn't know the time: on the laptop it said the date was "after 2024", and a
web search for "the time now" listed other cities. So code:

  * spots a time or date question (English, Hindi, Telugu) with patterns that only fire when
    the question IS about the clock ("what is the time complexity of ..." is not);
  * finds a place in it, if any, and maps it to a time zone with the IANA time-zone database
    that ships with Ubuntu (exact, handles daylight saving, works offline);
  * answers in the user's language from the laptop clock.

A place the database doesn't know is left to web research (`ClockQuestion.place_unknown`).
`now_line()` gives every model prompt the real date, so no answer assumes an old year.
"""

from __future__ import annotations

import difflib
import re
import zoneinfo
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, tzinfo

from app.tools.fuzzy import best_match

Now = Callable[[], datetime]


def laptop_now() -> datetime:
    return datetime.now().astimezone()


def now_line(now: Now = laptop_now) -> str:
    """For system prompts: the real date and time, from the laptop clock."""
    t = now()
    return (f"Current date and time (from this laptop's clock): {t:%A, %d %B %Y, %H:%M} "
            f"{t.tzname() or ''}. Use it for anything about today, now, this year or ages.").replace("  ", " ")


# --------------------------------------------------------------------------- places

_PLACES: dict[str, list[tuple[str, str]]] = {
    # India (one time zone)
    **{k: [("India", "Asia/Kolkata")] for k in (
        "india", "hyderabad", "secunderabad", "delhi", "new delhi", "mumbai", "bombay", "bangalore",
        "bengaluru", "chennai", "madras", "kolkata", "calcutta", "pune", "ahmedabad", "jaipur",
        "lucknow", "visakhapatnam", "vizag", "vijayawada", "warangal", "tirupati", "guntur",
        "nellore", "kurnool", "karimnagar", "kochi", "goa", "noida", "gurgaon", "gurugram",
        "हैदराबाद", "दिल्ली", "मुंबई", "भारत", "इंडिया", "बेंगलुरु", "चेन्नई", "कोलकाता",
        "హైదరాబాద్", "హైదరాబాదు", "ఢిల్లీ", "ముంబై", "భారత్", "ఇండియా", "బెంగళూరు", "చెన్నై",
        "విశాఖపట్నం", "వైజాగ్", "విజయవాడ", "వరంగల్", "తిరుపతి")},
    # countries with one zone, and common names that aren't in the database
    **{k: [("United Kingdom", "Europe/London")] for k in ("uk", "england", "britain", "united kingdom", "लंदन", "లండన్")},
    **{k: [("UAE", "Asia/Dubai")] for k in ("uae", "abu dhabi", "दुबई", "దుబాయ్")},
    "japan": [("Japan", "Asia/Tokyo")], "china": [("China", "Asia/Shanghai")],
    "beijing": [("Beijing", "Asia/Shanghai")], "germany": [("Germany", "Europe/Berlin")],
    "france": [("France", "Europe/Paris")], "italy": [("Italy", "Europe/Rome")],
    "spain": [("Spain", "Europe/Madrid")], "netherlands": [("Netherlands", "Europe/Amsterdam")],
    "ireland": [("Ireland", "Europe/Dublin")], "switzerland": [("Switzerland", "Europe/Zurich")],
    "sri lanka": [("Sri Lanka", "Asia/Colombo")], "nepal": [("Nepal", "Asia/Kathmandu")],
    "pakistan": [("Pakistan", "Asia/Karachi")], "bangladesh": [("Bangladesh", "Asia/Dhaka")],
    "saudi arabia": [("Saudi Arabia", "Asia/Riyadh")], "qatar": [("Qatar", "Asia/Qatar")],
    "south korea": [("South Korea", "Asia/Seoul")], "korea": [("South Korea", "Asia/Seoul")],
    "new zealand": [("New Zealand", "Pacific/Auckland")], "malaysia": [("Malaysia", "Asia/Kuala_Lumpur")],
    "thailand": [("Thailand", "Asia/Bangkok")], "philippines": [("Philippines", "Asia/Manila")],
    "south africa": [("South Africa", "Africa/Johannesburg")], "egypt": [("Egypt", "Africa/Cairo")],
    "kenya": [("Kenya", "Africa/Nairobi")], "nigeria": [("Nigeria", "Africa/Lagos")],
    "singapore": [("Singapore", "Asia/Singapore")],
    # US cities that aren't zone names
    **{k: [(k.title(), "America/New_York")] for k in ("washington", "washington dc", "boston", "atlanta", "miami", "new jersey")},
    **{k: [(k.title(), "America/Los_Angeles")] for k in ("san francisco", "seattle", "san jose", "california", "silicon valley")},
    **{k: [(k.title(), "America/Chicago")] for k in ("texas", "dallas", "houston", "austin")},
    # countries with several zones: the main ones
    **{k: [("New York", "America/New_York"), ("Chicago", "America/Chicago"), ("Denver", "America/Denver"),
           ("Los Angeles", "America/Los_Angeles")]
       for k in ("usa", "us", "america", "united states", "अमेरिका", "అమెరికా")},
    "canada": [("Toronto", "America/Toronto"), ("Vancouver", "America/Vancouver")],
    "australia": [("Sydney", "Australia/Sydney"), ("Perth", "Australia/Perth")],
    "russia": [("Moscow", "Europe/Moscow"), ("Yekaterinburg", "Asia/Yekaterinburg"), ("Vladivostok", "Asia/Vladivostok")],
    "brazil": [("São Paulo", "America/Sao_Paulo"), ("Manaus", "America/Manaus")],
    "mexico": [("Mexico City", "America/Mexico_City"), ("Tijuana", "America/Tijuana")],
    "indonesia": [("Jakarta", "Asia/Jakarta"), ("Bali", "Asia/Makassar"), ("Jayapura", "Asia/Jayapura")],
    # continents and regions: a few main zones, west to east
    **{k: [("Accra", "Africa/Accra"), ("Lagos", "Africa/Lagos"), ("Johannesburg", "Africa/Johannesburg"),
           ("Nairobi", "Africa/Nairobi")] for k in ("africa", "अफ्रीका", "अफ़्रीका", "ఆఫ్రికా")},
    **{k: [("London", "Europe/London"), ("Paris", "Europe/Paris"), ("Athens", "Europe/Athens"),
           ("Moscow", "Europe/Moscow")] for k in ("europe", "यूरोप", "యూరప్", "యూరోప్")},
    **{k: [("Dubai", "Asia/Dubai"), ("India", "Asia/Kolkata"), ("Singapore", "Asia/Singapore"),
           ("Tokyo", "Asia/Tokyo")] for k in ("asia", "एशिया", "ఆసియా")},
    "middle east": [("Dubai", "Asia/Dubai"), ("Riyadh", "Asia/Riyadh"), ("Tehran", "Asia/Tehran")],
    "north america": [("New York", "America/New_York"), ("Chicago", "America/Chicago"),
                      ("Denver", "America/Denver"), ("Los Angeles", "America/Los_Angeles")],
    "south america": [("Bogotá", "America/Bogota"), ("São Paulo", "America/Sao_Paulo"),
                      ("Buenos Aires", "America/Argentina/Buenos_Aires")],
    "oceania": [("Sydney", "Australia/Sydney"), ("Auckland", "Pacific/Auckland")],
}


def _zone_index() -> dict[str, list[tuple[str, str]]]:
    """Every city in the time-zone database by its plain name: "new york" -> America/New_York."""
    index: dict[str, list[tuple[str, str]]] = {}
    regions = ("Africa/", "America/", "Asia/", "Atlantic/", "Australia/", "Europe/", "Indian/", "Pacific/")
    for key in zoneinfo.available_timezones():
        if not key.startswith(regions):  # skips old aliases such as Canada/Atlantic, US/Pacific
            continue
        city = key.rsplit("/", 1)[1].replace("_", " ")
        index.setdefault(city.lower(), [(city, key)])
    return index


_ZONES = _zone_index()

_TZ_DIR = "/usr/share/zoneinfo"


def _country_index(tz_dir: str = _TZ_DIR) -> dict[str, list[tuple[str, str]]]:
    """Every country from the time-zone database's own tables (iso3166.tab, zone.tab), e.g.
    "ethiopia" -> Africa/Addis_Ababa. Countries with many zones not in _PLACES get their first
    three. Empty if the tables are missing (the alias table and city names still work)."""
    try:
        with open(f"{tz_dir}/iso3166.tab", encoding="utf-8") as fh:
            names = [ln.rstrip("\n").split("\t", 1) for ln in fh if ln.strip() and not ln.startswith("#")]
        zones: dict[str, list[str]] = {}
        with open(f"{tz_dir}/zone.tab", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip() and not ln.startswith("#"):
                    code, _coords, key, *_ = ln.rstrip("\n").split("\t")
                    zones.setdefault(code, []).append(key)
    except (OSError, ValueError):
        return {}
    index: dict[str, list[tuple[str, str]]] = {}
    for code, name in names:
        keys = zones.get(code, [])[:3]
        if not keys:
            continue
        m = re.match(r"^(.*?)\s*\((.*)\)$", name)   # "Korea (South)", "Britain (UK)"
        variants = [m.group(1), f"{m.group(2)} {m.group(1)}", m.group(2)] if m else [name]
        label = variants[0]
        entries = ([(label, keys[0])] if len(keys) == 1
                   else [(k.rsplit("/", 1)[1].replace("_", " "), k) for k in keys])
        for v in variants:
            index.setdefault(v.lower().replace("&", "and"), entries)
    return index


_COUNTRIES = _country_index()
_ENGLISH_NAMES = [k for t in (_PLACES, _ZONES, _COUNTRIES) for k in t if k.isascii()]


def match_place(text: str) -> tuple[str, list[tuple[str, str]]] | None:
    """(name as known, time zones) for a place, or None. Hindi/Telugu names may have small
    spelling errors from speech recognition ("हईदराबाद" for "हैदराबाद")."""
    # remove punctuation only: \w-based cleaning would also strip Indic vowel signs
    name = re.sub(r"[?!.,;:\"'()।]", " ", text.lower()).replace("\u200c", "")
    name = re.sub(r"\s+", " ", name).strip()
    name = re.sub(r"(లోని|లో)$", "", name).strip()  # Telugu "in" suffix
    for table in (_PLACES, _ZONES, _COUNTRIES):
        if name in table:
            return name, table[name]
    if name.isascii():
        # a typing slip ("hyderbad", "londn") counts only when one known place is very close;
        # "Atlantis" (0.875 to "Atlantic") stays unknown and goes to web research
        close = best_match(name, _ENGLISH_NAMES, cutoff=0.88, min_length=5)
        if close is None:
            return None
        return close, next(t[close] for t in (_PLACES, _ZONES, _COUNTRIES) if close in t)
    native = [k for k in _PLACES if not k.isascii()]
    close = difflib.get_close_matches(name, native, n=1, cutoff=0.8)
    return (close[0], _PLACES[close[0]]) if close else None


def find_place(text: str) -> list[tuple[str, str]] | None:
    found = match_place(text)
    return found[1] if found else None


# --------------------------------------------------------------------------- questions

# English: the clock question itself; whatever follows must be "now", "today" or a place
_EN_ASK = re.compile(
    r"\b(?:what(?:'s|\s+is)?\s+(?:the\s+)?(?:current\s+|local\s+|exact\s+)?(?P<w1>time|date|day)"
    r"(?:\s+(?:is\s+it|it\s+is|today))?"
    r"|what\s+time\s+is\s+it|what\s+day\s+is\s+(?:it|today)|which\s+day\s+is\s+(?:it|today)"
    r"|today'?s\s+date|what\s+is\s+today'?s\s+date"
    r"|(?:current|local)\s+(?P<w2>time|date)|tell\s+me\s+the\s+(?P<w3>time|date)"
    r"|(?:the\s+)?(?P<w4>time|date)\s+(?:right\s+)?now"
    # "let me know / search the (exact) time in X": the tail check below keeps this safe
    r"|\bthe\s+(?:current\s+|exact\s+|local\s+)?(?P<w5>time|date))\b", re.I)
_EN_START = re.compile(r"^\s*(?:please\s+)?(?:the\s+)?(?P<w>time|date)\s+(?:in|at)\s+", re.I)
_EN_TAIL = re.compile(
    r"^(?:(?:right\s+now|now|today|currently|please|there|here|is\s+it|it\s+is)\s*)*"
    r"(?:(?:in|at|for)\s+(?P<place>[\w .'-]+?))?(?:\s+(?:right\s+now|now|today|currently|please))*\s*$", re.I)

_HI = re.compile(r"(कितने\s*बज|(?:समय|टाइम|सम्माई|सामय)\s*(?:क्या|कितना|बता)|क्या\s*(?:समय|टाइम)|"
                 r"(?:आज|अभी)\s*(?:क्या|कौन\s*सा|कौनसा)\s*(?:दिन|तारीख|डेट|वार)|(?:तारीख|डेट)\s*(?:क्या|बता))")
_HI_DATE = re.compile(r"दिन|तारीख|डेट|वार")
_TE = re.compile(r"((?:సమయం|టైం|టైమ్)\s*(?:ఎంత|ఏంటి|ఎంతయ్యింది|చెప్పు)|ఎన్ని\s*గంటలు|"
                 r"(?:ఈ\s*రోజు|ఈరోజు|నేడు)\s*(?:తేదీ|ఏ\s*రోజు|ఏం\s*రోజు|ఏ\s*వారం)|తేదీ\s*(?:ఎంత|ఏమిటి|ఏంటి|చెప్పు))")
_TE_DATE = re.compile(r"తేదీ|రోజు|వారం")


@dataclass
class ClockQuestion:
    language: str                     # en / hi / te
    wants: str                        # time / date
    place: str = ""                   # as the user said it
    zones: list[tuple[str, str]] = field(default_factory=list)  # empty: the laptop's own zone

    @property
    def place_unknown(self) -> bool:
        return bool(self.place) and not self.zones


def _place_in_words(text: str, marker: str) -> str:
    """Indian-language place: the word before में / లో (or a word ending in లో)."""
    # split on spaces: \w doesn't cover Indic vowel signs, so it would cut words apart
    words = [w.strip("?.!,।") for w in text.split()]
    for i, w in enumerate(words):
        if marker == "में" and w == "में" and i:
            return words[i - 1]
        if marker == "లో" and w.endswith("లో") and len(w) > 3:
            return w
    return ""


# "aaj date kya hai", "abhi kitne baje hai", "time entha ayindi": Hindi and Telugu typed in English letters
_ROMAN_TIME = frozenset("time samay samayam baje baja baj waqt wakt gantalu gantala".split())
_ROMAN_DATE = frozenset("date tarikh tareekh taarikh taareekh din vaar thedi tedi roju".split())
_ROMAN_ASK = frozenset("kya kitne kitna kitni kaunsa kaunsi konsa konsi kaun kon batao btao bata btado bolo boliye entha enta enti emiti em cheppu cheppandi".split())
_ROMAN_FILL = frozenset("abhi aaj ab hai h he hain hua huwa hui ho raha rha rahi gaya gya gaye gye ki ka ke ko mein me in the now right please pls bhai yaar bro de do dena mujhe "
                        "zara jara sa si is ippudu eppudu eroju ee ivala ayindi ayyindi avutondi current sahi exact what ist".split())


def _roman_question(text: str) -> ClockQuestion | None:
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) > 10 or not _ROMAN_ASK & set(words) or not (_ROMAN_TIME | _ROMAN_DATE) & set(words):
        return None
    place = " ".join(w for w in words if w not in _ROMAN_TIME | _ROMAN_DATE | _ROMAN_ASK | _ROMAN_FILL)
    if place and match_place(place) is None:
        return None  # "exam ki date kya hai" is about something else
    return ClockQuestion("en", "time" if _ROMAN_TIME & set(words) else "date", place)


def parse_clock_question(text: str) -> ClockQuestion | None:
    """A ClockQuestion if the message asks for the time or date, else None."""
    t = re.sub(r"\s+", " ", text).strip()
    if not t or len(t) > 160:
        return None
    if _TE.search(t):
        place = _place_in_words(t, "లో")
        q = ClockQuestion("te", "date" if _TE_DATE.search(t) and not re.search(r"సమయం|టైం|టైమ్|గంట", t) else "time", place)
    elif _HI.search(t):
        place = _place_in_words(t, "में")
        q = ClockQuestion("hi", "date" if _HI_DATE.search(t) and not re.search(r"समय|टाइम|बज", t) else "time", place)
    else:
        m = _EN_START.match(t)
        if m:
            wants, rest = m.group("w").lower(), "in " + t[m.end():]
        else:
            m = _EN_ASK.search(t)
            if not m:
                q = _roman_question(t)
                if q is not None and q.place and (found := match_place(q.place)):
                    q.place, q.zones = found
                return q
            wants = next(g for g in (m.group("w1"), m.group("w2"), m.group("w3"), m.group("w4"),
                                     m.group("w5"), "time") if g)
            wants = "date" if re.search(r"\b(?:day|date)\b", m.group(0), re.I) else wants.lower()
            rest = t[m.end():]
        rest = re.sub(r"[?.!,]+", " ", rest).strip()
        tail = _EN_TAIL.match(rest)
        if not tail:
            return None  # "what is the time complexity of ...": not a clock question
        place = (tail.group("place") or "").strip()
        if place.lower() in ("my place", "my city", "my location", "here"):
            place = ""
        q = ClockQuestion("en", "date" if wants in ("date", "day") else "time", place)
    if q.place:
        found = match_place(q.place)
        if found:
            q.zones = found[1]
            if not q.place.isascii() or found[0] != q.place.strip().lower():
                q.place = found[0]  # the correct spelling ("hyderbad" -> hyderabad), without the Telugu "లో"
        if not q.zones and q.language != "en":
            q.place = ""  # an unknown word in Hindi/Telugu is more likely a misheard word: use the laptop
    return q


# --------------------------------------------------------------------------- answers

_DAYS = {
    "hi": ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"],
    "te": ["సోమవారం", "మంగళవారం", "బుధవారం", "గురువారం", "శుక్రవారం", "శనివారం", "ఆదివారం"],
}
_MONTHS = {
    "hi": ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"],
    "te": ["జనవరి", "ఫిబ్రవరి", "మార్చి", "ఏప్రిల్", "మే", "జూన్", "జూలై", "ఆగస్టు", "సెప్టెంబరు", "అక్టోబరు", "నవంబరు", "డిసెంబరు"],
}


def _date_words(t: datetime, lang: str) -> str:
    if lang in _DAYS:
        return f"{_DAYS[lang][t.weekday()]}, {t.day} {_MONTHS[lang][t.month - 1]} {t.year}"
    return f"{t:%A}, {t.day} {t:%B %Y}"


def _zone_name(t: datetime, key: str) -> str:
    name = t.tzname() or key
    return f"UTC{name}" if name[:1] in "+-" else name


def _time_words(t: datetime, lang: str) -> str:
    return f"{t:%H:%M}" if lang in _DAYS else f"{t:%I:%M %p}".lstrip("0")


def answer(q: ClockQuestion, now: Now = laptop_now) -> str:
    here = now()
    if not q.zones:
        return _local_answer(q, here)
    if len(q.zones) > 1:
        return _list_answer(q, here)
    city, key = q.zones[0]
    name = q.place.strip()
    if name.isascii():
        name = name.title() if name.islower() else name
    return _place_answer(q, name or city, here.astimezone(zoneinfo.ZoneInfo(key)), key)


def _list_answer(q: ClockQuestion, here: datetime) -> str:
    """Several zones in one short sentence; the date once (per zone only where it differs)."""
    times = [(city, here.astimezone(zoneinfo.ZoneInfo(key))) for city, key in q.zones]
    first = times[0][1]
    items = []
    for city, t in times:
        other_day = "" if t.date() == first.date() else f" ({_date_words(t, q.language).split(',')[0]})"
        items.append(f"{city} {_time_words(t, q.language)}{other_day}")
    day = _date_words(first, q.language).rsplit(" ", 1)[0]  # without the year
    place = q.place.strip()
    if place.isascii():
        place = place.title() if place.islower() else place
    if q.language == "hi":
        return f"{place} के मुख्य टाइम ज़ोन में अभी: {', '.join(items)} ({day})।"
    if q.language == "te":
        return f"{place}\u200cలోని ముఖ్య టైమ్ జోన్లలో ఇప్పుడు: {', '.join(items)} ({day})."
    return f"Right now in {place}'s main time zones: {', '.join(items)} ({day})."


def _local_answer(q: ClockQuestion, t: datetime) -> str:
    when, day = _time_words(t, q.language), _date_words(t, q.language)
    if q.language == "hi":
        return f"अभी समय {when} है, {day}।" if q.wants == "time" else f"आज {day} है।"
    if q.language == "te":
        return f"ఇప్పుడు సమయం {when}, {day}." if q.wants == "time" else f"ఈ రోజు {day}."
    zone = f" ({t.tzname()})" if t.tzname() else ""
    return f"It's {when}{zone} on {day}." if q.wants == "time" else f"Today is {day}."


def _place_answer(q: ClockQuestion, place: str, t: datetime, key: str) -> str:
    when, day = _time_words(t, q.language), _date_words(t, q.language)
    if q.language == "hi":
        return f"{place} में अभी {when} है, {day}।"
    if q.language == "te":
        return f"{place}\u200cలో ఇప్పుడు సమయం {when}, {day}."
    return f"In {place} it's {when} ({_zone_name(t, key)}) on {day}."


SEARCH_NOTE = {
    "en": " (From this laptop's time-zone database, which is exact; web pages often show an old time.)",
    "hi": " (यह लैपटॉप के टाइम-ज़ोन डेटाबेस से है, जो सटीक है।)",
    "te": " (ఇది ల్యాప్‌టాప్‌లోని టైమ్-జోన్ డేటాబేస్ నుండి, ఇది ఖచ్చితమైనది.)",
}
_ASKED_SEARCH = re.compile(r"\b(?:search|google|look\s+up|online|internet|web)\b|सर्च|ఇంటర్నెట్|సెర్చ్", re.I)


def asked_to_search(text: str) -> bool:
    return bool(_ASKED_SEARCH.search(text))


# --------------------------------------------------------------------------- "time and weather"
# Seen as a plan: "what's the time and weather in Hyderabad" went to web research as a whole, so
# the time came from a web page. Now code splits it: the clock answers the time (instant, exact)
# and research gets only the other part ("what is the weather in Hyderabad"). Only these topics
# are split, so "the time and space complexity of quicksort" is left alone.

_TOPICS_EN = (r"weather(?:\s+forecast)?|forecast|temperature|climate|humidity|air\s+quality|aqi|"
              r"rain(?:fall)?|news|headlines")
_W = r"(?P<w>time|date)"
_T = rf"(?P<topic>{_TOPICS_EN})"
_WHEN = re.compile(r"\b(today|tonight|tomorrow|this\s+week|this\s+weekend|right\s+now|now)\b", re.I)
_SPLIT_EN = [
    # "what's the time and weather in Hyderabad", "time and temperature in London today"
    re.compile(rf"^(?P<pre>.*?\b){_W}\s+(?:and|&)\s+(?:the\s+)?{_T}(?P<post>.*)$", re.I),
    # "what is the weather and time in Tokyo"
    re.compile(rf"^(?P<pre>.*?\b){_T}\s+(?:and|&)\s+(?:the\s+)?{_W}(?P<post>.*)$", re.I),
]
# "what is the time in London and the weather there", "... and how is the weather?"
_AND_TOPIC_EN = re.compile(
    rf"^(?P<clock>.+?)\s*,?\s+(?:and|&)\s+(?:(?:also\s+)?(?:what(?:'s|\s+is|\s+about)|how(?:'s|\s+is)|"
    rf"tell\s+me)\s+)?(?:the\s+)?{_T}(?P<post>.*)$", re.I)

_TOPICS_HI = {"मौसम": "मौसम", "वेदर": "मौसम", "तापमान": "तापमान", "टेम्परेचर": "तापमान"}
_TOPICS_TE = {"వాతావరణం": "వాతావరణం", "వెదర్": "వాతావరణం", "ఉష్ణోగ్రత": "ఉష్ణోగ్రత", "టెంపరేచర్": "ఉష్ణోగ్రత"}


@dataclass
class SplitQuestion:
    clock: ClockQuestion       # answered from the laptop clock
    rest: str                  # what web research gets ("" = no place for it: ask the user)
    topic: str                 # "weather", "मौसम", ...


def _rest_en(topic: str, place: str, post: str) -> str:
    topic = re.sub(r"\s+", " ", topic.lower())
    place = place.title() if place.islower() else place
    when = _WHEN.search(post or "")
    when_s = f" {when.group(1).lower()}" if when and when.group(1).lower() not in ("now", "right now") else ""
    if topic in ("news", "headlines"):  # needs no place
        return f"What are the latest news headlines{' in ' + place if place else ''}{when_s or ' today'}?"
    return f"What is the {topic} in {place}{when_s}?" if place else ""


def split_clock_question(text: str) -> SplitQuestion | None:
    """A time/date question joined to a weather (or news) question, split in two, or None.
    None also when the place isn't in the time-zone database: research then gets it all."""
    t = re.sub(r"\s+", " ", text).strip()
    if not t or len(t) > 200:
        return None
    for hi in (True, False):  # Hindi, then Telugu
        topics = _TOPICS_HI if hi else _TOPICS_TE
        found = next((name for word, name in topics.items() if word in t), None)
        clock_word = re.search(r"समय|टाइम|बजे|बज" if hi else r"సమయం|టైం|టైమ్|గంటలు", t)
        if not (found and clock_word):
            continue
        place = _place_in_words(t, "में" if hi else "లో")
        q = parse_clock_question(f"{place} में समय क्या है" if hi else f"{place} సమయం ఎంత")
        if q is None or (place and not q.zones):
            return None
        if hi:
            rest = f"{place} में {found} कैसा है?" if place else ""
        else:
            rest = f"{place} {found} ఎలా ఉంది?" if place else ""
        return SplitQuestion(q, rest, found)

    for pattern in _SPLIT_EN:
        m = pattern.match(t)
        if m:
            q = parse_clock_question(f"{m.group('pre')}{m.group('w')}{m.group('post')}")
            if q is None or q.place_unknown:
                return None
            return SplitQuestion(q, _rest_en(m.group("topic"), q.place, m.group("post")), m.group("topic"))
    m = _AND_TOPIC_EN.match(t)
    if m:
        q = parse_clock_question(m.group("clock"))
        if q is None or q.place_unknown:
            return None
        post = m.group("post")
        place = q.place
        named = re.search(r"\b(?:in|at|for)\s+([\w .'-]+?)\s*(?:today|tomorrow|now)?\s*[?.!]*$", post, re.I)
        if named and not re.fullmatch(r"there|here", named.group(1).strip(), re.I):
            place = named.group(1).strip()  # "... and the weather in Delhi": research Delhi
        return SplitQuestion(q, _rest_en(m.group("topic"), place, post), m.group("topic"))
    return None


NEED_PLACE = {
    "en": " For the {topic}, please tell me the city, for example: weather in Hyderabad.",
    "hi": " {topic} के लिए शहर का नाम बताइए, जैसे: हैदराबाद में मौसम।",
    "te": " {topic} కోసం నగరం పేరు చెప్పండి, ఉదాహరణకు: హైదరాబాద్‌లో వాతావరణం.",
}


__all__ = ["asked_to_search", "SEARCH_NOTE", "ClockQuestion", "parse_clock_question", "answer", "find_place",
           "match_place", "now_line", "laptop_now", "split_clock_question", "SplitQuestion", "NEED_PLACE"]
