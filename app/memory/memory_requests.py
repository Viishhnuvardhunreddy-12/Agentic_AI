"""What does a message ask of the memory? Pure code, no model (Dec 2026).

    "remember that my manager is Ravi"           -> save     manager = Ravi
    "remember that" (after "my manager is Ravi") -> save_previous
    "what do you remember about me?"             -> list
    "forget my manager's name"                   -> forget   manager
    "forget everything about me"                 -> forget_all (asks for approval)
    "what did we discuss about Nipah virus?"     -> search   Nipah virus
    "keep my name as Vishnu"                     -> save     name = Vishnu
    "change my manager to Kumar"                 -> update   manager = Kumar (only if it was saved)
    "remember to call Ravi at 5"                 -> reminder (not possible, said plainly)
    "delete the chat about Nipah"                -> delete_chat (explained: a button, /delete)

Code decides, not the 4B model: a fact is saved only when the user asks for it in so many
words, so a web page, a document or a model's guess can never add one. Wording this doesn't
recognise returns None and the message is handled as before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.graph.routing import _MAKES_SOMETHING, _POLITE, asks_for_file

Action = Literal["save", "save_previous", "update", "fact", "not_saved", "reminder", "list", "forget", "forget_all", "search",
                 "delete_chat"]


@dataclass(frozen=True)
class Fact:
    """"my manager is Ravi" -> label "manager", value "Ravi". Label "" = the user's sentence."""

    label: str
    value: str


@dataclass(frozen=True)
class MemoryRequest:
    action: Action
    facts: tuple[Fact, ...] = ()
    text: str = ""   # forget: which fact; search: the topic
    when: str = ""   # search: "yesterday", "last week", ...


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


_START = r"^\s*" + _POLITE
_END = r"\s*[.!?]*\s*$"

# ---------------------------------------------------------------- facts in a statement
_GREETING = _rx(r"^\s*(?:hi|hello|hey|ok|okay|so|also|and)\b[\s,!.]*")
_MY = r"(?:my|our|mera|meri|mere|मेरा|मेरी|मेरे)"
# "..., my manager is Ravi and I live in Hyderabad": a new clause starts at "my" or "I"
_CLAUSES = _rx(r"\s*(?:[,;.]\s*(?:and\s+|aur\s+)?|\s(?:and|aur|और)\s+)(?=(?:" + _MY + r"|i|i'm|i’m|use|always|never|call\s+me)\s)")
_MY_AGAIN = _rx(r"(,\s*(?:and\s+)?|\sand\s+)(?!(?:my|our|his|her|their|its|the)\s)"
                r"((?:[\w'’-]+\s+)?(?:number|e-?mail|mail|id|phone|mobile|address|age|"
                r"birthday|company|manager|name|city|team|role|designation|department)\s+(?:is|are)\s)")
_LABEL = r"(?P<label>[\w'’&./ -]{1,50}?)"  # "manager/vice president"
_MY_IS = _rx(r"^(?:my|our)\s+" + _LABEL + r"\s+(?:is|are)\s+(?P<value>.+)$")
# only after "keep", "save", "remember", ...: "my name as Vishnu", "my name Vishnu"
_MY_AS = _rx(r"^(?:my|our)\s+" + _LABEL + r"(?:\s+(?:as|to)\s+|\s*[:=]\s*)(?P<value>.+)$")
_MY_NAME = _rx(r"^(?:my|mera|meri|मेरा)\s+(?P<label>(?:[\w'’/-]+\s+){0,3}?(?:name|naam|nam|नाम))\s+(?P<value>.+)$")
_AND_NAME = _rx(r"(,\s*(?:and\s+)?|\sand\s+)(?!my\s)(?=(?:[\w'’/-]+\s+){1,3}?(?:name\s+\w|(?:is|as)\s))")
_MYS = _rx(r"^my\s+(?P<label>name|full\s+name|nickname)['’]s\s+(?P<value>.+)$")
_MERA = _rx(r"^(?:mera|meri|mere|मेरा|मेरी|मेरे)\s+(?P<label>\S+)(?:\s+(?:k[aie]|का|की|के)\s+(?:naam|nam|नाम))?"
            r"\s+(?P<value>.+?)\s+(?:hai|hain|है|हैं)$")
_TELUGU_NAME = _rx(r"^(?:na|naa|నా)\s+(?P<label>peru|పేరు)\s+(?P<value>.+)$")
_LABEL_WORDS = {"naam": "name", "nam": "name", "नाम": "name", "peru": "name", "పేరు": "name"}
# "keep my name as the title", "add my name at the end", "keep my name private": about a text
_NOT_A_NAME = _rx(r"^(?:the|an?|it|is|are|as|this|that|in|on|at|to|for|of|out|off|and|or|with|from|first|last|"
                  r"below|above|again|too|also|only|same|there|here|everywhere|blank|empty|private|secret|hidden|"
                  r"confidential|safe|anonymous|short|planned|please)\b|\b(?:in|on|to|at|of)\s+(?:the|this|that|it)\b")
# "my manager is on leave": that isn't who the manager is, so it stays a sentence
_NOT_A_VALUE = _rx(r"^(?:on|in|at|not|very|going|coming|leaving|always|never|from|also|now|so|too|away|"
                   r"back|here|there|because|about|the\s+one|"
                   # "mera naam kya hai" asks for the name, it doesn't tell it
                   r"what|who|which|where|when|kya|kaun|kahan|kab|kaise|enti|emiti|evaru)\b|"
                   r"^(?:क्या|कौन|कहाँ|कब|कैसे|ఏమిటి|ఏంటి|ఎవరు)")
_I = _rx(r"^(?:i|i'm|i’m|im|i've|i’ve|we|we're|my|our|main|mai|mujhe|मैं|मुझे|nenu|నేను)\s+\S")
_VERB = _rx(r"\b(?:is|are|was|were|am|has|have|had|likes?|loves?|hates?|prefers?|wants?|needs?|lives?|"
            r"works?|uses?|speaks?|should|must|will|can|always|never|hai|hain|hoon)\b|['’](?:s|m|re)\s|है")
_CALL_ME = _rx(r"^call\s+me\s+(?!(?:at|on|in|back|later|tomorrow|today|tonight|now|soon|when|if|after|before|an?|"
               r"the|once|maybe|asap|up|by|from)\b)[^\W\d_]+(?:\s+[^\W\d_]+){0,2}$")
_OWN_NAME_KINDS = ("full", "first", "last", "middle", "nick", "user", "pet", "sur", "family")
_NOT_A_PERSONS_NAME = _rx(r"\b(?:user|file|domain|host|screen|login|network|wifi)[ -]?name$")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().strip("\"'“”").rstrip(" .!,;").strip()


def clean_label(label: str) -> str:
    """"manager's name" and "manager" are the same entry."""
    label = _clean(label)
    label = _LABEL_WORDS.get(label.lower(), label)
    m = re.match(r"^(.+?)(['’]s)?\s+name$", label, re.I)
    if m and (m.group(2) or m.group(1).lower() not in _OWN_NAME_KINDS):
        label = m.group(1)
    return label


def as_a_name(value: str) -> str:
    """"viishhnu vardhun" -> "Viishhnu Vardhun": names are often typed without capitals."""
    if value != value.lower() or not re.fullmatch(r"[a-z][a-z.'’ -]*", value):
        return value
    return re.sub(r"(?<![a-z'’])[a-z]", lambda m: m.group().upper(), value)


def _labels(label: str) -> list[str]:
    """"manager/vice president name" is one person with two entries: asking for either finds it."""
    parts = [clean_label(p) for p in clean_label(label).split("/")]
    return parts if 1 < len(parts) <= 3 and all(len(p) >= 2 for p in parts) else [clean_label(label)]


def _clause_facts(clause: str, asked: bool = False) -> list[Fact]:
    """The entries of one clause. `asked`: the message says to keep it, so "my name as Vishnu"
    and "my name Vishnu" count too."""
    for pattern in (_MY_IS, _MYS, _MERA, _TELUGU_NAME, *((_MY_AS, _MY_NAME) if asked else ())):
        m = pattern.match(clause)
        if not m:
            continue
        value = _clean(re.sub(r"^(?:called|named)\s+", "", m.group("value"), flags=re.I))
        if not value or _NOT_A_VALUE.match(value) or len(value.split()) > 8:
            return []
        if pattern in (_MY_AS, _MY_NAME) and _NOT_A_NAME.search(value):
            return []
        label = m.group("label").strip()
        if re.search(r"(?:name|naam|nam|नाम)$", label, re.I) and not _NOT_A_PERSONS_NAME.search(label):
            value = as_a_name(value)
        return [Fact(one, value) for one in _labels(label)]
    return []


def _clauses(statement: str, asked: bool = False) -> list[str]:
    text = _clean(_GREETING.sub("", statement))
    if asked:  # "my name Vishnu and manager name Ravi"
        text = _AND_NAME.sub(r"\1my ", text)
    elif _MY_IS.match(text):  # "my email is x and phone number is y"
        text = _MY_AGAIN.sub(r"\1my \2", text)
    if not text or statement.rstrip().endswith("?"):
        return []
    return [c for c in (_clean(c) for c in _CLAUSES.split(text)) if c]


def parse_facts(statement: str, *, loose: bool = False) -> list[Fact]:
    """The facts in a statement: "my X is Y" as X = Y, other statements about the user as their
    own sentence. `loose` (after "remember that ...") also takes "Ravi is on leave on Fridays"."""
    facts: list[Fact] = []
    for clause in _clauses(statement):
        found = _clause_facts(clause)
        if not found and (_I.match(clause) or _CALL_ME.match(clause) or (loose and _VERB.search(clause))):
            found = [Fact("", clause)]
        facts += found
    return facts


def stated_facts(text: str) -> list[Fact]:
    """What a message says about the user, whether or not it asks to keep it."""
    return parse_facts(re.sub(r"\s+", " ", text))


# what people tell about themselves to be known by; "my code is broken" is a problem to solve
ABOUT_THE_USER = frozenset(("name", "full name", "nickname", "manager", "boss", "vice president", "vp", "team lead",
                            "company", "designation", "job title", "team", "department", "email", "email id",
                            "email address", "phone number", "mobile number", "address", "birthday"))


def only_facts(text: str) -> bool:
    """True when the message does nothing but tell who the user is: "my name is X and my manager is Y"."""
    def tells(clause: str) -> bool:
        return bool(_CALL_ME.match(clause)) or any(
            f.label.lower() in ABOUT_THE_USER or re.search(r"\bname\s+is\s", clause, re.I)
            for f in _clause_facts(clause))

    clauses = _clauses(re.sub(r"\s+", " ", text))
    return bool(clauses) and all(map(tells, clauses))


_SECRET = _rx(
    r"\b(?:passwords?|passcode|passwd|otp|cvv|(?:api|secret|private|access)\s*key|(?:access|auth|api)\s+token)\b|"
    r"\bcard\s+(?:number|no)\b|\b(?:atm|bank|card|upi|sim)\s+pin\b(?!\s*code)|"
    r"\bpin\b(?:\s+(?:number|no))?\s*(?:is|=|:)|"
    r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def is_secret(text: str) -> bool:
    """Passwords, PINs, card numbers, one-time codes and API keys: never saved as a fact. A
    "pin code" is a postal code in India, so that one is fine."""
    return bool(_SECRET.search(text))


# ---------------------------------------------------------------- remember
_YAAD = (r"(?:yaad\s+(?:rakhna|rakho|rakhiye|rakh\s*lo|rakh)|याद\s+(?:रखना|रखो|रखिए|रखिये|रख\s+लो|रख)|"
         r"gurtu\s*(?:pettuko|pettukondi|unchuko|unchukondi)|గుర్తు\s*(?:పెట్టుకో|పెట్టుకోండి|ఉంచుకో|ంచుకో))")
_REMEMBER = _rx(_START + r"(?:remember|keep\s+in\s+mind|memori[sz]e|(?P<dont>(?:don['’]?t|do\s+not)\s+forget))\b"
                r"[\s,:]*(?P<rest>.*)$")
_YAAD_FIRST = _rx(_START + _YAAD + r"[\s,:]*(?:(?:ki|कि|that)\s+)?(?P<rest>.*)$")
_YAAD_LAST = _rx(r"^\s*(?P<rest>.+?)[\s,]+(?:(?:ye|yeh|isko|ise|ani|అని)\s+)?" + _YAAD + _END)
_POINTS_BACK = _rx(r"^(?:that|this|it|ye|yeh|isko|ise)?(?:\s+(?:please|pls|for\s+me|too|also))*" + _END)
# "remember my name", "remember my manager name", but not "remember my name Vishnu"
_ONLY_NAMED = _rx(r"^(?:my|mera|meri|मेरा|मेरी)\s+(?!.*(?:\d|\b(?:is|are|hai)\b))(?!(?:name|naam|nam|नाम)\s+(?!please|pls)\S)"
                  r"\S+(?:\s+\S+)?" + _END)
_LEAD = _rx(r"^(?:the\s+fact\s+that|that|this)\b[\s,:]*")
_PREFERENCE = _rx(r"^to\s+(?=(?:always|never|not|call\s+me|address\s+me|reply|respond|answer|use|keep)\b)")
_REMEMBER_LAST = _rx(r"^\s*(?P<rest>.+?)[\s,.;]+(?:(?:and|so)\s+)?" + _POLITE + r"remember\s+(?:that|this|it)" + _END)
# "keep my name as Vishnu": every clause must be a fact, else it is about something else
_KEEP = _rx(_START + r"(?:keep|save|store|remember|record|register|note(?:\s+down)?|write\s+down)\s+(?:that\s+)?(?P<rest>my\s.+)$")
_FROM_NOW = _rx(_START + r"(?:from\s+now\s+on(?:wards)?|always)[\s,]+(?P<rest>(?:my|call\s+me)\s.+)$")
# "add my name as Vishnu" may be about an email: only with "... to your memory" or "from now on"
_CHANGE = _rx(_START + r"(?:add|set|put|use|take|update|change|correct)\s+(?P<rest>my\s.+)$")
_FOR_LATER = _rx(r"[\s,]+(?:from\s+now\s+on(?:wards)?|always|forever|permanently|(?:in|to|into)\s+(?:your\s+|the\s+)?memory|"
                 r"(?:in|for)\s+(?:(?:the|my|your|our|any)\s+)?(?:all|every|future|new|upcoming|next)\b[\w\s]{0,40})$")
_FORMAT = _rx(r"\b(?:pdf|docx?|word|xlsx|excel|md|markdown|txt|text|file|document|draft)\b")
_NOTE_THAT = _rx(_START + r"(?:note|save|store)\s+that\s+(?P<rest>(?:my|i|i'm)\s.+)$")
_REMIND = _rx(_START + r"(?:set\s+(?:a|an)\s+(?:reminder|alarm)|remind\s+me\s+(?:to|about|at|on|in|that|tomorrow))\b")


def _keep(text: str) -> MemoryRequest | None:
    """"keep my name as Vishnu and my manager name as Ravi", "change my manager to Kumar"."""
    asks, changes = _KEEP.match(text) or _FROM_NOW.match(text), _CHANGE.match(text)
    m = asks or changes
    if not m or _FORMAT.search(text):  # "save my essay as essay.pdf"
        return None
    rest = re.sub(r"[\s.!?]+$|[\s,]+(?:please|pls)$", "", m.group("rest"), flags=re.I)
    for_later = _FOR_LATER.search(rest)
    rest = _FOR_LATER.sub("", rest)
    facts: list[Fact] = []
    for clause in _clauses(rest, asked=True):
        found = _clause_facts(clause, asked=True) or ([Fact("", clause)] if _CALL_ME.match(clause) else [])
        if not found:
            return None
        facts += found
    if not facts:
        return None
    return MemoryRequest("save" if asks or for_later else "update", tuple(facts))


def _remember(text: str) -> MemoryRequest | None:
    kept = _keep(text)
    if kept is not None:
        return kept
    m = _REMEMBER_LAST.match(text) or _NOTE_THAT.match(text)
    if m and not _REMEMBER.match(text):
        facts = parse_facts(m.group("rest"))
        return MemoryRequest("save", tuple(facts)) if facts and not asks_for_file(text) else None
    m = _REMEMBER.match(text) or _YAAD_FIRST.match(text) or _YAAD_LAST.match(text)
    if not m:
        return MemoryRequest("reminder") if _REMIND.match(text) else None
    rest = m.group("rest").strip()
    dont_forget = bool(m.groupdict().get("dont"))
    if _POINTS_BACK.match(rest):
        return None if dont_forget and not rest else MemoryRequest("save_previous")
    if rest.endswith("?"):
        return None
    if _ONLY_NAMED.match(rest):
        return MemoryRequest("save_previous")  # "remember my name": what it is was said before
    if re.match(r"to\s", rest, re.I) and not _PREFERENCE.match(rest):
        # "don't forget to add the sources" is about the task at hand, not a reminder
        return None if dont_forget or asks_for_file(rest) else MemoryRequest("reminder")
    if _PREFERENCE.match(rest):
        return MemoryRequest("save", (Fact("", _clean(_PREFERENCE.sub("", rest))),))
    said = _LEAD.sub("", rest)
    facts = parse_facts(said, loose=True)
    if not any(f.label for f in facts):  # "mera naam Vishnu yaad rakho", "remember my name Vishnu"
        facts = [f for c in _clauses(said, asked=True) for f in _clause_facts(c, asked=True)] or facts
    return MemoryRequest("save", tuple(facts)) if facts else None


# ---------------------------------------------------------------- list and forget
_ABOUT_ME = r"(?:\s+about\s+(?:me|myself))"
_YOU_KNOW = r"(?:that\s+)?you(?:['’]ve|\s+have)?\s+(?:remember(?:ed)?|know|saved|stored)"
_LIST = _rx(
    _START + r"(?:what\s+(?:all\s+)?do\s+you\s+(?:remember" + _ABOUT_ME + r"?|know" + _ABOUT_ME + r")|"
    r"what\s+have\s+you\s+(?:saved|remembered|stored)" + _ABOUT_ME + r"?|"
    r"(?:show|list|tell|give)\s+(?:me\s+)?(?:what|everything|all)\s+" + _YOU_KNOW + _ABOUT_ME + r"?|"
    r"(?:show|list|give)\s+(?:me\s+)?(?:all\s+)?(?:my|the|your)?\s*(?:saved\s+|stored\s+)?(?:facts|memory|memories)"
    + _ABOUT_ME + r"?|"
    r"(?:(?:tumhe|tumhein|aapko|tujhe)\s+)?mere\s+baa?re\s+(?:me|mein|mai)\s+kya(?:\s+kya)?\s+(?:yaad|pata)\s+hai)"
    + _END)
_FORGET_ALL = _rx(
    _START + r"(?:forget\s+(?:everything|all(?:\s+of\s+it)?)(?:\s+" + _YOU_KNOW + r")?" + _ABOUT_ME + r"?|"
    r"(?:forget|delete|clear|erase|remove)\s+(?:all\s+)?(?:of\s+)?(?:my|the|your)\s+(?:saved\s+)?(?:facts|memory|memories)|"
    r"(?:delete|clear|erase|remove)\s+(?:everything|all)\s+" + _YOU_KNOW + _ABOUT_ME + r"?|"
    r"(?:mere\s+baa?re\s+(?:me|mein)\s+)?sab\s+(?:kuch\s+)?bhool\s+ja(?:o|iye))" + _END)
_FORGET = _rx(_START + r"(?:forget|stop\s+remembering)\s+(?P<that>that\s+)?(?P<rest>.+)$")
_FORGET_MY = _rx(r"^(?:about\s+)?my\s+(?!(?:last|previous|earlier|first|above)\b)(?P<label>[\w'’ -]{1,60}?)" + _END)
_FROM_MEMORY = _rx(_START + r"(?:delete|remove|erase)\s+(?:my\s+)?(?P<label>.+?)\s+from\s+(?:your\s+)?memory" + _END)
_BHOOL = _rx(r"^\s*(?:mera|meri|mere)\s+(?P<label>.+?)\s+bhool\s+ja(?:o|iye)" + _END)


def _forget(text: str) -> MemoryRequest | None:
    if _FORGET_ALL.match(text):
        return MemoryRequest("forget_all")
    m = _FROM_MEMORY.match(text) or _BHOOL.match(text)
    if m:
        return MemoryRequest("forget", text=clean_label(m.group("label")))
    m = _FORGET.match(text)
    if not m:
        return None
    rest = m.group("rest")
    if m.group("that"):  # "forget that my manager is Ravi"
        facts = parse_facts(rest, loose=True)
        return MemoryRequest("forget", text=facts[0].label or facts[0].value) if facts else None
    mine = _FORGET_MY.match(rest)
    return MemoryRequest("forget", text=clean_label(mine.group("label"))) if mine else None


# ---------------------------------------------------------------- old chats
_CHAT = r"(?:chat\s+history|chats?|conversations?|discussions?)"
_OLD = r"(?:(?:old|past|previous|earlier|saved|other|recent)\s+)?"
_TALKED = (r"(?:talk(?:ed)?(?:\s+about)?|discuss(?:ed)?(?:\s+about)?|chat(?:ted)?\s+about|sp(?:oke|eak|oken)\s+about|"
           r"ask(?:ed)?(?:\s+you)?(?:\s+about)?)")
_REMEMBERING = r"(?:(?:do\s+you\s+)?remember|remind\s+me|tell\s+me|find|show\s+me)"
_TOPIC = r"(?:\s+(?P<topic>.+?))?" + _END
_SEARCHES = tuple(_rx(p) for p in (
    # "what did we discuss about X", "do you remember what we talked about", "remind me what we ..."
    _START + r"what\s+(?:all\s+)?(?:did|have|had)\s+(?:we|i)\s+" + _TALKED + _TOPIC,
    _START + r"what\s+were\s+we\s+(?:talking\s+about|discussing)" + _TOPIC,
    _START + _REMEMBERING + r"\s+(?:what|when)\s+(?:we|i)\s+(?:had\s+)?" + _TALKED + _TOPIC,
    # "do you remember our chat about X", "remember that conversation about X"
    _START + _REMEMBERING + r"\s+(?:our|the|that|my)\s+" + _OLD + _CHAT +
    r"\s+(?:about|on|where\s+(?:we|i)\s+" + _TALKED + r")" + _TOPIC,
    _START + r"which\s+" + _CHAT + r"\s+(?:was|is|were|had|has|did\s+we\s+" + _TALKED + r"|mention(?:s|ed))"
    r"(?:\s+about)?" + _TOPIC,
    _START + r"when\s+did\s+(?:we|i)\s+(?:last\s+)?" + _TALKED + _TOPIC,
    _START + r"(?:did|have)\s+(?:we|i)\s+(?:ever\s+|already\s+)?" + _TALKED + _TOPIC,
    # "what did you tell me about X last time": without "last time" it is about this chat
    _START + r"what\s+did\s+you\s+(?:tell\s+me|say)\s+about\s+(?P<topic>.+?)\s+"
    r"(?:last\s+time|earlier|before|the\s+other\s+day|in\s+(?:an?|the|our)\s+(?:old|earlier|previous|last)\s+" + _CHAT + r")" + _END,
    _START + r"(?:(?:hum(?:ne|log)?|hamne)\s+)?(?P<topic>.+?)\s+ke\s+baa?re\s+(?:me|mein|mai)\s+(?:kya\s+)?"
    r"(?:baat(?:ein)?|discuss|charcha)\s+(?:ki|kiya|hui|hua)(?:\s+(?:thi|tha))?" + _END,
))
# "search my old chats for X", "find the chat where we talked about X", "show my chats", but not
# "find the chat apps for Linux": after "chat" comes a joining word, a time, or nothing
_LOOK_IN = _START + r"(?:search|find|look|check|show|list|open)\s+(?:me\s+)?(?:in\s+|through\s+|for\s+)?(?:all\s+)?"
_MY_CHATS = _rx(
    _LOOK_IN + r"(?:(?:my|our|the|that)\s+" + _OLD + r"|(?:of\s+)?(?:old|past|previous|earlier)\s+)" + _CHAT +
    r"(?:\s+(?:(?:where|in\s+which|when)\s+(?:we|i)\s+" + _TALKED + r"|about|for|on|regarding|from|with|of)"
    r"(?=\s)|(?=\s+(?:today|yesterday|this|last)\b)|(?=\s*[.!?]*\s*$))" + _TOPIC)
_DAYS_CHATS = _rx(_LOOK_IN + r"(?P<when>today|yesterday|last\s+week)['’]?s?\s+" + _CHAT + _END)
_WHEN = _rx(r"(?:^|\s+)(?:from\s+|on\s+|in\s+|during\s+)?(?P<when>today|yesterday|(?:this|last)\s+(?:week|month))$")
_TAIL = _rx(r"[\s,]+(?:before|earlier|last\s+time|again|previously|in\s+the\s+past|already|please)$")
_HEAD = _rx(r"^(?:(?:about|regarding|on|for|the|an?|our)\s+)+")
_DELETE_CHAT = _rx(_START + r"(?:delete|remove|erase|clear)\s+(?:all\s+)?(?:of\s+)?(?:(?:my|our|the|this|that|these)\s+)?"
                   r"(?:last\s+)?" + _OLD + r"(?:" + _CHAT + r"|chat\s+history)\b|^/delete\b")
_LIST_COMMAND = _rx(r"^/memory" + _END)  # the terminal's commands, typed on the web page


def _search(text: str) -> MemoryRequest | None:
    if _MAKES_SOMETHING.search(text) and asks_for_file(text):
        return None  # "...and put it in a PDF": a document request
    m = _DAYS_CHATS.match(text)
    if m:
        return MemoryRequest("search", when=re.sub(r"\s+", " ", m.group("when").lower()))
    for pattern in (_MY_CHATS, *_SEARCHES):
        m = pattern.match(text)
        if not m:
            continue
        topic = _clean(m.group("topic") or "")
        when = ""
        for _ in range(3):  # "... about X before yesterday": peel the ends
            topic = _TAIL.sub("", topic)
            w = _WHEN.search(topic)
            if w and not when:
                when, topic = re.sub(r"\s+", " ", w.group("when").lower()), topic[:w.start()]
        topic = _clean(_HEAD.sub("", topic))
        if not topic and not when and pattern is not _MY_CHATS:
            return None  # "what did we discuss?": this conversation, which the chat model has
        return MemoryRequest("search", text=topic, when=when)
    return None


def parse_memory_request(text: str) -> MemoryRequest | None:
    """The memory request in the user's message, or None (then it is handled as usual)."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    found = _forget(text)
    if found is None and _DELETE_CHAT.match(text) and not asks_for_file(text):
        found = MemoryRequest("delete_chat")
    if found is None and (_LIST.match(text) or _LIST_COMMAND.match(text)):
        found = MemoryRequest("list")
    return found or _search(text) or _remember(text)
