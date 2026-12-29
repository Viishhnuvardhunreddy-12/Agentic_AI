"""Dates that don't fit their weekday, corrected by the calendar (no model).

The laptop's model, run in the cloud session on Tuesday 29 December 2026, wrote "leave on Friday, 30
December 2026" (a Wednesday). With the dates of the coming days in its prompt it still wrote "Friday,
31 December". An email with a wrong date is worse than none, so code checks every weekday + date.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
# the same days in Telugu and Hindi, Monday first
TELUGU_DAYS = ("సోమవారం", "మంగళవారం", "బుధవారం", "గురువారం", "శుక్రవారం", "శనివారం", "ఆదివారం")
_HINDI_DAYS = ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार")
_W, _M = "|".join(DAYS), "|".join(_MONTHS)
_NUM = r"(?P<{0}>\d{{1,2}})(?P<{0}s>st|nd|rd|th)?"
_YEAR = r"(?P<year>,?\s+\d{4})?"
_GAP = r"(?P<gap>,?\s+(?:the\s+)?|\s*\()"
# "Friday, 30 December 2026", "Sunday (2 January)", "Sunday, January 2, 2027"
_ONE = re.compile(rf"\b(?P<w>{_W}){_GAP}(?:{_NUM.format('d')}\s+(?:of\s+)?(?P<m>{_M})|(?P<m2>{_M})\s+{_NUM.format('d2')})\b{_YEAR}")
# "Monday and Tuesday, 1st & 2nd January 2027", "Monday to Tuesday, 3–4 January"
_TWO = re.compile(rf"\b(?P<w>{_W})(?P<join>\s+(?:and|&|to)\s+|\s*[–-]\s*)(?P<w2>{_W}){_GAP}{_NUM.format('d')}(?P<amp>\s+(?:and|&|to)\s+|\s*[–-]\s*){_NUM.format('d2')}\s+(?P<m>{_M})\b{_YEAR}")
_NEAR = timedelta(days=31)
_PLAIN = re.compile(rf"\b(?P<d>\d{{1,2}})(?P<ds>st|nd|rd|th)?\s+(?P<m>{_M})(?P<year>,?\s+\d{{4}})?\b")


def _suffix(day: int, wanted: str | None) -> str:
    if not wanted:
        return ""
    return "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


class WeekdayFixer:
    """Call it with the text, or with one sentence after the other. `asked`: the user's message. A
    weekday the user named counts (the coming one); otherwise the date counts and its weekday is put
    right."""

    def __init__(self, asked: str, today: date) -> None:
        self.today = today
        self.next_week = bool(re.search(r"\bnext\s+week\b", asked, re.I))
        self.named = {d for i, d in enumerate(DAYS) if re.search(rf"\b{d}\b", asked, re.I)
                      or TELUGU_DAYS[i] in asked or _HINDI_DAYS[i] in asked}
        self.said = False  # the day the user named is in the text already
        self.given = {(int(m["d"]), m["m"].lower()) for m in _PLAIN.finditer(re.sub(r"\b[a-z]", lambda c: c[0].upper(), asked))}
        self.moved: dict[date, date] = {}  # a wrong date -> the right one, for the sentences after it

    def _date(self, day: str, month: str, year: str | None) -> date | None:
        """The date meant; without a year the one nearest to today."""
        number = _MONTHS.index(month) + 1
        years = [int(year.strip(" ,"))] if year else [self.today.year - 1, self.today.year, self.today.year + 1]
        found = []
        for y in years:
            try:
                found.append(date(y, number, int(day)))
            except ValueError:  # 31 February
                continue
        return min(found, key=lambda d: abs(d - self.today)) if found else None

    def _coming(self, weekday: str) -> date:
        if self.next_week:
            monday = self.today + timedelta(days=7 - self.today.weekday())
            return monday + timedelta(days=DAYS.index(weekday))
        return self.today + timedelta(days=(DAYS.index(weekday) - self.today.weekday()) % 7 or 7)

    def _user_means_the_weekday(self, weekday: str, written: date) -> bool:
        return weekday in self.named and (written.day, _MONTHS[written.month - 1].lower()) not in self.given

    def _one(self, m: re.Match[str]) -> str:
        month, day, suffix = (m["m"], m["d"], m["ds"]) if m["m"] else (m["m2"], m["d2"], m["d2s"])
        written = self._date(day, month, m["year"])
        if written is None or DAYS[written.weekday()] == m["w"]:
            return m.group()
        if not self._user_means_the_weekday(m["w"], written):
            return DAYS[written.weekday()] + m.group()[len(m["w"]):]
        right = self._coming(m["w"])
        if abs(written - right) > _NEAR:
            return m.group()  # some other Friday, years ago: not the one the user means
        self.moved[written] = right
        number, name = f"{right.day}{_suffix(right.day, suffix)}", _MONTHS[right.month - 1]
        year = re.sub(r"\d{4}", str(right.year), m["year"]) if m["year"] else ""
        return f"{m['w']}{m['gap']}" + (f"{number} {name}" if m["m"] else f"{name} {number}") + year

    def _two(self, m: re.Match[str]) -> str:
        first, second = self._date(m["d"], m["m"], m["year"]), self._date(m["d2"], m["m"], m["year"])
        if first is None or second is None or (DAYS[first.weekday()], DAYS[second.weekday()]) == (m["w"], m["w2"]):
            return m.group()
        if not (self._user_means_the_weekday(m["w"], first) and self._user_means_the_weekday(m["w2"], second)):
            return m.group()
        a, b = self._coming(m["w"]), self._coming(m["w2"])
        if abs(first - a) > _NEAR:
            return m.group()
        self.moved |= {first: a, second: b}
        if a.month != b.month:
            say = [f"{w}, {d.day}{_suffix(d.day, m['ds'])} {d:%B}" + (f" {d.year}" if m["year"] else "") for w, d in ((m["w"], a), (m["w2"], b))]
            return m["join"].join(say)
        year = re.sub(r"\d{4}", str(b.year), m["year"]) if m["year"] else ""
        return (f"{m['w']}{m['join']}{m['w2']}{m['gap']}{a.day}{_suffix(a.day, m['ds'])}{m['amp']}"
                f"{b.day}{_suffix(b.day, m['d2s'])} {b:%B}{year}")

    def _plain(self, m: re.Match[str]) -> str:
        right = self.moved.get(self._date(m["d"], m["m"], m["year"]))
        if right is None:
            return m.group()
        year = re.sub(r"\d{4}", str(right.year), m["year"]) if m["year"] else ""
        return f"{right.day}{_suffix(right.day, m['ds'])} {right:%B}{year}"

    def _day_name(self, text: str) -> str:
        """"Sunday" became "శనివారం" (Saturday) in the invitation of a real model. Only when the user
        named one day, and the text has one other day and not (yet) the right one."""
        if len(self.named) != 1:
            return text
        right = DAYS.index(next(iter(self.named)))
        for names in (TELUGU_DAYS, _HINDI_DAYS):
            found = [name for name in names if name in text]
            if names[right] in found:
                self.said = True
            elif len(found) == 1 and not self.said:
                text = text.replace(found[0], names[right])
        return text

    def __call__(self, text: str) -> str:
        text = self._day_name(text)
        if self.moved:
            text = _PLAIN.sub(self._plain, text) if not _ONE.search(text) else text
        return _ONE.sub(self._one, _TWO.sub(self._two, text))
