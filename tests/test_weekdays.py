"""Dates that don't fit their weekday (real model, 29 Dec 2026, a Tuesday). It wrote "Friday, 30
December 2026" and, with the coming dates in its prompt, "Friday, 31 December 2026"."""

from __future__ import annotations

from datetime import date

import pytest

from app.tools.weekdays import WeekdayFixer

TODAY = date(2026, 12, 29)


def fix(text, asked):
    return WeekdayFixer(asked, TODAY)(text)


@pytest.mark.parametrize("asked,text,expected", [
    # what the user said counts: "on Friday" = the coming Friday
    ("leave on Friday", "leave on Friday, 30 December 2026.", "leave on Friday, 1 January 2027."),
    ("leave on friday", "Leave on Friday, 31 December 2026, to attend", "Leave on Friday, 1 January 2027, to attend"),
    ("leave for monday and tuesday", "for Monday, 1st January 2027, and Tuesday, 2nd January 2027, to",
     "for Monday, 4th January 2027, and Tuesday, 5th January 2027, to"),
    ("leave for monday and tuesday", "Leave – Monday and Tuesday, 1st & 2nd January 2027", "Leave – Monday and Tuesday, 4th & 5th January 2027"),
    ("leave email for monday and tuesday", "Leave Request – Monday and Tuesday, 3rd–4th January 2027",
     "Leave Request – Monday and Tuesday, 4th–5th January 2027"),
    ("leave from monday to tuesday", "Monday to Tuesday, 3 - 4 January 2027", "Monday to Tuesday, 4 - 5 January 2027"),
    ("leave on thursday and friday", "Thursday and Friday, 1 and 2 January 2027", "Thursday, 31 December 2026 and Friday, 1 January 2027"),
    ("meet on sunday", "on Sunday, January 2, 2027 at 7", "on Sunday, January 3, 2027 at 7"),
    ("meet on sunday", "on Sunday (2 January) at 7", "on Sunday (3 January) at 7"),
    ("meeting on monday next week", "Monday, 11 January 2027", "Monday, 11 January 2027"),  # it fits: untouched
    ("lunch next week on tuesday", "Tuesday, 6 January 2027", "Tuesday, 5 January 2027"),
    # the user gave the date: then the weekday is what is wrong
    ("leave on 30 December", "on Friday, 30 December 2026", "on Wednesday, 30 December 2026"),
    ("what day was 15 August 1947?", "It was a Saturday, 15 August 1947.", "It was a Friday, 15 August 1947."),
    ("write a leave email", "on Monday, 31 December 2026", "on Thursday, 31 December 2026"),
])
def test_the_calendar_wins(asked, text, expected):
    assert fix(text, asked) == expected


@pytest.mark.parametrize("text", [
    "on Friday, 1 January 2027", "It was Friday, 15 August 1947.", "See you on Friday.", "30 December 2026", "Friday the 13th",
    "Friday, 31 February 2027", "Monday 12 people came",
    "Black Friday, 25 November 2023, was busy",  # far away: not the Friday the user means, so left alone
])
def test_right_or_unclear_dates_stay(text):
    assert fix(text, "leave on friday") == text


def test_a_corrected_date_is_corrected_everywhere_after():
    f = WeekdayFixer("leave on Friday", TODAY)
    assert f("Subject: Leave on Friday, 31 December 2026\n\n") == "Subject: Leave on Friday, 1 January 2027\n\n"
    assert f("I will be back after 31 December 2026.") == "I will be back after 1 January 2027."
    assert WeekdayFixer("x", TODAY)("after 31 December 2026") == "after 31 December 2026"


# ---------------------------------------------------------------- weekday names in Telugu and Hindi
@pytest.mark.parametrize("asked,text,expected", [
    # the real Gemma 4: asked for Sunday, it invited for Saturday night
    ("invite his family for dinner on Sunday in Telugu", "శనివారం రాత్రి భోజన ఆహ్వానం", "ఆదివారం రాత్రి భోజన ఆహ్వానం"),
    ("write in telugu: leave on friday", "నాకు గురువారం సెలవు కావాలి.", "నాకు శుక్రవారం సెలవు కావాలి."),
    ("dinner on sunday, in hindi", "शनिवार को खाने पर आइए।", "रविवार को खाने पर आइए।"),
    ("ఆదివారం భోజనానికి పిలువు", "శనివారం రండి.", "ఆదివారం రండి."),
])
def test_the_weekday_the_user_said_also_in_telugu_and_hindi(asked, text, expected):
    assert fix(text, asked) == expected


def test_other_weekdays_that_may_be_meant_stay():
    assert fix("ఆదివారం రండి.", "dinner on sunday") == "ఆదివారం రండి."
    assert fix("శనివారం కాదు, ఆదివారం రండి.", "dinner on sunday") == "శనివారం కాదు, ఆదివారం రండి."  # not Saturday, Sunday
    assert fix("శనివారం రండి.", "write an invitation in telugu") == "శనివారం రండి."  # no day given
    assert fix("సోమవారం మరియు మంగళవారం", "leave on monday and tuesday") == "సోమవారం మరియు మంగళవారం"
    f = WeekdayFixer("dinner on sunday", TODAY)
    assert f("ఆదివారం రండి. ") + f("సోమవారం నేను ఊరికి వెళ్తాను.") == "ఆదివారం రండి. సోమవారం నేను ఊరికి వెళ్తాను."
