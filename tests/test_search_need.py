"""Sums, unit conversions and follow-ups on an earlier answer don't search the web (Dec 2026:
"give me the above temperature in celsius" searched the web on the laptop). Pure code, no model."""

from __future__ import annotations

import pytest

from app.graph.search_need import needs_no_web, skip_needless_research


@pytest.mark.parametrize("text", [
    "give me the above temperature in the celcius",
    "give me the above temperature in the celsius",
    "convert that to Fahrenheit",
    "Convert 74 Fahrenheit to Celsius",
    "what is 74 F in celsius?",
    "how much is 5 miles in km",
    "10 kg to pounds",
    "What is 15% of 240?",
    "what is 25 * 4",
    "12 plus 30",
    "square root of 144",
    "explain that in simple words",
    "translate the above to Hindi",
])
def test_no_web_needed(text):
    assert needs_no_web(text)


@pytest.mark.parametrize("text", [
    "what is the temperature in tirumala",
    "what is the temperature in Tirumala in celsius",   # still needs the weather
    "What's the weather in Hyderabad today?",
    "convert 100 USD to INR",                           # exchange rates change
    "how many rupees is 50 dollars",
    "search how to convert fahrenheit to celsius",       # the user asked to search
    "look up 74 fahrenheit in celsius",
    "Latest news about NVIDIA GPUs",
    "what happened on 2026-12-17",                       # a date, not a sum
    "What is the current price of Bitcoin?",
    "tell me about the RTX 3050",
])
def test_web_still_used(text):
    assert not needs_no_web(text)


def test_back_reference_needs_an_earlier_answer():
    assert not needs_no_web("convert that to celsius", has_earlier_answer=False)


def test_research_becomes_chat_and_multi_step_becomes_document():
    research = {"intent": "research", "route_reason": "temperature"}
    got = skip_needless_research(research, "give me the above temperature in celsius")
    assert got["intent"] == "chat" and "no web search needed" in got["route_reason"]
    multi = {"intent": "multi_step", "route_reason": "r"}
    assert skip_needless_research(multi, "convert 74 F to C and put it in a PDF")["intent"] == "document"


def test_other_routes_are_left_alone():
    for intent in ("chat", "document", "clock", "unsupported"):
        assert skip_needless_research({"intent": intent}, "convert 74 F to C")["intent"] == intent
    weather = {"intent": "research"}
    assert skip_needless_research(weather, "weather in Tirumala")["intent"] == "research"
