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
    "and in celsius?",                                  # short follow-up after a weather answer
    "what is it in fahrenheit",
    "74 F to C",
    "how many km is 26 miles",
    "what's 5 feet 10 inches in cm",
    "convert 2048 MB to GB",
    "convert 10 pounds to kg",
    "calculate 25*48 + 3",
    "what's 8-3?",
    "12 times 7",
    "make it shorter",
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
    "what's today's temperature in Delhi in fahrenheit",
    "what is the weather in hyderabad in celsius",
    "is it hot in tirumala now in celsius",              # "it", but about the weather now
    "how many pounds is 50 euros",
    "how many pounds is $100",
    "how many hours is the flight from Delhi to London",
    "price of a 2 kg bag of rice",
    "best laptops with 16 gb ram",
    "top 5 courses in ML",
    "1920x1080 monitors under 15000",
    "what is 2026-12-17",
    "what is 15% of the GDP of India",
    "hello there",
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


@pytest.mark.parametrize("text", [
    "hindi me likho",            # Hinglish: "write it in Hindi" (laptop, 17 Dec 2026)
    "isko hindi mein likho",
    "telugu lo rayi",
    "now in english please",
    "translate it into Telugu",
])
def test_rewriting_an_earlier_answer_in_another_language_needs_no_web(text):
    assert needs_no_web(text)
    assert not needs_no_web(text, has_earlier_answer=False)


def test_rewording_right_after_a_saved_document_is_left_to_the_router():
    # "Saved email.md" right before: "hindi me likho" changes that document (document agent)
    assert not needs_no_web("hindi me likho", after_document=True)
    assert needs_no_web("convert 74 F to C", after_document=True)   # a sum is still a sum


def test_previous_turn_saved_a_document():
    from langchain_core.messages import AIMessage, HumanMessage

    from app.graph.search_need import previous_turn_saved_a_document as saved
    msgs = [HumanMessage("email likho"),
            AIMessage("Saved ~/assistant_workspace/generated_documents/mds/email.md (MD, 673 B)."),
            HumanMessage("hindi me likho")]
    assert saved(msgs)
    assert not saved([HumanMessage("email likho"), AIMessage("Subject: Leave"), HumanMessage("hindi me likho")])
    assert not saved([*msgs[:2], HumanMessage("thanks"), AIMessage("You're welcome!"), HumanMessage("x")])
