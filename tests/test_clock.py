"""Time and date questions: detected and answered by code from the (fake) laptop clock."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.clock_agent import ClockAgent
from app.graph.nodes import build_nodes, strip_emoji
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.security.audit import AuditLog
from app.tools.clock import answer, now_line, parse_clock_question

NOW = datetime(2026, 12, 11, 14, 5, tzinfo=ZoneInfo("Asia/Kolkata"))
now = lambda: NOW  # noqa: E731


@pytest.mark.parametrize("text, lang, wants, zone", [
    ("Can you please let me know what is the time right now?", "en", "time", None),   # laptop
    ("what's the date today", "en", "date", None),
    ("which day is today?", "en", "date", None),
    ("What time is it in Tokyo?", "en", "time", "Asia/Tokyo"),
    ("what is the time now in Sydney", "en", "time", "Australia/Sydney"),
    ("time in london", "en", "time", "Europe/London"),
    ("what is the time in hyderabad", "en", "time", "Asia/Kolkata"),
    ("आज क्या दिन है", "hi", "date", None),
    ("अभी सम्माई बता हूँ हईदराबाद में", "hi", "time", "Asia/Kolkata"),  # misheard words, laptop
    ("लंदन में अभी कितने बजे हैं", "hi", "time", "Europe/London"),
    ("ఇప్పుడు సమయం ఎంత", "te", "time", None),
    ("లండన్‌లో సమయం ఎంత", "te", "time", "Europe/London"),
    ("ఈ రోజు తేదీ ఏమిటి", "te", "date", None),
    # from the laptop run on 11 December
    ("What is the time? Is it in London?", "en", "time", "Europe/London"),
    ("please search and let me know the time in   Addis Ababa  ", "en", "time", "Africa/Addis_Ababa"),
    ("what time is it in Ethiopia", "en", "time", "Africa/Addis_Ababa"),     # country table
    ("tell me the date", "en", "date", None),
])
def test_clock_questions(text, lang, wants, zone):
    q = parse_clock_question(text)
    assert q is not None and q.language == lang and q.wants == wants
    assert [z for _, z in q.zones] == ([zone] if zone else [])


@pytest.mark.parametrize("text", [
    "what is the time complexity of quicksort",
    "what is the date of Diwali 2027",
    "write a PDF about time management",
    "what is the time difference between India and USA",
    "What can you do?",
    "I wrote about the time I visited London",
])
def test_not_clock_questions(text):
    assert parse_clock_question(text) is None


def test_answers_in_the_users_language():
    assert answer(parse_clock_question("what time is it"), now) == "It's 2:05 PM (IST) on Friday, 11 December 2026."
    assert answer(parse_clock_question("time in New York"), now).startswith("In New York it's 3:35 AM (EST)")
    assert answer(parse_clock_question("आज क्या दिन है"), now) == "आज शुक्रवार, 11 दिसंबर 2026 है।"
    assert answer(parse_clock_question("अभी सम्माई बता हूँ हईदराबाद में"), now).startswith("हैदराबाद में अभी 14:05")
    assert answer(parse_clock_question("ఈ రోజు తేదీ ఏమిటి"), now) == "ఈ రోజు శుక్రవారం, 11 డిసెంబరు 2026."
    usa = answer(parse_clock_question("what is the current time in USA"), now)
    assert "New York" in usa and "Los Angeles" in usa


def test_unknown_place_goes_to_web_research():
    q = parse_clock_question("what time is it in Atlantis")  # not "Atlantic"
    assert q.place_unknown


def make_graph(tmp_path, intent="chat"):
    calls = []

    def router(messages):
        calls.append(messages)
        return RouteDecision(reason="model", intent=intent)

    audit = AuditLog(tmp_path / "audit.jsonl")
    graph = build_graph(FakeListChatModel(responses=["chat reply"] * 3), router, InMemorySaver(),
                        clock_agent=ClockAgent(audit, now=now))
    return graph, calls, audit


def test_clock_answers_without_the_router_model(tmp_path):
    graph, calls, audit = make_graph(tmp_path)
    out = graph.invoke({"messages": [HumanMessage("what is the time right now?")]},
                       {"configurable": {"thread_id": "t"}})
    assert out["intent"] == "clock" and calls == []
    assert out["messages"][-1].content == "It's 2:05 PM (IST) on Friday, 11 December 2026."
    assert audit.tail(1)[0]["event"] == "clock"


def test_unknown_place_is_routed_to_research_by_code(tmp_path):
    graph, calls, _ = make_graph(tmp_path)
    out = graph.invoke({"messages": [HumanMessage("what time is it in Atlantis")]},
                       {"configurable": {"thread_id": "t"}})
    assert out["intent"] == "research" and calls == []   # (research is a stub in this graph)


def test_other_questions_still_use_the_router(tmp_path):
    graph, calls, _ = make_graph(tmp_path)
    out = graph.invoke({"messages": [HumanMessage("what is the time complexity of quicksort")]},
                       {"configurable": {"thread_id": "t"}})
    assert out["intent"] == "chat" and len(calls) == 1


class Capture:
    def __init__(self):
        self.seen = []

    def invoke(self, messages, *a, **kw):
        self.seen.append(messages)
        return AIMessage("Sure! 😊 Today is a good day ✨")

    def stream(self, messages, *a, **kw):  # the chat node streams its answer
        yield self.invoke(messages)


def test_chat_gets_the_real_date_and_no_emojis():
    model = Capture()
    nodes = build_nodes(model, lambda m: None, now=now)
    out = nodes["chat"]({"messages": [HumanMessage("what year is it?")]})
    assert "Friday, 11 December 2026, 14:05" in model.seen[-1][0].content
    assert out["messages"][0].content == "Sure! Today is a good day"
    assert "11 December 2026" in now_line(now)


def test_strip_emoji_keeps_indian_scripts():
    assert strip_emoji("నమస్కారం 😊 हैदराबाद") == "నమస్కారం हैदराबाद"


def test_continent_is_one_short_sentence():
    text = answer(parse_clock_question("could you please search and tell me what is the time in africa"), now)
    assert text == ("Right now in Africa's main time zones: Accra 8:35 AM, Lagos 9:35 AM, "
                    "Johannesburg 10:35 AM, Nairobi 11:35 AM (Friday, 11 December).")
    assert answer(parse_clock_question("ఆఫ్రికాలో సమయం ఎంత"), now).count("శుక్రవారం") == 1


def test_list_marks_a_different_day():
    # 11:00 in India = 12:30 AM Friday in New York, still Thursday evening further west
    late = lambda: datetime(2026, 12, 11, 11, 0, tzinfo=ZoneInfo("Asia/Kolkata"))  # noqa: E731
    text = answer(parse_clock_question("what is the time in USA"), late)
    assert text.startswith("Right now in USA's main time zones: New York 12:30 AM, Chicago 11:30 PM (Thursday)")
    assert text.endswith("(Friday, 11 December).")


def test_country_tables(tmp_path):
    from app.tools.clock import _country_index
    (tmp_path / "iso3166.tab").write_text("# c\nET\tEthiopia\nKR\tKorea (South)\nBR\tBrazil\n")
    (tmp_path / "zone.tab").write_text("ET\t+0902+03842\tAfrica/Addis_Ababa\nKR\t+3733+12658\tAsia/Seoul\n"
                                       "BR\t-0351\tAmerica/Noronha\tx\nBR\t-01\tAmerica/Belem\tx\n")
    idx = _country_index(str(tmp_path))
    assert idx["ethiopia"] == [("Ethiopia", "Africa/Addis_Ababa")]
    assert idx["south korea"] == [("Korea", "Asia/Seoul")]
    assert [k for _, k in idx["brazil"]] == ["America/Noronha", "America/Belem"]
    assert _country_index(str(tmp_path / "missing")) == {}


def test_search_request_gets_a_short_note(tmp_path):
    graph, calls, _ = make_graph(tmp_path)
    out = graph.invoke({"messages": [HumanMessage("Could you please search and let me know the exact time in London?")]},
                       {"configurable": {"thread_id": "t"}})
    assert out["intent"] == "clock" and calls == []
    assert out["messages"][-1].content.startswith("In London it's 8:35 AM (GMT)")
    assert "time-zone database" in out["messages"][-1].content


# --------------------------------------------------------------------------- time and weather

from app.tools.clock import split_clock_question  # noqa: E402


@pytest.mark.parametrize("text, place, rest", [
    ("what's the time and weather in Hyderabad", "Hyderabad", "What is the weather in Hyderabad?"),
    ("time and temperature in London today", "London", "What is the temperature in London today?"),
    ("what is the weather and time in Tokyo", "Tokyo", "What is the weather in Tokyo?"),
    ("what is the time in London and the weather there", "London", "What is the weather in London?"),
    ("what time is it in Paris and how's the weather tomorrow", "Paris", "What is the weather in Paris tomorrow?"),
    ("what is the time in London and the weather in Delhi", "London", "What is the weather in Delhi?"),
    ("what's the date and news today", "", "What are the latest news headlines today?"),
    ("what time is it and the weather", "", ""),                       # no place: ask for one
    ("हैदराबाद में समय और मौसम क्या है", "हैदराबाद", "हैदराबाद में मौसम कैसा है?"),
    ("హైదరాబాద్‌లో సమయం మరియు వాతావరణం ఎంత", "హైదరాబాద్", "హైదరాబాద్‌లో వాతావరణం ఎలా ఉంది?"),
])
def test_time_and_weather_are_split(text, place, rest):
    split = split_clock_question(text)
    assert split is not None and split.clock.place == place and split.rest == rest


@pytest.mark.parametrize("text", [
    "what is the time and space complexity of quicksort",   # not a weather topic
    "time and weather in Atlantis",                          # unknown place: research gets it all
    "what is the weather in Hyderabad",                      # no time asked
    "what is the time in London",
])
def test_not_split(text):
    assert split_clock_question(text) is None


def test_time_from_the_clock_then_weather_from_research(tmp_path):
    graph, calls, audit = make_graph(tmp_path)
    out = graph.invoke({"messages": [HumanMessage("what's the time and weather in London?")]},
                       {"configurable": {"thread_id": "t"}})
    replies = [m.content for m in out["messages"][1:]]
    assert calls == [] and out["intent"] == "clock"
    assert replies[0].startswith("In London it's 8:35 AM (GMT)")      # the laptop clock, exact
    assert "research" in replies[1].lower()                           # then the (stub) research step
    assert audit.tail(1)[0]["then_research"] is True
    # the next turn doesn't inherit the weather question
    out = graph.invoke({"messages": [HumanMessage("hello")]}, {"configurable": {"thread_id": "t"}})
    assert out["followup"] is None and out["intent"] == "chat"


def test_time_and_weather_without_a_place_asks_for_one(tmp_path):
    graph, _, _ = make_graph(tmp_path)
    out = graph.invoke({"messages": [HumanMessage("what time is it and the weather")]},
                       {"configurable": {"thread_id": "t"}})
    assert out["messages"][-1].content == ("It's 2:05 PM (IST) on Friday, 11 December 2026. For the weather, "
                                           "please tell me the city, for example: weather in Hyderabad.")


def test_research_gets_only_the_weather_question(tmp_path):
    from app.agents.research_agent import ResearchAgent, SearchQuery
    from app.tools.web_tools import Page, SearchResult

    class Search:
        def __init__(self):
            self.queries = []

        def search(self, query, limit=8):
            self.queries.append(query)
            return [SearchResult("London weather", "https://w.example/london", "8 C, cloudy")]

    class Fetcher:
        def fetch_many(self, urls, workers=4):
            return [Page(urls[0], "London weather", "London: 8 C and cloudy, light rain later.")]

    seen = []

    def query_maker(messages):
        seen.append(messages[-1].content)
        return SearchQuery(query="London weather")

    def answerer(messages):
        seen.append(messages[-1].content)
        return "It is 8 C and cloudy in London [1]."

    audit = AuditLog(tmp_path / "audit.jsonl")
    research = ResearchAgent(Search(), Fetcher(), audit, query_maker, answerer)
    graph = build_graph(FakeListChatModel(responses=["chat"]), lambda m: None, InMemorySaver(),
                        research_agent=research, clock_agent=ClockAgent(audit, now=now))
    out = graph.invoke({"messages": [HumanMessage("what's the time and weather in London?")]},
                       {"configurable": {"thread_id": "t"}})
    assert out["messages"][1].content.startswith("In London it's 8:35 AM")
    assert out["messages"][2].content.startswith("It is 8 C and cloudy in London [1].")
    assert "time" not in seen[0].split("user:")[-1].lower()           # the query maker saw only the weather
    assert "Question: What is the weather in London?" in seen[1]
    assert out["followup"] is None


@pytest.mark.parametrize("text, wants", [
    ("aaj date kya hai", "date"), ("abhi time kya hua hai", "time"), ("kitne baje hai", "time"), ("aaj kaunsa din hai", "date"), ("newyork me abhi time kya hai", "time"),
    ("time entha ayindi", "time"), ("eroju date enti", "date"), ("london mein abhi kitne baje hain", "time")])
def test_hindi_and_telugu_in_english_letters(text, wants):
    q = parse_clock_question(text)
    assert q is not None and q.wants == wants and bool(q.zones) == bool(q.place)


@pytest.mark.parametrize("text", ["exam ki date kya hai", "aaj ka din kaisa tha", "date night ke liye kya pehnu", "interview ka time kya hai", "meeting kitne baje hai",
                                  "din me kitna pani pina chahiye", "time kya cheez hai physics me"])
def test_other_questions_with_time_words(text):
    assert parse_clock_question(text) is None
