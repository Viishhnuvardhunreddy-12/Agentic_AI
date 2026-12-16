"""Progress notes ("Searching the web for ...") and replies shown as soon as their step is done,
in the terminal chat and the web UI. Fake search, pages and models; fixed clock."""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.clock_agent import ClockAgent
from app.agents.research_agent import ResearchAgent, SearchQuery
from app.api.server import create_app
from app.api.turns import TurnRunner
from app.graph.live_reply import ReplyStream, tell
from app.graph.workflow import build_graph
from app.main import run_turn
from app.security.audit import AuditLog
from app.tools.web_tools import Page, SearchResult

CFG = {"configurable": {"thread_id": "t"}}


def now() -> datetime:
    return datetime(2026, 12, 11, 14, 5, tzinfo=ZoneInfo("Asia/Kolkata"))


class Search:
    def search(self, query, limit=8):
        return [SearchResult("London weather", "https://www.weather.example/london", "8 C"),
                SearchResult("Met", "https://met.example/ldn", "cloudy")]


class Fetcher:
    def fetch_many(self, urls, workers=4):
        return [Page(u, "Weather", "London: 8 C and cloudy.") for u in urls]


def make(tmp_path, stream: ReplyStream, answers=None):
    audit = AuditLog(tmp_path / "audit.jsonl")
    research = ResearchAgent(Search(), Fetcher(), audit, lambda m: SearchQuery(query="London weather"),
                             answers or (lambda m: "It is 8 C and cloudy in London [1]."))
    research.progress = stream.progress
    return build_graph(FakeListChatModel(responses=["chat"]), lambda m: None, InMemorySaver(),
                       research_agent=research, clock_agent=ClockAgent(audit, now=now), reply_stream=stream)


def test_research_reports_each_step(tmp_path):
    stream, notes = ReplyStream(), []
    stream.progress_listener = notes.append
    graph = make(tmp_path, stream)
    graph.invoke({"messages": [HumanMessage("what's the time and weather in London?")]}, CFG)
    assert notes == ["Choosing what to search for",
                     "Searching the web for: London weather",
                     "Found 2 results. Reading 2 pages: weather.example, met.example",
                     "Writing the answer from 2 sources"]


def test_terminal_shows_the_time_before_the_weather_search(tmp_path, capsys):
    stream = ReplyStream()
    graph = make(tmp_path, stream)
    replies = run_turn(graph, {"messages": [HumanMessage("what's the time and weather in London?")]},
                       CFG, False, live=stream)
    out = capsys.readouterr().out
    assert len(replies) == 2
    assert out.index("assistant> In London it's 8:35 AM") < out.index("  ... Searching the web for: London weather")
    assert out.index("  ... Writing the answer") < out.index("assistant> It is 8 C and cloudy")
    assert stream.progress_listener is None  # cleared after the turn


def test_a_broken_progress_listener_never_breaks_the_answer(tmp_path):
    def broken(_note):
        raise RuntimeError("screen gone")

    tell(broken, "x")  # logged only
    stream = ReplyStream()
    stream.progress_listener = broken
    out = make(tmp_path, stream).invoke({"messages": [HumanMessage("time and weather in London")]}, CFG)
    assert out["messages"][-1].content.startswith("It is 8 C and cloudy")


def web(tmp_path, stream, graph):
    runner = TurnRunner(graph, stream)
    app = create_app(graph, runner, token="tok", port=8765, checkpoint_db=tmp_path / "none.sqlite",
                     audit=AuditLog(tmp_path / "a2.jsonl"), info={}, log_file=tmp_path / "log",
                     new_thread_id=lambda: "chat-1")
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    client.get("/?token=tok", follow_redirects=False)
    return client, runner


def sse_events(response) -> list[dict]:
    return [json.loads(line[6:]) for line in response.text.split("\n") if line.startswith("data: ")]


def test_web_sends_the_time_then_progress_then_the_weather(tmp_path):
    stream = ReplyStream()
    client, _ = web(tmp_path, stream, make(tmp_path, stream))
    ev = sse_events(client.post("/api/threads/t1/messages", json={"text": "what's the time and weather in London?"}))
    kinds = [e["type"] for e in ev]
    assert kinds == ["route", "reply", "progress", "progress", "progress", "progress", "reply", "done"]
    assert ev[1]["text"].startswith("In London it's 8:35 AM")
    assert ev[3]["text"] == "Searching the web for: London weather"
    assert ev[6]["text"].startswith("It is 8 C and cloudy")


def test_web_stop_ends_research_between_steps(tmp_path):
    def answer(_m):
        raise AssertionError("the answer model must not run after Stop")

    stream = ReplyStream()
    audit = AuditLog(tmp_path / "audit.jsonl")
    research = ResearchAgent(Search(), Fetcher(), audit, lambda m: SearchQuery(query="Paris weather"), answer)
    graph = build_graph(FakeListChatModel(responses=["chat"]), lambda m: None, InMemorySaver(),
                        research_agent=research, clock_agent=ClockAgent(audit, now=now), reply_stream=stream)
    client, runner = web(tmp_path, stream, graph)

    def stop_while_reading(note):  # the user presses Stop while the pages are being read
        if note.startswith("Found"):
            runner.stop()
        stream.progress(note)

    research.progress = stop_while_reading
    ev = sse_events(client.post("/api/threads/t1/messages",
                                json={"text": "what is the time in Paris and the weather there"}))
    kinds = [e["type"] for e in ev]
    assert kinds[:2] == ["route", "reply"]                 # the time was already sent
    assert "stopped" in kinds and kinds[-1] == "done"
    assert not runner.busy
