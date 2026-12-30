"""Speed fixes after the laptop run where one Telugu chat reply took 8 minutes.

Ollama's log showed: route 2.5 s, then one /api/chat call of 8m0s (no output cap: it wrote until
the 8192-token context was full) that kept the GPU busy after Ctrl+C.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import httpx
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.graph.nodes import CHAT_SYSTEM_PROMPT, drop_repeats, salvage_route, trim_to_sentence
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.llm import make_chat_model
from app.timing import ModelCallLogger, describe_steps, take_steps, timed, was_cut_off
from app.tools.web_tools import SafeFetcher, extract_main_text


def test_every_model_call_has_an_output_cap_and_the_model_stays_loaded():
    s = Settings(_env_file=None)
    assert (s.chat_max_tokens, s.router_max_tokens) == (1200, 120)
    assert s.chat_writing_max_tokens == 1600  # emails/letters, e.g. in Hindi (more tokens per word)
    assert s.keep_alive == "30m"
    model = make_chat_model(s, max_tokens=s.chat_max_tokens)
    assert model.num_predict == 1200 and any(isinstance(c, ModelCallLogger) for c in model.callbacks)


def test_main_builds_capped_models():
    import inspect

    from app import main
    source = inspect.getsource(main)
    assert "make_chat_model(settings, max_tokens=settings.chat_max_tokens)" in source
    assert "max_tokens=settings.router_max_tokens" in source
    assert "chat_writing_max_tokens=s.chat_writing_max_tokens" in source
    assert "max_tokens=settings.doc_parse_max_tokens" in source


# ---------------------------------------------------------------- chat reply that hits the cap
class CutOff(FakeListChatModel):
    """Answers like Ollama does when it reaches num_predict: done_reason "length"."""

    def stream(self, *args, **kwargs):  # the last chunk carries done_reason, like Ollama's
        yield from super().stream(*args, **kwargs)
        yield AIMessageChunk("", response_metadata={"done_reason": "length"})


def test_cut_off_chat_reply_ends_at_a_full_sentence(tmp_path):
    text = ("రాముడు 14 సంవత్సరాలు వనవాసం చేశాడు. Rama spent 14 years in exile. "
            "Rama spent 14 years in exile. He lived in the forest with Sita and Laksh")
    graph = build_graph(CutOff(responses=[text]), lambda _m: RouteDecision(reason="t", intent="chat"),
                        InMemorySaver())
    out = graph.invoke({"messages": [HumanMessage("రాముడు వనవాసం ఎన్ని రోజులు?")]},
                       {"configurable": {"thread_id": "t"}})
    reply = out["messages"][-1].content
    assert reply == "రాముడు 14 సంవత్సరాలు వనవాసం చేశాడు. Rama spent 14 years in exile. ..."


def test_trim_and_repeat_helpers():
    assert trim_to_sentence("One sentence. And a cut off sec") == "One sentence. ..."
    assert trim_to_sentence("no sentence end at all") == "no sentence end at all ..."
    assert drop_repeats("Hi there friend. Hi there friend. Ok.") == "Hi there friend. Ok."
    assert drop_repeats("Yes. Yes.") == "Yes. Yes."                    # very short ones stay
    assert was_cut_off(AIMessage("x", response_metadata={"done_reason": "length"}))
    assert not was_cut_off(AIMessage("x", response_metadata={"done_reason": "stop"}))


def test_chat_prompt_states_what_the_assistant_can_do():
    # seen on the laptop: the Hindi reply said it could not search the web
    assert "search the web" in CHAT_SYSTEM_PROMPT and "Never say you cannot search the web" in CHAT_SYSTEM_PROMPT


# ---------------------------------------------------------------- router reply cut off
def test_route_is_kept_when_the_json_is_cut_off():
    parser = PydanticOutputParser(pydantic_object=RouteDecision)
    # cut inside "reason": LangChain's partial JSON parsing already keeps the intent
    assert parser.parse('{"intent":"research","reason":"The user wants the weath').intent == "research"
    # cut before "reason" exists: validation fails, our salvage keeps the intent
    try:
        parser.parse('{"intent":"chat","rea')
        raise AssertionError("expected a parse error")
    except ValueError as exc:
        salvaged = salvage_route(f"{getattr(exc, 'llm_output', '') or ''} {exc}")
    assert salvaged is not None and salvaged.intent == "chat"
    assert salvage_route('{"intent":"weather"}') is None               # not a real intent


# ---------------------------------------------------------------- timing
def test_steps_are_timed_and_logged(caplog):
    take_steps()

    def node(state, config):
        return {"seen": config["x"]}

    wrapped = timed("research", node)
    with caplog.at_level(logging.INFO, logger="app.timing"):
        assert wrapped({}, {"x": 1}) == {"seen": 1}
    steps = take_steps()
    assert [n for n, _ in steps] == ["research"] and "step research took" in caplog.text
    assert describe_steps([("supervisor", 1.04), ("research", 12.4)]) == "supervisor 1.0 s, research 12.4 s"
    import inspect
    assert list(inspect.signature(wrapped).parameters) == ["state", "config"]  # LangGraph still passes config


def test_model_call_logger_writes_ollama_numbers(caplog):
    meta = {"load_duration": 1.2e9, "prompt_eval_count": 812, "eval_count": 233,
            "eval_duration": 7.9e9, "done_reason": "length"}
    result = SimpleNamespace(generations=[[SimpleNamespace(message=AIMessage("x", response_metadata=meta))]])
    with caplog.at_level(logging.INFO, logger="app.timing"):
        ModelCallLogger().on_llm_end(result)
    assert "1.2 s load, 812 prompt tokens, 233 tokens in 7.9 s (29.5/s), stopped: length" in caplog.text


def test_debug_prints_where_the_time_went(capsys):
    from app.main import run_turn

    graph = build_graph(FakeListChatModel(responses=["Hello."]),
                        lambda _m: RouteDecision(reason="t", intent="chat"), InMemorySaver())
    run_turn(graph, {"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "t"}}, debug=True)
    out = capsys.readouterr().out
    assert "[time: supervisor" in out and "chat " in out and "total" in out


# ---------------------------------------------------------------- page dates and language
def test_copyright_year_is_not_a_page_date():
    body = "<p>" + "Hyderabad weather now: 28 C, passing clouds. Humidity 37%. " * 6 + "</p>"
    copyright_only = (f"<html><head><title>W</title></head><body><article>{body}</article>"
                      "<footer>© Time and Date AS 1995–2026</footer></body></html>")
    assert extract_main_text(copyright_only, "https://x.example/a")[2] == ""   # was 1995-01-01
    real = ('<html><head><title>N</title><meta property="article:published_time" '
            f'content="2026-01-01T08:00:00Z"></head><body><article>{body}</article></body></html>')
    assert extract_main_text(real, "https://x.example/a")[2] == "2026-01-01"


def test_pages_are_asked_for_in_english():
    seen = {}

    def handler(request):
        seen.setdefault("lang", request.headers.get("accept-language"))
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="Hello " * 20)

    fetcher = SafeFetcher(resolver=lambda host: ["93.184.216.34"], transport=httpx.MockTransport(handler))
    fetcher.fetch("https://example.com/page")
    assert seen["lang"].startswith("en")
