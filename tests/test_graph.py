"""Graph routing and node behaviour, using fake models."""

from __future__ import annotations

from typing import Annotated, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages

from app.graph.nodes import CHAT_SYSTEM_PROMPT, STUB_REPLIES
from app.graph.routing import (ROUTER_PROMPT, RouteDecision, asks_for_file, asks_to_search,
                               file_management_reply, is_file_management, is_writing_request,
                               route_after_supervisor)
from app.graph.workflow import build_graph


def run(graph, text: str, thread: str = "t1") -> dict:
    return graph.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": thread}})


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("hello there", "chat"),
        ("latest news on GPUs", "research"),
        ("make a pdf of this", "document"),
        ("search the latest laptops and write a pdf", "multi_step"),
    ],
)
def test_routes_to_expected_node(chat_model, router, text, intent):
    graph = build_graph(chat_model, router, InMemorySaver())
    result = run(graph, text)
    assert result["intent"] == intent
    reply = result["messages"][-1]
    assert isinstance(reply, AIMessage)
    if intent == "chat":
        assert reply.content == "reply 1"
    else:
        assert reply.content == STUB_REPLIES[intent]


def test_route_edge_defaults_to_chat_for_unknown_intent():
    assert route_after_supervisor({"intent": "hack_the_planet"}) == "chat"
    assert route_after_supervisor({}) == "chat"


def test_router_failure_falls_back_to_chat(chat_model):
    def broken_router(_messages):
        raise ValueError("invalid JSON from model")

    graph = build_graph(chat_model, broken_router, InMemorySaver())
    result = run(graph, "tell me something nice")
    assert result["intent"] == "chat"
    assert "router error" in result["route_reason"]
    assert result["messages"][-1].content == "reply 1"


def test_chat_model_failure_gives_friendly_message(router):
    class Boom(FakeListChatModel):
        def _call(self, *a, **k):
            raise ConnectionError("ollama down")

        def _stream(self, *a, **k):  # the chat node streams
            raise ConnectionError("ollama down")

    graph = build_graph(Boom(responses=["x"]), router, InMemorySaver())
    result = run(graph, "hi")
    assert "Ollama" in result["messages"][-1].content


def test_conversation_accumulates_within_thread(chat_model, router):
    graph = build_graph(chat_model, router, InMemorySaver())
    run(graph, "hi")
    result = run(graph, "how are you")
    assert [type(m).__name__ for m in result["messages"]] == [
        "HumanMessage", "AIMessage", "HumanMessage", "AIMessage",
    ]


def test_threads_are_isolated(chat_model, router):
    graph = build_graph(chat_model, router, InMemorySaver())
    run(graph, "hi", thread="a")
    result = run(graph, "hello", thread="b")
    assert len(result["messages"]) == 2


def test_router_sees_only_recent_context(chat_model, router):
    graph = build_graph(chat_model, router, InMemorySaver(), router_context_messages=3)
    for i in range(4):
        run(graph, f"message {i}")
    assert len(router.calls[-1]) == 3
    assert router.calls[-1][-1].content == "message 3"


def test_chat_history_is_trimmed(router):
    seen: list[int] = []

    class Spy(FakeListChatModel):
        def _call(self, messages, *a, **k):
            seen.append(len(messages))
            return "ok"

        def _stream(self, messages, *a, **k):  # the chat node streams
            yield ChatGenerationChunk(message=AIMessageChunk(self._call(messages)))

    graph = build_graph(Spy(responses=["ok"]), router, InMemorySaver(), max_history_messages=4)
    for i in range(5):
        run(graph, f"hi {i}")
    assert seen[-1] == 1 + 4  # system prompt + trimmed history


def test_route_decision_rejects_unknown_intent():
    with pytest.raises(ValueError):
        RouteDecision(reason="x", intent="delete_everything")


def test_router_format_separates_last_message_and_drops_stubs():
    from app.graph.nodes import STUB_REPLIES, format_for_router

    text = format_for_router([
        HumanMessage("Organize my Downloads folder"),
        AIMessage(STUB_REPLIES["research"]),
        HumanMessage("what is mu neam"),
    ])
    assert STUB_REPLIES["research"] not in text
    assert text.endswith("LAST USER MESSAGE (classify this):\nwhat is mu neam")
    assert "Earlier conversation (context only):\nUser: Organize my Downloads folder" in text


def test_router_format_single_message_has_no_context_block():
    from app.graph.nodes import format_for_router

    text = format_for_router([HumanMessage("hello")])
    assert text == "LAST USER MESSAGE (classify this):\nhello"


# ------------------------------------------------ documents-only (Dec 2026): no file management


@pytest.mark.parametrize("text", [
    "move report.pdf to Downloads",
    "open downloads folder",
    "open the folder named downloads",
    "please organize my Downloads",
    "create a folder ML",
    "Create a Python project folder with src and tests",
    "make a new directory called notes in Documents",
    "can you rename notes.txt to todo.txt",
    "delete report.pdf",
    "find duplicate photos in Documents",
    "list the files in my Downloads",
    "open firefox",
    "Could you please copy gd.pdf to Documents?",
])
def test_file_management_gets_the_fixed_reply_without_the_router(chat_model, router, text):
    assert is_file_management(text)
    graph = build_graph(chat_model, router, InMemorySaver())
    result = run(graph, text)
    assert result["intent"] == "unsupported"
    assert result["messages"][-1].content == file_management_reply()
    assert router.calls == []  # code answered; the model never saw it


@pytest.mark.parametrize("text", [
    "how do I move files in Linux?",                                   # a question, not a request
    "what is a folder?",
    "open the excel file and assign arav mehta marks as 96",           # about the sheet's contents
    "delete Sita from the spreadsheet",
    "delete Ravi from marks.xlsx",
    "remove the price section from the PDF",
    "create a folder ML and research gradient descent and save the pdf in it",  # research + PDF
    "make a folder of notes as a PDF about photosynthesis",
    "open source vector databases: which one is best?",
    "list the best laptops of 2026",
    "make a pdf of this",
])
def test_questions_and_document_requests_still_reach_the_router(chat_model, router, text):
    assert not is_file_management(text)
    graph = build_graph(chat_model, router, InMemorySaver())
    result = run(graph, text)
    assert result["intent"] != "unsupported" and len(router.calls) == 1


def test_fixed_reply_names_the_documents_folder():
    reply = file_management_reply("~/assistant_workspace/generated_documents")
    assert "I don't manage files or folders" in reply
    assert "~/assistant_workspace/generated_documents" in reply and "pdfs" in reply and "spreadsheets" in reply
    assert "summarise report.pdf" in reply  # what to ask instead


def test_router_has_no_files_intent():
    from app.graph.state import INTENTS

    assert INTENTS == ("chat", "research", "document", "multi_step")
    with pytest.raises(ValueError):
        RouteDecision(reason="x", intent="files")


def test_a_conversation_paused_on_an_old_file_approval_still_works(chat_model, router):
    """Before Dec 2026 a conversation could be paused on the file agent's approval. That step no
    longer exists: nothing is left waiting, a resume does nothing, and a new message gets an answer."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    def ask(_state):
        interrupt({"type": "file_plan_approval", "summary": "Move x"})
        return {}

    saver = InMemorySaver()
    old = StateGraph(OldState)
    old.add_node("supervisor", lambda s: {"file_plan": {"title": "Organize"}})
    old.add_node("file_approval", ask)
    old.add_edge(START, "supervisor")
    old.add_edge("supervisor", "file_approval")
    old.add_edge("file_approval", END)
    cfg = {"configurable": {"thread_id": "old"}}
    assert old.compile(checkpointer=saver).invoke({"messages": [HumanMessage("organize")]}, cfg)["__interrupt__"]

    graph = build_graph(chat_model, router, saver)
    assert not [i for t in graph.get_state(cfg).tasks for i in t.interrupts]
    graph.invoke(Command(resume={"approved": True}), cfg)  # nothing happens, nothing breaks
    assert run(graph, "hello again", thread="old")["messages"][-1].content == "reply 1"


class OldState(TypedDict, total=False):
    """The state of a conversation from before Dec 2026 (it had a file plan)."""

    messages: Annotated[list, add_messages]
    file_plan: dict | None


# --- web search only when it is needed or asked for (Dec 2026) -------------------------------
# Seen on the laptop: after "what is the temperature in tirumala" (research, 74 F), the follow-up
# "give me the above temperature in the celcius" went to web research again. Which messages need
# the web is tested in test_search_need.py; here: the routes.

@pytest.mark.parametrize("text", [
    "convert 74 fahrenheit to celsius",
    "74 F to C",
    "how many km is 26 miles",
    "what is 15% of 2400",
    "calculate 25*48 + 3",
    "what's 2+2?",
    "12 times 7",
])
def test_conversions_and_sums_are_answered_by_chat_without_a_search(chat_model, router, text):
    graph = build_graph(chat_model, router, InMemorySaver())
    result = run(graph, text)
    assert result["intent"] == "chat" and result["messages"][-1].content == "reply 1"
    assert "no web search needed" in result["route_reason"]
    assert router.calls == []  # code decided; the router model never saw it


@pytest.mark.parametrize("text", [
    "give me the above temperature in the celcius",
    "Convert that to Celsius",
    "and in celsius?",
    "what is it in fahrenheit",
    "explain that in simple words",
])
def test_follow_ups_on_an_earlier_answer_skip_the_router(router, text):
    prompts: list[list] = []

    class Spy(FakeListChatModel):
        def _stream(self, messages, *a, **k):
            prompts.append(messages)
            yield ChatGenerationChunk(message=AIMessageChunk("74 degrees Fahrenheit is about 23.3 degrees Celsius."))

    graph = build_graph(Spy(responses=["x"]), router, InMemorySaver())
    earlier = [HumanMessage("what is the temperature in tirumala"),
               AIMessage("The current temperature in Tirumala is 74 degrees Fahrenheit [1].")]
    result = graph.invoke({"messages": [*earlier, HumanMessage(text)]}, {"configurable": {"thread_id": "t1"}})
    assert result["intent"] == "chat" and "23.3" in result["messages"][-1].content
    assert router.calls == []
    assert any("74 degrees Fahrenheit" in str(m.content) for m in prompts[0])  # the number to convert


def test_a_conversion_for_a_document_still_reaches_the_router(chat_model, router):
    graph = build_graph(chat_model, router, InMemorySaver())
    result = run(graph, "convert 74 F to C and put it in a PDF")
    assert len(router.calls) == 1 and result["intent"] == "document"


@pytest.mark.parametrize("text", [
    "search what 74 fahrenheit is in celsius",     # asked to search: search, even for a sum
    "please look up the boiling point of water",
    "can you google who wrote Hamlet",
    "check online whether the Tirumala temple is open",
    "research the history of the Eiffel Tower",
    "find this on the web: who invented the telephone",
    "look it up",
])
def test_an_explicit_search_request_goes_to_research(chat_model, router, text):
    assert asks_to_search(text)
    graph = build_graph(chat_model, router, InMemorySaver())
    result = run(graph, text)
    assert result["intent"] == "research" and router.calls == []


@pytest.mark.parametrize("text", [
    "search the latest laptops and write a pdf",   # a document too: the router (then multi_step)
    "search report.pdf for the budget",             # inside a document
    "how does a search engine work?",
    "search engine optimisation tips",
    "what is online learning?",
    "who wrote Hamlet?",
])
def test_search_words_that_are_not_a_plain_search_request(text):
    assert not asks_to_search(text)


def test_weather_questions_still_reach_the_router(chat_model, router):
    graph = build_graph(chat_model, router, InMemorySaver())
    run(graph, "what is the temperature in tirumala in celsius")
    assert len(router.calls) == 1


def test_prompts_say_when_to_search():
    prompt = " ".join(ROUTER_PROMPT.split())
    research = prompt.split("- research:")[1].split("- document:")[0]
    assert "ONLY" in research and "asks to search" in research
    chat = prompt.split("- chat:")[1].split("- research:")[0]
    assert "conversions" in chat and "maths" in chat
    assert "earlier answer" in prompt  # "convert that to celsius" reuses it: chat
    assert "conversions" in CHAT_SYSTEM_PROMPT

def test_follow_up_conversion_is_not_searched(chat_model):
    """Even when the router model says research, a conversion of an earlier answer is chat."""

    def always_research(messages):
        return RouteDecision(reason="sounds like weather", intent="research")

    graph = build_graph(chat_model, always_research, InMemorySaver())
    first = run(graph, "what is the temperature in tirumala", thread="temp")
    assert first["intent"] == "research"
    second = run(graph, "give me the above temperature in the celcius", thread="temp")
    assert second["intent"] == "chat"
    assert "no web search needed" in second["route_reason"]
    assert second["messages"][-1].content == "reply 1"


# --- writing for the user: in the chat, a file only when asked for (laptop, 17 Dec 2026) -------

@pytest.mark.parametrize("text", [
    "email likho",
    "mera ko uttar likho main ne ceo ko holiday leneke liye 3 din bhukar",
    "write an email to my manager asking for 3 days leave",
    "Draft a reply to my landlord about the rent",
    "can you write me a poem about rain",
    "leave application likh do",
    "send an email to my boss saying I am sick today",
    "ek message bana do birthday wish ke liye",
])
def test_writing_requests_are_answered_in_the_chat(chat_model, router, text):
    assert is_writing_request(text)
    graph = build_graph(chat_model, router, InMemorySaver())
    result = run(graph, text)
    assert result["intent"] == "chat" and result["messages"][-1].content == "reply 1"
    assert router.calls == []


@pytest.mark.parametrize("text", [
    "write a report on solar panels",                   # a report is a document
    "write an email and save it as a PDF",              # a file is asked for
    "make notes on photosynthesis",
    "write an email about the latest NVIDIA news",      # needs the web first
    "what was the reply from the server?",
    "make a table of marks",
    "how many emails can I send per day?",
])
def test_not_plain_writing_requests(text):
    assert not is_writing_request(text)


@pytest.mark.parametrize(("text", "wanted"), [
    ("write a leave letter", False),
    ("write a leave letter as a PDF", True),
    ("save it", True),
    ("write it in word", True),
    ("100 words about rain", False),
    ("put that in a doc", True),
    ("summarise report.pdf", True),
])
def test_asks_for_file(text, wanted):
    assert asks_for_file(text) is wanted


def test_rewording_after_a_chat_answer_skips_the_router_but_not_after_a_saved_file(chat_model, router):
    graph = build_graph(chat_model, router, InMemorySaver())
    after_chat = [HumanMessage("email likho"), AIMessage("Subject: Request for 3-Day Leave ...")]
    result = graph.invoke({"messages": [*after_chat, HumanMessage("hindi me likho")]},
                          {"configurable": {"thread_id": "a"}})
    assert result["intent"] == "chat" and router.calls == []
    after_file = [HumanMessage("email likho"),
                  AIMessage("Saved ~/assistant_workspace/generated_documents/mds/email.md (MD, 673 B).")]
    graph.invoke({"messages": [*after_file, HumanMessage("hindi me likho")]}, {"configurable": {"thread_id": "b"}})
    assert len(router.calls) == 1   # the router (and then the document agent) decides


# --- the chat model writes requested texts in full (laptop, 17 Dec 2026) ----------------------
# "mera ko uttar likho main ne ceo ko holiday leneke liye 3 din bhukar" got "I can't hear about
# you ... tell me your purpose" instead of a leave email.

CAPS: list = []


class CapSpy(FakeListChatModel):
    num_predict: int | None = 512   # like ChatOllama's output cap

    def _stream(self, messages, *a, **k):
        CAPS.append(self.num_predict)
        yield ChatGenerationChunk(message=AIMessageChunk("Subject: Request for 3 days of leave."))


def test_writing_gets_a_bigger_output_cap(router):
    CAPS.clear()
    graph = build_graph(CapSpy(responses=["x"]), router, InMemorySaver(), chat_writing_max_tokens=1200)
    run(graph, "hello there", thread="a")
    run(graph, "mera ko uttar likho main ne ceo ko holiday leneke liye 3 din bhukar", thread="b")
    run(graph, "hindi me likho", thread="b")       # a Hindi email needs several times more tokens
    assert CAPS == [512, 1200, 1200]


def test_chat_prompt_says_to_write_texts_in_full_and_understand_hinglish():
    prompt = " ".join(CHAT_SYSTEM_PROMPT.split())
    assert "write the complete text" in prompt and "square brackets" in prompt
    assert "Hinglish" in prompt and "most likely meaning" in prompt
    assert "can't send" in prompt
    assert "one or two plain sentences" in prompt   # still short for simple questions
