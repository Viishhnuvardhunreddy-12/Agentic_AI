"""What is a message about (app/graph/focus.py)? The laptop's conversation of 30 Dec 2026: a graph picture, then "give me the java code for the
printing fibonacci series" and "can you give me the same code in c"."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.focus import CURRENT, GENERAL, LAST_ANSWER, NEW_TOPIC, PICTURE, focus_question, make_judge
from app.graph.nodes import program_note
from app.graph.routing import RouteDecision
from app.graph.search_need import surely_changes
from app.graph.workflow import build_graph
from app.tools.picture_code import wants_a_program
from app.tools.pictures import picture_message
from tests.test_picture_agent import BILL, SEEN, Eyes, Kit, Reader, png

GRAPH = "$x^2 + 2y^2 = 10$ (red)\n$x^2 + y^2 = 9$ (green)"
PROGRAM = "It draws the graph.\n\n```python\nLIMIT = 4\nWIDTH = 2.5\n```"


@pytest.fixture
def chat(tmp_path):
    """A conversation about a picture; `says`: the model's answers to "what is this about"."""
    SEEN.clear()

    def make(*says, text=GRAPH, answer=PROGRAM, asked="give me the c code for this"):
        k = Kit(tmp_path, Eyes(), Reader())
        k.judged = []
        k.agent._judge = lambda q: k.judged.append(q) or (says[len(k.judged) - 1] if len(k.judged) <= len(says) else "")
        name = k.store.add(png())
        k.graph.update_state({"configurable": {"thread_id": "t"}}, {"messages": [
            picture_message(asked, name, text, copied=True), AIMessage(answer, additional_kwargs={"picture": name, "picture_text": text})]})
        return k
    return make


def test_the_laptop_conversation(chat):
    k = chat(NEW_TOPIC, LAST_ANSWER)
    assert k.ask("give me the java code for the printing fibonacci series") == "chat answer" and k.state["intent"] == "chat"
    assert k.ask("can you give me the same code in c") == "chat answer" and k.state["intent"] == "chat"  # Fibonacci, not the graph
    assert "fibonacci" in str(SEEN[-1]) and "NEW message: can you give me the same code in c" in k.judged[-1]


@pytest.mark.parametrize("message, about, intent", [
    ("explain the code", LAST_ANSWER, "chat"), ("how do i compile it", LAST_ANSWER, "chat"), ("change green to orange", LAST_ANSWER, "chat"), ("make the lines thicker", "", "picture"), ("use of pointers in c", LAST_ANSWER, "chat"),
    ("what does the red curve show", PICTURE, "picture"), ("make an excel sheet from this", PICTURE, "document"), ("write a poem about it", PICTURE, "chat"),
    ("write a python program to sort a list", NEW_TOPIC, "chat"), ("what is the latest version of python", NEW_TOPIC, "research"),
    ("delete all files in downloads", PICTURE, "unsupported"), ("search the web for desmos", PICTURE, "research")])
def test_where_a_message_goes(chat, message, about, intent):
    k = chat(about)
    k.intent = "research" if intent == "research" else "chat"
    decided = k.graph.nodes["supervisor"].invoke(k.with_message(message))
    assert decided["intent"] == intent


def test_the_model_is_not_asked_when_it_is_clear(chat):
    k = chat()
    for message in ("what are the formulas in the image", "organize my downloads", "google desmos"):
        k.graph.nodes["supervisor"].invoke(k.with_message(message))
    assert k.judged == []


def test_an_old_picture_is_forgotten_after_a_while(chat):
    k = chat(*[NEW_TOPIC] * 9)
    for i in range(6):
        k.ask(f"tell me joke number {i}")
    asked = len(k.judged)
    k.ask("write a haiku about the sea")
    assert len(k.judged) == asked < 7


def test_without_an_answer_the_words_decide(chat):
    k = chat(text=BILL, answer="The total is 957.00.", asked="what is the total")
    assert k.graph.nodes["supervisor"].invoke(k.with_message("how much was the milk?"))["intent"] == "picture"
    assert k.graph.nodes["supervisor"].invoke(k.with_message("write a haiku"))["intent"] == "chat"


def test_the_question_is_short_and_quotes_the_message():
    q = focus_question([picture_message("what is the total", "0" * 32 + ".png", BILL), AIMessage("x" * 5000), HumanMessage("and\nthe milk?")], BILL)
    assert len(q) < 1200 and q.endswith("NEW message: and the milk?") and "SRI SAI STORES" in q
    assert "(none, it is a photo)" in focus_question([HumanMessage("a"), AIMessage("b"), HumanMessage("c")], "")


def test_a_model_that_fails_gives_no_answer():
    def broken():
        raise ConnectionError("down")
    assert make_judge(broken)("q") == "" and make_judge(lambda: FakeListChatModel(responses=["no json"]))("q") == ""


# ---------------------------------------------------------------- does it need the web?
@pytest.fixture
def router(tmp_path):
    def decide(message, intent, needs=GENERAL, before=()):
        (tmp_path / "x").mkdir()
        k = Kit(tmp_path / "x", Eyes(), Reader())
        asked = []
        graph = build_graph(k.chat, lambda m: RouteDecision(reason="r", intent=intent), InMemorySaver(), need_judge=lambda q: asked.append(q) or needs)
        return graph.nodes["supervisor"].invoke({"messages": [*before, HumanMessage(message)]})["intent"], asked
    return decide


EARLIER = (HumanMessage("who is the ceo of nvidia"), AIMessage("Jensen Huang [1]."))


def test_general_knowledge_is_not_searched(router):
    assert router("what is the capital of france", "research") == ("chat", ["what is the capital of france"])


@pytest.mark.parametrize("message, needs, before, intent, asks", [
    ("who is the ceo of nvidia", GENERAL, (), "research", 0), ("best phones under 20000", CURRENT, (), "research", 1), ("search who wrote hamlet", GENERAL, (), "research", 0), ("how old is he", GENERAL, EARLIER, "research", 0),
    ("is sunflower oil good for health", GENERAL, EARLIER, "chat", 1), ("who wrote romeo and juliet", "", (), "research", 1)])
def test_when_the_web_is_asked(router, message, needs, before, intent, asks):
    decided, asked = router(message, "research", needs, before)
    assert (decided, len(asked)) == (intent, asks)


@pytest.mark.parametrize("message, intent", [("make a html page with a login form", "chat"), ("write unit tests for a function", "chat"), ("make a study plan for 7 days", "chat"), ("leave letter to class teacher for my brother", "chat"),
                                             ("make a report about solar energy", "document"), ("read /etc/passwd", "document"), ("summarise my resume", "document"), ("save it as a word file", "document")])
def test_a_file_only_when_one_is_asked_for(router, message, intent):
    assert router(message, "document")[0] == intent


@pytest.mark.parametrize("message, intent", [("make it shorter", "document"), ("hindi me likho", "document"), ("explain it in simple words", "chat"), ("what is a solar panel made of", "chat")])
def test_after_a_document_was_made(router, message, intent):
    saved = (HumanMessage("write a report about solar energy as a pdf"), AIMessage("Saved ~/assistant_workspace/generated_documents/pdfs/solar_energy.pdf (PDF, 41 KB)."))
    assert router(message, "chat", before=saved)[0] == intent


@pytest.mark.parametrize("message, needs, intent, asks", [
    ("current lts version of node js?", GENERAL, "research", 0), ("who is the ceo of google", GENERAL, "research", 0), ("which python version is latest", "", "research", 0), ("what is the price of an iphone", CURRENT, "research", 1), ("explain the new syntax of match in python", GENERAL, "chat", 1),
    ("explain recursion with an example", CURRENT, "chat", 0)])
def test_what_changes_with_time_is_searched(router, message, needs, intent, asks):
    decided, asked = router(message, "chat", needs)
    assert (decided, len(asked)) == (intent, asks)


@pytest.mark.parametrize("message, steps", [("what does the green curve show", False), ("which one is the ellipse", False), ("explain this in detail", True), ("solve it", True)])
def test_a_simple_question_gets_a_short_answer(chat, message, steps):
    k = chat(PICTURE)
    k.ask(message)
    assert k.state["intent"] == "picture" and ("Step 1" in str(SEEN[-1][0].content)) is steps


@pytest.mark.parametrize("message, before, whole", [
    ("java code for bubble sort", "", True), ("python function to reverse a string", "", True), ("now in java", "```python\nx\n```", True), ("make it faster", "```python\nx\n```", True),
    ("make it faster", "Run every day.", False), ("explain the code", "```python\nx\n```", False), ("what is a python decorator", "", False), ("how do i cook toor dal", "```python\nx\n```", False),
    ("put this code in a pdf", "```python\nx\n```", False), ("my python code gives IndexError what to do", "", False), ("java vs python which is better", "", False)])
def test_when_a_whole_program_is_wanted(message, before, whole):
    assert wants_a_program(message, before) is whole


def test_the_note_is_next_to_the_request_and_not_kept(chat):
    k = chat(NEW_TOPIC)
    k.ask("java code for bubble sort")
    assert SEEN[-1][-1].content.startswith("java code for bubble sort") and "ONE ``` code block" in SEEN[-1][-1].content
    assert k.state["messages"][-2].content == "java code for bubble sort"


@pytest.mark.parametrize("text, before, language, complete", [
    ("java code for bubble sort", "", "Java", "public class"), ("make it faster", "Here:\n```python\nx\n```", "Python", ""), ("same in c", "```java\nx\n```", "C", "includes and main"), ("isko c me likho", "```java\nx\n```", "C", "main"),
    ("can you give me the same code in c", "```java\nx\n```", "C", "includes and main"), ("write a program to sort a list", "", "Python", ""), ("make it faster", "```c\nx\n```", "C", "includes")])
def test_the_note_names_the_right_language_only(text, before, language, complete):
    note = program_note(text, before)
    assert f"Write it in {language}." in note and complete in note
    assert not any(other in note for other in ("Java", "C++", "Python", "Rust") if other != language)


@pytest.mark.parametrize("message", ["who was the first president of india", "who is the king in chess", "what does a ceo do", "write a news article about a school", "who is my manager",
                                     "make a new version of this email", "the price is wrong in my code", "how to update node version"])
def test_words_that_only_sound_current(message):
    assert not surely_changes(message)


def test_the_picture_part_sees_only_its_own_turns(chat):
    k = chat(NEW_TOPIC, PICTURE, text=BILL, answer="The total is 957.00.", asked="what is the total")
    k.ask("write a python program for gst")
    k.ask("and how much was the milk?")
    seen = str(k.eyes.seen[-1])
    assert k.state["intent"] == "picture" and "what is the total" in seen and "gst" not in seen and "chat answer" not in seen


@pytest.mark.parametrize("message, intent", [("now write one for my client about the delay", "chat"), ("write a short article about the latest ai news", "research"),
                                             ("who won the match yesterday", "research"), ("draft a reply to him", "chat")])
def test_a_text_to_write_is_not_searched(router, message, intent):
    email = (HumanMessage("write a leave email to my manager"), AIMessage("Subject: Leave"))
    assert router(message, "research", CURRENT, email)[0] == intent


def test_a_change_to_a_program_after_the_picture_goes_to_the_chat(chat):
    k = chat(NEW_TOPIC, LAST_ANSWER, text=BILL, answer="The total is 957.00.", asked="what is the total")
    k.chat.responses = ["```python\nprices = [1]\n```"] * 3
    k.ask("write a python program for gst")
    k.intent = "research"  # what the real router said
    k.ask("ask the user for the prices")
    assert k.state["intent"] == "chat"
