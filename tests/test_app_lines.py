"""The app's own lines ("Saved ... (PDF, 60 KB).") must never be written by a model (laptop, 29 Dec 2026).

After one real "Saved letter_to_rahul.pdf ..." the 4B model copied the line: the next letter was
only a made-up "Saved ..." reply (no file), and a Word file contained a "Saved ..." line instead
of the letter.
"""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.document_agent import DocRequest, DocumentAgent
from app.graph.app_lines import (claims_a_file, documents_note, is_app_line, without_app_lines,
                                 without_fake_lines)
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.memory.conversations import memory_reply
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.document_tools import DocumentTools

SAVED = "Saved ~/assistant_workspace/generated_documents/pdfs/letter_to_rahul.pdf (PDF, 60.6 KB)."
FAKE = "Saved ~/assistant_workspace/generated_documents/pdfs/letter_to_friend_dinner.pdf (PDF, 58.2 KB)."
FAKE_WORD = "Saved ~/assistant_workspace/generated_documents/word/letter_to_rahul.docx (DOCX, 12.4 KB)."
# the real model's own variant (the same model, run in the cloud session)
FAKE_WORDS = "Saved ~/assistant_workspace/generated_documents/letters/letter_to_rahul.docx (Word document, 12.4 KB)."
LETTER = "Dear Rahul,\n\nPlease join us for dinner on Sunday with your family.\n\nYours,\nViishhnu"


# ---------------------------------------------------------------- what the model gets to see
def test_the_apps_lines_are_taken_out_of_the_history():
    history = [HumanMessage("explain RAM"), AIMessage("RAM is memory."), HumanMessage("letter to Rahul as a PDF"),
               AIMessage(SAVED), HumanMessage("write a letter to my friend")]
    kept = without_app_lines(history)
    assert [m.content for m in kept] == ["explain RAM", "RAM is memory.", "write a letter to my friend"]
    assert "Saved" not in documents_note(history) and "letter_to_rahul.pdf" in documents_note(history)
    assert "letter to Rahul as a PDF" in documents_note(history)


def test_an_answer_before_the_saved_line_stays():
    history = [HumanMessage("research RAM and save it"), AIMessage("RAM is fast [1]."), AIMessage(SAVED),
               HumanMessage("make it shorter")]
    assert [m.content for m in without_app_lines(history)] == [
        "research RAM and save it", "RAM is fast [1].", "make it shorter"]


def test_saved_facts_are_not_a_pattern_to_copy_either():
    history = [HumanMessage("remember my name is X"), memory_reply("Saved. I'll know this in new conversations too:\n- Your name: X"),
               HumanMessage("what did we discuss about RAM?"), memory_reply('I found 1 earlier chat about "RAM":'),
               HumanMessage("tell me more")]
    assert [m.content for m in without_app_lines(history)] == [
        "what did we discuss about RAM?", 'I found 1 earlier chat about "RAM":', "tell me more"]


def test_nothing_to_note_without_documents():
    assert documents_note([HumanMessage("hi"), AIMessage("Hello!")]) == ""


# ---------------------------------------------------------------- what the model writes
@pytest.mark.parametrize("text", [
    SAVED, FAKE, FAKE_WORD, FAKE_WORDS, "Saved as ~/x/pdfs/a.pdf.", "**Saved** ~/x/pdfs/a.pdf (PDF, 1 KB).", "Updated ~/x/docs/a.docx (DOCX, 9 KB).",
    "I've saved the letter as letter.pdf.", "I have created a PDF document for you.",
    "The PDF has been saved in the pdfs folder.", "Your Word file has been created.",
])
def test_claims_of_a_file(text):
    assert claims_a_file(text)


@pytest.mark.parametrize("text", [
    "Dear Rahul,", "I can save this as a PDF if you want.", "To save a file, press Ctrl+S.",
    "You saved a lot of money.", "Do you want this as a Word document?", "The report was updated last week.",
    "I haven't made a file.", "A PDF is a document format.",
])
def test_not_a_claim_of_a_file(text):
    assert not claims_a_file(text)


def test_fake_lines_are_removed_from_a_written_document():
    assert without_fake_lines(f"{LETTER}\n\n{FAKE}") == LETTER
    assert without_fake_lines(FAKE_WORD) == without_fake_lines(FAKE_WORDS) == ""
    assert without_fake_lines(f"# Letter to Rahul\n\n{FAKE_WORD}") == ""  # a title alone is no letter
    assert without_fake_lines(LETTER) == LETTER


def test_app_lines():
    for text in (SAVED, "Cancelled. The document was not changed."):
        assert is_app_line(AIMessage(text)), text
    assert not is_app_line(AIMessage("Saved by the bell is a TV series.")) and not is_app_line(HumanMessage(SAVED))


# ---------------------------------------------------------------- in the real graph
class Writer:
    def __init__(self, *values):
        self.values, self.seen = list(values), []

    def __call__(self, messages):
        self.seen.append(list(messages))
        return self.values.pop(0)


class Chat(FakeListChatModel):
    seen: list = []

    def _stream(self, messages, *a, **k):
        self.seen.append(list(messages))
        yield from super()._stream(messages, *a, **k)


CFG = {"configurable": {"thread_id": "t"}}


def world(tmp_path, *, chat=("chat reply",), requests=(), texts=(), intent="chat"):
    ws = tmp_path / "ws"
    ws.mkdir()
    tools = DocumentTools(PathGuard(ws, []), AuditLog(tmp_path / "a.jsonl"), ws / "generated_documents")
    writer, model = Writer(*texts), Chat(responses=list(chat), seen=[])
    graph = build_graph(model, lambda _m: RouteDecision(reason="t", intent=intent), InMemorySaver(),
                        document_agent=DocumentAgent(tools, Writer(*requests), writer, Writer(), Writer()))
    graph.update_state(CFG, {"messages": [HumanMessage("write a short letter in Telugu to Rahul as a PDF"),
                                          AIMessage(SAVED)]})
    return graph, model, writer, tools


def ask(graph, text):
    return graph.invoke({"messages": [HumanMessage(text)]}, CFG)["messages"][-1].content


def seen_text(messages):
    return "\n".join(str(m.content) for m in messages)


def test_the_laptop_letter_is_written_in_the_chat(tmp_path):
    graph, model, _w, tools = world(tmp_path, chat=[LETTER])
    assert ask(graph, "write a letter to my friend in telugu asking to meet for dinner") == LETTER
    assert SAVED not in seen_text(model.seen[0]) and "letter_to_rahul.pdf" in str(model.seen[0][0].content)


def test_a_made_up_saved_line_is_never_shown(tmp_path):
    graph, model, _w, tools = world(tmp_path, chat=[FAKE, LETTER])
    assert ask(graph, "write a letter to my friend asking to meet for dinner") == LETTER  # asked again, afresh
    assert len(model.seen) == 2 and len(model.seen[1]) == 2  # the second time without the conversation
    assert tools.own_documents() == []


def test_when_the_model_insists_the_answer_is_honest(tmp_path):
    graph, _m, _w, _t = world(tmp_path, chat=[FAKE, FAKE])
    reply = ask(graph, "write a letter to my friend asking to meet for dinner")
    assert "(PDF" not in reply and "haven't made a file" in reply


def test_a_claim_next_to_a_real_answer_is_corrected(tmp_path):
    graph, _m, _w, _t = world(tmp_path, chat=[f"{LETTER}\n\nI've saved the letter as letter.pdf."])
    reply = ask(graph, "write a letter to Rahul")
    assert reply.startswith(LETTER) and "letter.pdf" not in reply and "haven't made a file" in reply


def test_the_word_letter_contains_the_letter(tmp_path):
    req = DocRequest(action="write", format="docx", source="new", path="", title="Letter to Rahul", filename="letter")
    graph, _m, writer, tools = world(tmp_path, requests=[req], texts=[FAKE_WORD, LETTER], intent="document")
    assert "letter.docx" in ask(graph, "write a letter in Hindi to Rahul as a Word document")
    assert SAVED not in seen_text(writer.seen[0])  # the pattern isn't there to copy
    assert len(writer.seen[1]) == 2  # asked again without the conversation
    [path] = tools.own_documents()
    text = tools.editable_text(path)
    assert "join us for dinner" in text and "12.4 KB" not in text


def test_no_file_is_better_than_a_file_with_a_made_up_line(tmp_path):
    req = DocRequest(action="write", format="docx", source="new", path="", title="Letter", filename="letter")
    graph, _m, _w, tools = world(tmp_path, requests=[req], texts=[FAKE_WORD, FAKE_WORD], intent="document")
    reply = ask(graph, "write a letter to Rahul as a Word document")
    assert tools.own_documents() == [] and "try again" in reply.lower() and "(DOCX" not in reply


def test_the_system_prompt_is_one_message(tmp_path):
    graph, model, _w, _t = world(tmp_path, chat=[LETTER])
    ask(graph, "write a letter to Rahul")
    assert [type(m) for m in model.seen[0]] == [SystemMessage, HumanMessage]


# ---------------------------------------------------------------- the app's notes below an answer
def test_the_apps_notes_are_not_part_of_the_answer():
    """"put that in a PDF" saved "(I stopped here because the text kept repeating itself ...)" too."""
    from app.graph.app_lines import NO_FILE_NOTE, without_app_notes
    from app.graph.loops import CHECK_TELUGU, stopped_note
    from app.memory.promises import NOT_SAVED_NOTE

    for note in (NO_FILE_NOTE, NOT_SAVED_NOTE, stopped_note("in Telugu"), stopped_note("in English"), f"---\n\n{CHECK_TELUGU}"):
        assert without_app_notes(f"{LETTER}\n\n{note}") == LETTER, note
    assert without_app_notes(LETTER) == LETTER
    [m] = without_app_lines([AIMessage(f"{LETTER}\n\n{NO_FILE_NOTE}")])
    assert m.content == LETTER  # nothing there to copy


def test_a_note_never_reaches_a_document(tmp_path):
    from app.graph.app_lines import NO_FILE_NOTE

    req = DocRequest(action="write", format="txt", source="previous_reply", path="", title="Letter", filename="letter")
    graph, _m, _w, tools = world(tmp_path, requests=[req], intent="document")
    graph.update_state(CFG, {"messages": [HumanMessage("write a letter"), AIMessage(f"{LETTER}\n\n{NO_FILE_NOTE}")]})
    ask(graph, "put that in a text file")
    [path] = tools.own_documents()
    assert "haven't made a file" not in path.read_text() and "Viishhnu" in path.read_text()


def test_the_previous_answer_is_without_notes_everywhere():
    from app.agents.document_agent import last_turn
    from app.graph.app_lines import NO_FILE_NOTE

    assert last_turn([HumanMessage("x"), AIMessage(f"{LETTER}\n\n{NO_FILE_NOTE}")]) == (LETTER, None)  # also for "add that"


# ---------------------------------------------------------------- Telugu needs a second look
TELUGU = "ప్రియమైన రాహుల్,\n\nఆదివారం మా ఇంటికి భోజనానికి రా.\n\nవిష్ణు"


def test_a_telugu_document_comes_with_a_warning(tmp_path):
    req = DocRequest(action="write", format="txt", source="new", path="", title="Letter", filename="letter")
    graph, _m, _w, tools = world(tmp_path, requests=[req, req], texts=[TELUGU, LETTER], intent="document")
    reply = ask(graph, "write a letter in Telugu to Rahul as a text file")
    assert reply.startswith("Saved ") and "check the Telugu" in reply
    assert "check the Telugu" not in tools.own_documents()[0].read_text()
    assert "check the Telugu" not in ask(graph, "write a letter to Rahul as a text file")


def test_a_telugu_letter_in_the_chat_comes_with_a_warning(tmp_path):
    graph, _m, _w, _t = world(tmp_path, chat=[TELUGU, "నమస్తే! బాగున్నాను."])
    reply = ask(graph, "write a letter to my friend in telugu")
    assert reply.startswith(TELUGU) and "check the Telugu" in reply.split("---")[1]  # outside the letter
    assert "check the Telugu" not in ask(graph, "ela unnavu")  # small talk needs no warning


def test_emails_and_documents_get_the_right_date(tmp_path):
    from datetime import date, timedelta

    today = date.today()
    friday = today + timedelta(days=(4 - today.weekday()) % 7 or 7)
    wrong = friday + timedelta(days=1)
    text = f"Dear Ravi,\n\nI need leave on Friday, {wrong.day} {wrong:%B %Y}.\n\nYours,\nVishnu"
    right = f"Friday, {friday.day} {friday:%B %Y}."
    req = DocRequest(action="write", format="txt", source="new", path="", title="Leave", filename="leave")
    graph, _m, _w, _t = world(tmp_path, chat=[text])
    assert right in ask(graph, "write an email to Ravi asking for leave on Friday")
    (tmp_path / "doc").mkdir()
    graph, _m, _w, tools = world(tmp_path / "doc", requests=[req], texts=[text], intent="document")
    ask(graph, "write a letter to Ravi asking for leave on Friday as a text file")
    assert right in tools.own_documents()[0].read_text()
