"""Saving the previous answer as one or several files, word for word.

Laptop, 30 Dec 2026: after a Telugu letter, "put this document and pdf and give me both the files" made one PDF with nothing but
its title, and showed the text of an old picture below it."""

from __future__ import annotations

import pytest
from docx import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pypdf import PdfReader

from app.agents.document_agent import DocRequest, DocumentAgent
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.main import new_replies
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.document_tools import DocumentTools
from app.tools.file_requests import requested_formats, saves_previous_answer
from app.tools.pictures import picture_message, picture_of, text_of

CFG = {"configurable": {"thread_id": "t"}}
LETTER = ("మనోజ్‌కి రాసే లేఖ ఇక్కడ ఉంది.\n\nప్రియమైన మనోజ్,\n\nరేపు నా పుట్టినరోజు. నువ్వు తప్పకుండా రావాలి.\n\nత్వరలో కలుద్దాం.\n\n"
          "నీ ప్రియ స్నేహితుడు,\nViishhnu")
PAGE = "$6x + 2y = 2\\lambda x$\n$2x + 6y = 2\\lambda y$"
EXPLAINED = "The page shows two equations. Halve both equations and put them into a matrix. This gives an eigenvalue problem."


class Kit:
    def __init__(self, tmp_path, request, text="# Telugu Letter to Manoj\n\nTelugu Letter to Manoj"):
        (tmp_path / "ws").mkdir()
        self.guard = PathGuard(tmp_path / "ws", [])
        self.out = tmp_path / "ws/generated_documents"
        self.written: list = []

        def write(messages):
            self.written.append(messages)
            return text if isinstance(text, str) else text.pop(0)

        agent = DocumentAgent(DocumentTools(self.guard, AuditLog(tmp_path / "a.jsonl"), self.out), parser=lambda m: request.model_copy(),
                              text_writer=write, table_writer=lambda m: None, answerer=lambda m: "")
        self.graph = build_graph(FakeListChatModel(responses=["chat answer"] * 5), lambda m: RouteDecision(reason="r", intent="document"),
                                 InMemorySaver(), document_agent=agent)

    def after(self, *messages):
        self.graph.update_state(CFG, {"messages": list(messages)})
        return self

    def ask(self, text):
        self.state = self.graph.invoke({"messages": [HumanMessage(text)]}, CFG)
        return new_replies(self.state)

    def files(self):
        return {p.name: p for p in self.out.rglob("*.*") if ".sources" not in p.parts}


def request(**kw):
    return DocRequest(**{"action": "write", "format": "pdf", "source": "new", "path": "", "title": "Telugu Letter to Manoj",
                         "filename": "telugu_letter", **kw})


CHAT = (picture_message("explain this", "a.png", PAGE, copied=True), AIMessage(EXPLAINED, additional_kwargs={"picture": "a.png", "picture_text": PAGE}),
        HumanMessage("write a letter to my friend manoj in telugu"), AIMessage(LETTER))


def test_the_laptop_conversation(tmp_path):
    k = Kit(tmp_path, request()).after(*CHAT)
    replies = k.ask("put this document and pdf and give me both the files")
    assert set(k.files()) == {"telugu_letter.docx", "telugu_letter.pdf"} and not k.written  # the letter itself, no new text
    word = [p.text for p in Document(k.files()["telugu_letter.docx"]).paragraphs]
    assert word[0] == "ప్రియమైన మనోజ్," and "రేపు నా పుట్టినరోజు. నువ్వు తప్పకుండా రావాలి." in word
    assert "Viishhnu" in PdfReader(k.files()["telugu_letter.pdf"]).pages[0].extract_text()
    assert len(replies) == 2 and all(r.startswith("Saved ") and r.count("Saved") == 1 for r in replies)  # a card for each
    last = k.state["messages"][-1]
    assert not picture_of(last) and not text_of(last)  # the old picture has nothing to do with it


@pytest.mark.parametrize("asked", ["save it as a pdf", "put this in a pdf", "give me this as pdf", "make a pdf of the letter", "download as pdf", "pdf",
                                   "convert this to pdf", "isko pdf me save karo", "can you put the above answer in a PDF file please",
                                   "write this in a pdf"])
def test_the_previous_answer_is_saved_word_for_word(tmp_path, asked):
    k = Kit(tmp_path, request()).after(*CHAT[2:])
    k.ask(asked)
    assert not k.written and "Viishhnu" in PdfReader(k.files()["telugu_letter.pdf"]).pages[0].extract_text()


@pytest.mark.parametrize("asked", ["make a pdf about solar panels", "write a letter to Ravi as a pdf", "translate this to English and save it as a pdf",
                                   "make it shorter and save it as a pdf", "create a pdf with 5 tips for this summer", "summarise this in a pdf",
                                   "make this more formal and put it in a pdf"])
def test_a_new_text_is_written_by_the_model(asked):
    assert not saves_previous_answer(asked)


def test_also_when_the_model_thinks_it_is_no_document_task(tmp_path):
    k = Kit(tmp_path, request(action="not_document", format="none")).after(*CHAT[2:])
    k.ask("give me this letter as a word file")
    assert list(k.files()) == ["telugu_letter.docx"]


def test_without_an_answer_before_nothing_changes(tmp_path):
    k = Kit(tmp_path, request(), text="# Tea\n\nTea is good.")
    k.ask("save this as a pdf")
    assert k.written


@pytest.mark.parametrize("asked, formats", [
    ("put this document and pdf and give me both the files", ["docx", "pdf"]), ("save it as word and pdf", ["docx", "pdf"]),
    ("a pdf document and a word document please", ["pdf", "docx"]), ("give me pdf, word & excel", ["pdf", "docx", "xlsx"]),
    ("pdf aur word dono me do", ["pdf", "docx"]), ("save as pdf", ["pdf"]), ("make a document", []),
    ("convert report.pdf to word", ["docx"]), ("turn the pdf into a word document", ["docx"]), ("put it in a markdown file and a text file", ["md", "txt"]),
    ("make a pdf about word and its history", ["pdf"])])
def test_the_formats_in_a_message(asked, formats):
    assert requested_formats(asked) == formats


def test_a_new_text_in_two_formats_is_written_once(tmp_path):
    k = Kit(tmp_path, request(title="Tea", filename="tea"), text="# Tea\n\nTea is good.")
    assert len(k.ask("make a pdf and a word document about tea")) == 2
    assert set(k.files()) == {"tea.docx", "tea.pdf"} and len(k.written) == 1


def test_a_text_that_is_only_its_title_is_no_document(tmp_path):
    k = Kit(tmp_path, request(title="Tea", filename="tea"), text=["# Tea\n\nTea", "# Tea\n\nTea is good."])
    k.ask("make a pdf about tea")
    assert len(k.written) == 2 and "Tea is good." in PdfReader(k.files()["tea.pdf"]).pages[0].extract_text()


def test_when_there_is_never_more_than_a_title(tmp_path):
    k = Kit(tmp_path, request(title="Tea", filename="tea"))
    assert "didn't make a file" in k.ask("make a pdf about tea")[0] and not k.files()


def test_everyday_words_do_not_bring_an_old_picture_back():
    from app.tools.pictures import picture_asked_about
    for asked in ("put this document and pdf and give me both the files", "make this shorter", "put these into both lists", "explain how both of them work"):
        assert picture_asked_about([*CHAT, HumanMessage(asked)]) is None, asked
    for asked in ("make a pdf of the picture", "is there an eigenvalue and a matrix?"):
        assert picture_asked_about([*CHAT, HumanMessage(asked)]) is not None, asked


def test_translate_and_save(tmp_path):
    """The real model took "translate this to English and save it as a pdf" for reading a file: "Which file should I read?"."""
    english = "Dear Manoj,\n\nTomorrow is my birthday. Please come.\n\nYour friend,\nViishhnu"
    k = Kit(tmp_path, request(action="read", title="Translation to English", filename=""), text=english).after(*CHAT[2:])
    k.ask("translate this to english and save it as a pdf")
    page = PdfReader(next(iter(k.files().values()))).pages[0].extract_text()
    assert "Dear Manoj," in page and "Translation to English" not in page and "Your friend,\nViishhnu" in page  # a letter: no title above it, its own lines
    assert LETTER in [m.content for m in k.written[0]]  # the model sees what to translate


def test_reading_without_a_file_still_asks(tmp_path):
    k = Kit(tmp_path, request(action="read", format="none")).after(*CHAT[2:])
    assert "Which file" in k.ask("read the document")[0]
