"""Multi-step agent (research, then save as a document) inside the real graph, with fakes."""

from __future__ import annotations

from datetime import date

import pytest
from pypdf import PdfReader
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.document_agent import DocRequest, DocumentAgent
from app.agents.multi_step_agent import FILE_OPS_REPLY, MultiStepAgent, format_from_words
from app.agents.research_agent import ResearchAgent, SearchQuery
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.document_tools import DocumentTools, parse_markdown
from app.tools.web_tools import Page, SearchResult, WebError
from tests.test_research_agent import FakeFetcher, FakeSearch, Recorder

CFG = {"configurable": {"thread_id": "t"}}

RESULTS = [SearchResult("Ubuntu releases", "https://ubuntu.example/releases", "snippet")]
PAGES = {"https://ubuntu.example/releases":
         Page("https://ubuntu.example/releases", "Ubuntu releases", "Ubuntu 26.04 LTS came out in April 2026.")}


@pytest.fixture
def home(tmp_path):
    (tmp_path / "assistant_workspace" / ".trash").mkdir(parents=True)
    (tmp_path / "Downloads").mkdir()
    return tmp_path


def make(home, parser, *, search=None, answer=None, text_writer=None):
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads"])
    audit = AuditLog(home / "audit.jsonl")
    out = home / "assistant_workspace" / "generated_documents"
    text_writer = text_writer or Recorder()
    doc_answer = Recorder("It is about cats.")
    document = DocumentAgent(DocumentTools(guard, audit, out), parser, text_writer, Recorder(), doc_answer)
    research = ResearchAgent(search or FakeSearch(RESULTS), FakeFetcher(PAGES), audit,
                             Recorder(SearchQuery(query="latest ubuntu lts")),
                             answer or Recorder("The latest LTS is Ubuntu 26.04 [1]."),
                             today=lambda: date(2026, 12, 10))
    graph = build_graph(FakeListChatModel(responses=["chat"]),
                        lambda _m: RouteDecision(reason="t", intent="multi_step"), InMemorySaver(),
                        document_agent=document, research_agent=research,
                        multi_step_agent=MultiStepAgent(research, document, audit))
    return graph, out, audit, text_writer


def new_replies(graph, text):
    msgs = graph.invoke({"messages": [HumanMessage(text)]}, CFG)["messages"]
    last_user = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
    return [m.content for m in msgs[last_user + 1:] if isinstance(m, AIMessage)]


def test_research_then_pdf_saves_the_cited_answer(home):
    parser = Recorder(DocRequest(action="write", format="pdf", source="new", path="",
                                 title="Ubuntu LTS", filename="ubuntu"))
    graph, out, audit, text_writer = make(home, parser)
    replies = new_replies(graph, "Find the latest Ubuntu LTS release and put it in a PDF")
    assert len(replies) == 2
    assert "Ubuntu 26.04 [1]" in replies[0] and "https://ubuntu.example/releases" in replies[0]
    assert replies[1].startswith("Saved ") and "ubuntu.pdf" in replies[1]
    saved = " ".join(p.extract_text() for p in PdfReader(out / "ubuntu.pdf").pages)
    assert "Ubuntu 26.04" in saved and "https://ubuntu.example/releases" in saved
    assert text_writer.seen == []  # the document came from the research, not from model memory
    plan = [e for e in audit.tail(30) if e["event"] == "multi_step_plan"][0]
    assert plan["steps"] == ["research", "document"]


def test_failed_research_saves_nothing(home):
    parser = Recorder(DocRequest(action="write", format="pdf", source="new", path="", title="", filename=""))
    graph, out, _, _ = make(home, parser, search=FakeSearch(error=WebError("SearXNG is not running.")))
    replies = new_replies(graph, "Search the latest Google model and save it as a PDF")
    assert replies[0] == "SearXNG is not running."
    assert "didn't save a document" in replies[1]
    assert not out.exists() or not any(out.iterdir())


def test_existing_file_skips_the_web(home):
    (home / "Downloads" / "notes.txt").write_text("Cats sleep a lot.")
    parser = Recorder(DocRequest(action="read", format="none", source="file",
                                 path="Downloads/notes.txt", title="", filename=""))
    search = FakeSearch(RESULTS)
    graph, _, _, _ = make(home, parser, search=search)
    replies = new_replies(graph, "Read Downloads/notes.txt and tell me what it is about")
    assert replies == ["It is about cats."]
    assert search.queries == []


def test_parser_failure_uses_format_words(home):
    def broken(_messages):
        raise ValueError("bad JSON")

    graph, out, _, _ = make(home, broken)
    replies = new_replies(graph, "Look up the latest Ubuntu LTS and make a Word document")
    assert replies[1].startswith("Saved ") and ".docx" in replies[1]


def test_no_document_means_research_only(home):
    parser = Recorder(DocRequest(action="not_document", format="none", source="new",
                                 path="", title="", filename=""))
    graph, _, _, _ = make(home, parser)
    replies = new_replies(graph, "Find the latest Ubuntu LTS and compare it with the previous one")
    assert len(replies) == 1 and "Ubuntu 26.04" in replies[0]


def test_file_changes_are_not_chained(home):
    parser = Recorder(DocRequest(action="not_document", format="none", source="new",
                                 path="", title="", filename=""))
    search = FakeSearch(RESULTS)
    graph, _, _, _ = make(home, parser, search=search)
    assert new_replies(graph, "Move my PDFs to Documents and then search for a PDF reader") == [FILE_OPS_REPLY]
    assert search.queries == []


def test_format_words():
    assert format_from_words("put that into a PDF") == "pdf"
    assert format_from_words("make an excel sheet") == "xlsx"
    assert format_from_words("as a Word document") == "docx"
    assert format_from_words("what is the weather") is None


def test_source_lines_stay_separate_in_documents():
    blocks = parse_markdown("Answer [1].\n\nSources:\n[1] A - https://a.org\n[2] B - https://b.org")
    assert [b.text for b in blocks][-2:] == ["[1] A - https://a.org", "[2] B - https://b.org"]
