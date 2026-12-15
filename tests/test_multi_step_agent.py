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


# ---------------------------------------------------------------- "...and save it in /reports"
from langgraph.types import Command  # noqa: E402

from app.agents.document_agent import requested_folder  # noqa: E402
from app.agents.file_agent import FileAgent  # noqa: E402
from app.agents.research_agent import candidate_queries, tidy_query  # noqa: E402
from app.tools.file_tools import FileTools  # noqa: E402

NIPAH = ("create a folder /reports inside /assistant_workspace  and research on Nipha virus and put the info "
         "in a pdf and save that pdf inside the /reports folder")


@pytest.mark.parametrize("text, folder", [
    (NIPAH, "/reports"),
    ("write a trip plan as a PDF and save it in Documents/trips", "Documents/trips"),
    ("put the summary in a word document and store it in the reports folder", "reports"),
    ("save it in a folder called notes", "notes"),
    ("create a folder reports and put the pdf in it", "reports"),
    ("put that into a PDF in ~/Downloads", "~/Downloads"),
    ("save it to my Downloads folder", "Downloads"),
    ("research solar panels and put it in a PDF", None),
    ("save the answer as a PDF", None),
    ("what is in the reports folder?", None),            # no save verb: not a save target
])
def test_requested_folder(text, folder):
    assert requested_folder(text) == folder


def test_search_query_loses_file_words_and_unasked_year():
    # seen on the laptop: this query found nothing
    assert candidate_queries("Nipha virus research report PDF 2026", NIPAH) == \
        ["Nipha virus research report", "Nipha virus"]
    assert tidy_query("latest Ubuntu LTS 2026", "what is the latest ubuntu LTS") == "latest Ubuntu LTS 2026"
    assert tidy_query("solar cost India 2024", "solar cost in India in 2024") == "solar cost India 2024"


def test_empty_search_tries_a_shorter_query_and_names_busy_engines(home):
    class Picky(FakeSearch):
        unresponsive = ["google", "bing"]

        def search(self, query, limit=8):
            self.queries.append(query)
            return RESULTS if query == "Nipha virus" else []

    audit = AuditLog(home / "audit.jsonl")

    def research(search):
        return ResearchAgent(search, FakeFetcher(PAGES), audit,
                             Recorder(SearchQuery(query="Nipha virus research report")),
                             Recorder("It spreads from bats [1]."), today=lambda: date(2026, 12, 10))

    picky = Picky()
    text, ok = research(picky).run({"messages": [HumanMessage("research on Nipha virus")]}, CFG)
    assert ok and picky.queries == ["Nipha virus research report", "Nipha virus"]

    class Nothing(Picky):
        def search(self, query, limit=8):
            self.queries.append(query)
            return []

    text, ok = research(Nothing()).run({"messages": [HumanMessage("research on Nipha virus")]}, CFG)
    assert not ok and "didn't respond (google, bing)" in text


def make_with_files(home, parser):
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads"])
    audit = AuditLog(home / "audit.jsonl")
    out = home / "assistant_workspace" / "generated_documents"
    files = FileTools(guard, audit)
    document = DocumentAgent(DocumentTools(guard, audit, out), parser, Recorder(), Recorder(), Recorder(),
                             file_tools=files)
    research = ResearchAgent(FakeSearch(RESULTS), FakeFetcher(PAGES), audit,
                             Recorder(SearchQuery(query="Nipha virus research report PDF 2026")),
                             Recorder("Ubuntu 26.04 came out in April 2026 [1]."), today=lambda: date(2026, 12, 10))
    graph = build_graph(FakeListChatModel(responses=["chat"]),
                        lambda _m: RouteDecision(reason="t", intent="multi_step"), InMemorySaver(),
                        file_agent=FileAgent(files, lambda _m: None), document_agent=document,
                        research_agent=research, multi_step_agent=MultiStepAgent(research, document, audit))
    return graph, out, research


def test_research_pdf_saved_into_named_folder_after_approval(home):
    parser = Recorder(DocRequest(action="write", format="pdf", source="new", path="", title="Nipah", filename="nipah"))
    graph, out, research = make_with_files(home, parser)
    first = graph.invoke({"messages": [HumanMessage(NIPAH)]}, CFG)
    assert research.search.queries == ["Nipha virus research report"]       # no PDF, no 2026
    pause = first["__interrupt__"][0].value
    assert pause["type"] == "file_plan_approval"
    assert (out / "nipah.pdf").exists()                                    # saved first, nothing moved yet
    done = graph.invoke(Command(resume={"approved": True}), CFG)
    target = home / "assistant_workspace" / "reports" / "nipah.pdf"
    assert target.exists() and not (out / "nipah.pdf").exists()
    assert done["messages"][-1].content.startswith("Done: Move")


def test_declined_move_keeps_the_document(home):
    parser = Recorder(DocRequest(action="write", format="pdf", source="new", path="", title="", filename="nipah"))
    graph, out, _ = make_with_files(home, parser)
    graph.invoke({"messages": [HumanMessage(NIPAH)]}, CFG)
    graph.invoke(Command(resume={"approved": False}), CFG)
    assert (out / "nipah.pdf").exists() and not (home / "assistant_workspace" / "reports").exists()


def test_folder_outside_the_allowed_ones_keeps_the_document(home):
    parser = Recorder(DocRequest(action="write", format="pdf", source="new", path="", title="", filename="n"))
    graph, out, _ = make_with_files(home, parser)
    replies = new_replies(graph, "research it, put it in a pdf and save it in /etc/reports")
    assert (out / "n.pdf").exists()
    assert "didn't put it in /etc/reports" in replies[-1] and "outside the allowed folders" in replies[-1]


def test_research_for_a_document_asks_for_paragraphs(home):
    from app.agents.research_agent import DOCUMENT_STYLE

    parser = Recorder(DocRequest(action="write", format="pdf", source="new", path="", title="", filename="u"))
    answer = Recorder("The latest LTS is Ubuntu 26.04 [1].")
    graph, _, _, _ = make(home, parser, answer=answer)
    new_replies(graph, "Find the latest Ubuntu LTS release and put it in a PDF")
    assert DOCUMENT_STYLE in answer.seen[0][0].content


# ---------------------------------------------------------------- laptop run, 15 Dec 2026
GRADIENT = ("create a folder /ML  inside /assistant_workspace and research on Types of gradient descents "
            "and their uses and put the info in a pdf and save that pdf inside the /reports folder")


def test_folder_to_create_is_in_the_same_approval_and_done_names_the_destination(home):
    # seen on the laptop: "/ML" was never created, and "Done: Move .../gradient_descents.pdf" didn't say
    # where the PDF went, so the next request looked for it in generated_documents/
    parser = Recorder(DocRequest(action="write", format="pdf", source="new", path="", title="Gradient descent",
                                 filename="gradient_descents"))
    graph, out, _ = make_with_files(home, parser)
    first = graph.invoke({"messages": [HumanMessage(GRADIENT)]}, CFG)
    summary = first["__interrupt__"][0].value["summary"]
    assert "ML" in summary and "reports" in summary  # one approval for both
    done = graph.invoke(Command(resume={"approved": True}), CFG)
    ws = home / "assistant_workspace"
    assert (ws / "ML").is_dir() and (ws / "reports" / "gradient_descents.pdf").exists()
    text = done["messages"][-1].content
    assert text.startswith("Done: Create") and "gradient_descents.pdf to " in text
    assert text.split(" to ")[-1].startswith(str(ws / "reports")) or "/reports." in text


def test_created_folders_are_read_from_the_message():
    from app.agents.document_agent import created_folders

    assert created_folders(GRADIENT) == ["/assistant_workspace/ML"]
    assert created_folders("create another folder /ML in the /assistant_workspace and move it") == \
        ["/assistant_workspace/ML"]
    assert created_folders("make a new directory named gen_ai in Documents") == ["Documents/gen_ai"]
    assert created_folders("research X and save it in /reports") == []
