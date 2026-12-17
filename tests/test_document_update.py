"""Updating existing documents: approval, trash, own vs user files, route correction."""

from __future__ import annotations

from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agents.document_agent import (DocRequest, DocumentAgent, describe_update, last_answer,
                                       last_saved_document)
from app.agents.multi_step_agent import MultiStepAgent
from app.agents.research_agent import ResearchAgent, SearchQuery
from app.graph.routing import RouteDecision, upgrade_route
from app.graph.workflow import build_graph
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.document_tools import DocumentTools
from app.tools.web_tools import Page, SearchResult
from tests.test_research_agent import FakeFetcher, FakeSearch, Recorder

CFG = {"configurable": {"thread_id": "t"}}


def req(action="update", fmt="pdf", source="previous_reply", path="", title="", filename=""):
    return DocRequest(action=action, format=fmt, source=source, path=path, title=title, filename=filename)


@pytest.fixture
def home(tmp_path):
    (tmp_path / "assistant_workspace" / ".trash").mkdir(parents=True)
    (tmp_path / "Downloads").mkdir()
    return tmp_path


def setup(home, parser, *, text_writer=None, intent="document", research=None):
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads"])
    audit = AuditLog(home / "audit.jsonl")
    tools = DocumentTools(guard, audit, home / "assistant_workspace" / "generated_documents")
    doc = DocumentAgent(tools, parser, text_writer or Recorder(), Recorder(), Recorder())
    multi = MultiStepAgent(research, doc, audit) if research else None
    graph = build_graph(FakeListChatModel(responses=["chat"] * 5),
                        lambda _m: RouteDecision(reason="t", intent=intent), InMemorySaver(),
                        document_agent=doc, research_agent=research, multi_step_agent=multi)
    return graph, tools, audit


def turn(graph, text):
    return graph.invoke({"messages": [HumanMessage(text)]}, CFG)


def seed(graph, tools, answer="Gemini 3.7 Flash came out in August [1]."):
    """A conversation where a PDF was saved earlier, then a new answer was given."""
    path = tools.write_markdown_doc("pdf", "# Google models\n\nGemini 3.7 Flash came out.", filename="google")
    graph.update_state(CFG, {"messages": [
        HumanMessage("find the latest google model and put it in a pdf"),
        AIMessage(f"Saved {tools.guard.display(path)} (PDF, 40 KB)."),
        HumanMessage("what about argon and neon?"),
        AIMessage(answer),
    ]})
    return path


def test_add_previous_answer_updates_after_approval(home):
    graph, tools, audit = setup(home, Recorder(req(title="Argon and Neon")))
    path = seed(graph, tools, "Argon is for heavy reasoning [1].\n\nSources:\n[1] A - https://a.org")
    result = turn(graph, "put this info in the above created pdf")
    summary = result["__interrupt__"][0].value["summary"]
    assert "Update" in summary and "google.pdf" in summary and "+## Argon and Neon" in summary
    assert len(list(path.parent.glob("*.pdf"))) == 1          # nothing written yet

    result = graph.invoke(Command(resume={"approved": True}), CFG)
    reply = result["messages"][-1].content
    assert reply.startswith("Updated ") and "google.pdf" in reply and ".trash" in reply
    assert [p.name for p in path.parent.glob("*.pdf")] == ["google.pdf"]   # same file, no "(1)"
    source = tools.editable_text(path)
    assert "Gemini 3.7 Flash came out." in source and "## Argon and Neon" in source
    assert "[1] A - https://a.org" in source
    assert len(list((home / "assistant_workspace" / ".trash").iterdir())) == 1  # old version kept
    events = [e["event"] for e in audit.tail(30)]
    assert "doc_update_planned" in events and "approved" in events and "doc_replaced" in events


def test_rejected_update_changes_nothing(home):
    graph, tools, _ = setup(home, Recorder(req()))
    path = seed(graph, tools)
    before = path.read_bytes()
    turn(graph, "add this to the pdf")
    result = graph.invoke(Command(resume={"approved": False}), CFG)
    assert result["messages"][-1].content == "Cancelled. The document was not changed."
    assert path.read_bytes() == before
    assert not any((home / "assistant_workspace" / ".trash").iterdir())


def test_model_rewrite_of_named_file(home):
    writer = Recorder("# Google AI models 2026\n\nGemini 3.7 Flash came out.")
    graph, tools, _ = setup(home, Recorder(req(source="new", path="google.pdf")), text_writer=writer)
    seed(graph, tools)
    result = turn(graph, "change the title of google.pdf to Google AI models 2026")
    summary = result["__interrupt__"][0].value["summary"]
    assert "-# Google models" in summary and "+# Google AI models 2026" in summary
    assert "<document>" in writer.seen[0][1].content and "Gemini 3.7 Flash" in writer.seen[0][1].content
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert tools.editable_text(tools.output_dir / "pdfs" / "google.pdf").startswith("# Google AI models 2026")


def test_users_own_file_gets_an_edited_copy(home):
    mine = home / "Downloads" / "notes.md"
    mine.write_text("# Notes\n\nBuy milk.\n")
    writer = Recorder("# Notes\n\nBuy milk.\n\nBuy bread.")
    graph, tools, _ = setup(home, Recorder(req(fmt="md", source="new", path="Downloads/notes.md")),
                            text_writer=writer)
    result = turn(graph, "add 'buy bread' to Downloads/notes.md")
    assert "__interrupt__" not in result
    reply = result["messages"][-1].content
    assert "notes_edited.md" in reply and "left it unchanged" in reply
    assert mine.read_text() == "# Notes\n\nBuy milk.\n"


def test_missing_named_file_is_reported(home):
    graph, tools, _ = setup(home, Recorder(req(path="nothere.pdf")))
    seed(graph, tools)
    assert "can't find nothere.pdf" in turn(graph, "add this to nothere.pdf")["messages"][-1].content


def test_no_document_to_update(home):
    graph, _, _ = setup(home, Recorder(req()))
    assert "Which document" in turn(graph, "add this to the pdf")["messages"][-1].content


def test_create_new_still_creates_a_new_file(home):
    graph, tools, _ = setup(home, Recorder(req(action="write", source="previous_reply", filename="google")))
    seed(graph, tools)
    result = turn(graph, "put this in a new pdf")
    assert "__interrupt__" not in result and "google (1).pdf" in result["messages"][-1].content


def test_research_then_update_in_one_message(home):
    research = ResearchAgent(FakeSearch([SearchResult("Gemini 4", "https://g.org/4", "s")]),
                             FakeFetcher({"https://g.org/4": Page("https://g.org/4", "Gemini 4",
                                                                  "Argon, Neon, Carbon, Hydrogen.")}),
                             AuditLog(home / "a2.jsonl"), Recorder(SearchQuery(query="gemini 4")),
                             Recorder("Gemini 4 has Argon, Neon, Carbon and Hydrogen [1]."),
                             today=lambda: date(2026, 12, 10))
    # the router says "research"; code moves it to multi_step because the message names a PDF
    graph, tools, _ = setup(home, Recorder(req(title="Gemini 4 models")), intent="research",
                            research=research)
    path = seed(graph, tools)
    result = turn(graph, "check argon, neon, carbon models and also put info in the above created pdf")
    assert result["intent"] == "multi_step"
    assert "Gemini 4 has Argon" in result["messages"][-1].content   # answer shown before approval
    assert "__interrupt__" in result
    graph.invoke(Command(resume={"approved": True}), CFG)
    text = tools.editable_text(path)
    assert "## Gemini 4 models" in text and "https://g.org/4" in text


def test_helpers():
    msgs = [AIMessage("An answer"), AIMessage("Saved ~/w/generated_documents/a b (1).pdf (PDF, 4 KB).")]
    assert last_answer(msgs) == "An answer"
    assert last_saved_document(msgs) == "~/w/generated_documents/a b (1).pdf"
    assert "WARNING" in describe_update("x", "a\n" * 100, "a\n")
    state = {"messages": [HumanMessage("what is new in AI? save it as a PDF")]}
    assert upgrade_route({"intent": "research", "route_reason": "r"}, state)["intent"] == "multi_step"
    assert upgrade_route({"intent": "research"}, {"messages": [HumanMessage("weather?")]})["intent"] == "research"
    assert upgrade_route({"intent": "files"}, state)["intent"] == "files"


def test_old_pdf_without_source_keeps_its_structure(home):
    guard = PathGuard(home / "assistant_workspace")
    tools = DocumentTools(guard, AuditLog(home / "a.jsonl"), home / "assistant_workspace" / "generated_documents")
    body = ("Gemini 3.7 Flash came out in August 2026 and is designed as a cost-efficient option for "
            "developers who build software and web workflows every day [1].")
    path = tools.write_markdown_doc("pdf", f"# Google\n\n{body}\n\n## Price\n\nIt is cheap.\n\n- fast\n\n"
                                    "Sources:\n[1] Blog - https://b.org", filename="g")
    (tools.output_dir / ".sources" / "pdfs" / "g.pdf.md").unlink()  # made before sources were kept
    text = tools.editable_text(path)
    assert text.startswith("# Google\n\n") and f"\n\n{body}\n\n" in text
    assert "## Price" in text and "- fast" in text and "[1] Blog - https://b.org" in text


def test_updated_hindi_pdf_reply_says_when_its_font_is_missing(home, monkeypatch):
    from app.tools import pdf_fonts

    family = pdf_fonts.FONT_FILES[pdf_fonts.DEVANAGARI][0]
    monkeypatch.setitem(pdf_fonts.FONT_FILES, pdf_fonts.DEVANAGARI,
                        (family, home / "missing.ttf", home / "missing-Bold.ttf"))
    pdf_fonts.get_fonts.cache_clear()
    try:
        graph, tools, _ = setup(home, Recorder(req(title="हिंदी सारांश")))
        seed(graph, tools, "यह एक छोटा सारांश है।")
        turn(graph, "put this info in the above created pdf")
        reply = graph.invoke(Command(resume={"approved": True}), CFG)["messages"][-1].content
    finally:
        pdf_fonts.get_fonts.cache_clear()
    assert reply.startswith("Updated ") and "sudo apt install fonts-noto-core" in reply


# --- "the previous answer" is only the reply right before (laptop, 17 Dec 2026) ----------------
# "email likho" saved email.md; "hindi me likho" was parsed as "add the previous answer", and
# the newest real answer (skipping the "Saved" line) was an old, confused chat reply, which was
# appended under "## हिंदी में ईमेल" instead of the email being written in Hindi.

CONFUSED = "मैं आपके बारे में नहीं सुन सकता या नहीं जानता कि आप किस बात के लिए अपने CEO को छोड़ रहे हैं।"
EMAIL = "# Email to CEO\n\nSubject: Request for 3-Day Leave\n\nDear [CEO's Name],\n\nI would like to request a 3-day leave."


def seed_email(graph, tools):
    path = tools.write_markdown_doc("md", EMAIL, filename="email")
    graph.update_state(CFG, {"messages": [
        HumanMessage("mera ko uttar likho main ne ceo ko holiday leneke liye 3 din bhukar"),
        AIMessage(CONFUSED),
        HumanMessage("email likho"),
        AIMessage(f"Saved {tools.guard.display(path)} (MD, 673 B)."),
    ]})
    return path


def test_change_right_after_saving_rewrites_the_document_not_an_old_reply(home):
    hindi = "# सीईओ को ईमेल\n\nविषय: 3 दिन की छुट्टी के लिए अनुरोध\n\nआदरणीय [CEO का नाम],"
    writer = Recorder(hindi)
    graph, tools, _ = setup(home, Recorder(req(fmt="md", title="हिंदी में ईमेल")), text_writer=writer)
    path = seed_email(graph, tools)
    result = turn(graph, "hindi me likho")
    summary = result["__interrupt__"][0].value["summary"]
    assert CONFUSED not in summary                        # the old chat reply is not added
    prompt = writer.seen[0][1].content
    assert "<document>" in prompt and "Request for 3-Day Leave" in prompt and "hindi me likho" in prompt
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert tools.editable_text(path).startswith("# सीईओ को ईमेल")


def test_saving_right_after_saving_converts_that_document(home):
    graph, tools, _ = setup(home, Recorder(req(action="write", fmt="pdf")))
    seed_email(graph, tools)
    reply = turn(graph, "put that in a pdf")["messages"][-1].content
    assert reply.startswith("Saved ") and "pdfs/" in reply
    pdf = next((tools.output_dir / "pdfs").glob("*.pdf"))
    text = tools.read(str(pdf)).text
    assert "Request for 3-Day Leave" in text and "नहीं सुन सकता" not in text


def test_previous_answer_is_only_the_reply_right_before(home):
    graph, tools, _ = setup(home, Recorder(req(action="write", fmt="md")))
    graph.update_state(CFG, {"messages": [
        HumanMessage("explain solar panels"), AIMessage("Solar panels turn light into power."),
        HumanMessage("thanks"), AIMessage("You're welcome!"),
    ]})
    reply = turn(graph, "save that as markdown")["messages"][-1].content
    assert reply.startswith("Saved ")
    md = next((tools.output_dir / "mds").glob("*.md")).read_text()
    assert "You're welcome" in md and "Solar panels" not in md   # what "that" points to
