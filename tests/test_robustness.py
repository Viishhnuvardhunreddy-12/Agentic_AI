"""Robustness: the faults from the laptop run of 16 Dec 2026 and spelling slips in names.

Each test replays one line of that run with fake models:
  * "make an Excel sheet with 5 rows of dummy student names and marks" -> marks were empty
  * "you haven't entered marks, please enter them ..." -> "My previous answer has no table"
  * "open the excel file and assign arav mehta marks as 96" -> the file agent refused
The open tool and the file agent were removed later (documents-only, Dec 2026); their tests
went with them.
"""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from openpyxl import Workbook, load_workbook

from app.agents.document_agent import DocRequest, DocumentAgent, TableContent, fit_rows
from app.agents.multi_step_agent import MultiStepAgent
from app.graph.routing import RouteDecision, is_document_content_request
from app.graph.workflow import build_graph
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.clock import parse_clock_question
from app.tools.document_tools import DocumentTools
from app.tools.fuzzy import best_match
from app.tools.sheet_edits import SheetEdits, SheetOp, check_ops
from tests.test_research_agent import Recorder

CFG = {"configurable": {"thread_id": "t"}}


# ---------------------------------------------------------------- the matcher
@pytest.mark.parametrize("word, choices, expected", [
    ("downloadds", ["Downloads", "Documents"], "Downloads"),
    ("documnets", ["Downloads", "Documents"], "Documents"),
    ("DOWNLOADS", ["Downloads"], "Downloads"),                 # case never matters
    ("gen-ai", ["gen_ai", "ML"], "gen_ai"),                    # separators never matter
    ("firefx", ["firefox", "files", "calc"], "firefox"),
    ("mark", ["Name", "Marks", "Phone"], "Marks"),
    ("arav mehta", ["Aarav Mehta", "Riya Shah"], "Aarav Mehta"),
    ("report2", ["report1"], None),                            # numbers differ: a different thing
    ("photo", ["photos", "photon"], None),                     # two equally close: don't guess
    ("xyz", ["xyzw"], None),                                   # too short to judge
    ("budget", ["Downloads", "Documents"], None),              # nothing close
])
def test_best_match(word, choices, expected):
    assert best_match(word, choices) == expected


# ---------------------------------------------------------------- routing
@pytest.mark.parametrize("text, expected", [
    ("open the excel file and assign arav mehta marks as 96", True),
    ("make an Excel sheet with 5 rows of dummy student names and marks", True),
    ("delete Sita from the spreadsheet", True),
    ("change the title of the PDF to Gradient descent", True),
    ("delete report.pdf", False),                               # the whole file: not handled
    ("move the excel file to Documents", False),
    ("rename report.pdf to final.pdf", False),
    ("create a folder ML and put the report there", False),
    ("organize my downloads", False),
])
def test_document_content_requests_are_recognised(text, expected):
    assert is_document_content_request(text) is expected


@pytest.fixture
def home(tmp_path):
    ws = tmp_path / "assistant_workspace"
    (ws / ".trash").mkdir(parents=True)
    (ws / "generated_documents").mkdir()
    (ws / "reports").mkdir()
    (tmp_path / "Downloads").mkdir()
    (tmp_path / "Documents" / "reports").mkdir(parents=True)
    return tmp_path


def doc_setup(home, parser, *, table_writer=None, editor=None, intent="document"):
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads", home / "Documents"])
    audit = AuditLog(home / "audit.jsonl")
    tools = DocumentTools(guard, audit, home / "assistant_workspace" / "generated_documents")
    doc = DocumentAgent(tools, parser, Recorder(), table_writer or Recorder(), Recorder(),
                        sheet_editor=editor)
    graph = build_graph(FakeListChatModel(responses=["chat"] * 5),
                        lambda _m: RouteDecision(reason="model", intent=intent), InMemorySaver(),
                        document_agent=doc, multi_step_agent=MultiStepAgent(None, doc, audit))
    return graph, tools


def marks_sheet(path, marks=("", "", "")):
    wb = Workbook()
    ws = wb.active
    ws.append(["Name", "Marks"])
    for name, mark in zip(["Aarav Mehta", "Riya Shah", "Kabir Rao"], marks):
        ws.append([name, mark or None])
    wb.save(path)
    return path


def test_assigning_marks_in_the_excel_file_reaches_the_document_agent(home):
    editor = Recorder(SheetEdits(sheet="", ops=[SheetOp(op="set_cell", row=2, column="mark", value="96")]))
    parser = Recorder(DocRequest(action="update", format="xlsx", source="new", path="", title="", filename=""))
    graph, tools = doc_setup(home, parser, editor=editor)
    path = marks_sheet(tools.folder_for("xlsx") / "student_marks.xlsx")
    graph.update_state(CFG, {"messages": [HumanMessage("make an excel sheet"),
                                          AIMessage(f"Saved {path} (XLSX, 5 KB). It has 3 rows.")]})
    # starts with "open", but it is about the sheet's contents: not the "I don't manage files" reply
    out = graph.invoke({"messages": [HumanMessage("open the excel file and assign arav mehta marks as 96")]}, CFG)
    assert out["intent"] == "document"
    summary = out["__interrupt__"][0].value["summary"]
    assert "Row 2, Marks: (empty) -> 96" in summary          # "mark" read as the Marks column


def test_you_havent_entered_marks_edits_the_sheet_instead_of_refusing(home):
    # the parser thinks "previous answer"; the answer before was "Saved ...", which has no table
    editor = Recorder(SheetEdits(sheet="", ops=[SheetOp(op="set_cell", row=r, column="Marks", value=v)
                                                for r, v in ((2, "71"), (3, "88"), (4, "64"))]))
    parser = Recorder(DocRequest(action="update", format="xlsx", source="previous_reply", path="",
                                 title="", filename=""))
    graph, tools = doc_setup(home, parser, editor=editor)
    path = marks_sheet(tools.folder_for("xlsx") / "student_marks.xlsx")
    graph.update_state(CFG, {"messages": [HumanMessage("make an excel sheet with 3 students and marks"),
                                          AIMessage(f"Saved {path} (XLSX, 5 KB). It has 3 rows.")]})
    out = graph.invoke({"messages": [HumanMessage(
        "you havent entered marks please enter them as anything above 50 below 100")]}, CFG)
    summary = out["__interrupt__"][0].value["summary"]
    assert "Row 3, Marks: (empty) -> 88" in summary
    assert "fill in values" in editor.seen[0][0].content       # the prompt allows made-up values


def test_rows_that_dont_fit_are_kept_and_an_empty_named_column_is_filled(home):
    writer = Recorder(
        # first answer: names only (one value per row for two columns) - used to be dropped
        TableContent(sheet_name="Students", columns=["Student Name", "Marks"],
                     rows=[["Aarav Mehta"], ["Riya Shah"], ["Kabir Rao"]]),
        # the fill-in call for the empty Marks column
        TableContent(sheet_name="", columns=["Marks"], rows=[["78"], ["91"], ["66"]]),
    )
    parser = Recorder(DocRequest(action="write", format="xlsx", source="new", path="",
                                 title="Student marks", filename="student_marks"))
    graph, tools = doc_setup(home, parser, table_writer=writer)
    out = graph.invoke({"messages": [HumanMessage("make an Excel sheet with 3 rows of dummy student names and marks")]}, CFG)
    assert "It has 3 rows" in out["messages"][-1].content
    ws = load_workbook(tools.folder_for("xlsx") / "student_marks.xlsx").active
    assert [[c.value for c in r] for r in ws.iter_rows(min_row=2)] == [
        ["Aarav Mehta", 78], ["Riya Shah", 91], ["Kabir Rao", 66]]
    assert "no value for the column 'Marks'" in writer.seen[1][-1].content


def test_fit_rows():
    assert fit_rows([["a"], ["b", "1", "extra"], ["", ""]], 2) == [["a", ""], ["b", "1"]]


def test_misspelt_document_name_is_corrected_and_the_reply_says_so(home):
    answerer = Recorder("It lists three students.")
    parser = Recorder(DocRequest(action="read", format="none", source="new", path="studnet_marks.xlsx",
                                 title="", filename=""))
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads"])
    audit = AuditLog(home / "audit.jsonl")
    tools = DocumentTools(guard, audit, home / "assistant_workspace" / "generated_documents")
    doc = DocumentAgent(tools, parser, Recorder(), Recorder(), answerer)
    graph = build_graph(FakeListChatModel(responses=["chat"]), lambda _m: RouteDecision(reason="t", intent="document"),
                        InMemorySaver(), document_agent=doc)
    marks_sheet(tools.folder_for("xlsx") / "student_marks.xlsx")
    out = graph.invoke({"messages": [HumanMessage("what is in studnet_marks.xlsx")]}, CFG)
    reply = out["messages"][-1].content
    assert reply.startswith("It lists three students.")
    assert "I took 'studnet_marks.xlsx' to mean 'student_marks.xlsx'." in reply


# ---------------------------------------------------------------- sheet columns
def test_sheet_columns_tolerate_slips(tmp_path):
    path = marks_sheet(tmp_path / "m.xlsx", ("70", "80", "90"))
    checked = check_ops(path, SheetEdits(ops=[SheetOp(op="set_cell", row=2, column="mark", value="96")]))
    assert checked.lines == ["Row 2, Marks: 70 -> 96"]


# ---------------------------------------------------------------- places
def test_place_slips_are_corrected_but_atlantis_is_not_atlantic():
    q = parse_clock_question("what time is it in hyderbad")
    assert q.place == "hyderabad" and q.zones == [("India", "Asia/Kolkata")]
    assert parse_clock_question("time in londn").zones == [("London", "Europe/London")]
    assert parse_clock_question("what time is it in Atlantis").place_unknown
