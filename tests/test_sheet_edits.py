"""Spreadsheet (XLSX) edits: checked operations, approval for the assistant's own files, an
edited copy for the user's files, formulas and formatting kept. Fake models, no Ollama."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

from app.agents.document_agent import DocRequest, DocumentAgent
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.document_tools import DocumentError, DocumentTools
from app.tools.sheet_edits import SheetEdits, SheetOp, apply_ops, check_ops, read_sheet
from tests.test_research_agent import Recorder

CFG = {"configurable": {"thread_id": "t"}}


def make_sheet(path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Marks"
    ws.append(["Name", "Marks", "Phone"])
    ws.append(["Ravi", 78, "0123"])
    ws.append(["Sita", 85, "0456"])
    ws.append(["Total", "=SUM(B2:B3)", ""])
    ws["A1"].font = Font(bold=True)
    wb.create_sheet("Notes").append(["keep me"])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def op(kind, row=0, column="", value="", values=None):
    return SheetOp(op=kind, row=row, column=column, value=value, values=values or [])


# ---------------------------------------------------------------- the tool (no model)
def test_the_model_sees_numbered_rows(tmp_path):
    view = read_sheet(make_sheet(tmp_path / "m.xlsx"))
    text = view.as_text()
    assert view.name == "Marks" and view.header == ["Name", "Marks", "Phone"]
    assert "row 1 (header): Name | Marks | Phone" in text and "row 2: Ravi | 78 | 0123" in text
    assert view.last_row == 4


def test_long_sheets_show_the_first_and_last_rows(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.append(["N", "Value"])
    for i in range(500):
        ws.append([f"item {i}", i])
    wb.save(tmp_path / "big.xlsx")
    view = read_sheet(tmp_path / "big.xlsx", max_chars=1500)
    text = view.as_text()
    assert len(text) <= 1600 and view.hidden_rows > 0
    assert "row 2: item 0" in text and "row 501: item 499" in text and "last row with data is row 501" in text


def test_operations_are_applied_in_a_safe_order(tmp_path):
    src = make_sheet(tmp_path / "m.xlsx")
    edits = SheetEdits(sheet="", ops=[
        op("set_cell", 2, "marks", "90"),             # column names in any case
        op("delete_row", 3),                          # row numbers as the user saw them
        op("add_row", values=["Anu", "70", "0999"]),
        op("add_column", column="Grade", values=["A", "B", ""]),
        op("rename_column", column="Phone", value="Mobile"),
        op("set_cell", 2, "C", "=HACK()"),            # a column letter; never a formula
    ])
    checked = check_ops(src, edits)
    assert checked.lines[0] == "Row 2, Marks: 78 -> 90"
    assert "Delete row 3: Sita | 85 | 0456" in checked.lines
    assert any("saved as text" in w for w in checked.warnings)
    dest = tmp_path / "out.xlsx"
    apply_ops(src, dest, checked)
    ws = load_workbook(dest)["Marks"]
    rows = [[c.value for c in r] for r in ws.iter_rows()]
    assert rows[0] == ["Name", "Marks", "Mobile", "Grade"]
    assert rows[1] == ["Ravi", 90, "=HACK()", "A"] and ws["C2"].data_type == "s"
    assert rows[2] == ["Total", "=SUM(B2:B3)", None, None]   # Sita deleted; the formula kept
    assert rows[3] == ["Anu", 70, "0999", None]               # leading zero stays text
    assert ws["A1"].font.bold and ws["D1"].font.bold
    assert load_workbook(dest).sheetnames == ["Marks", "Notes"]
    assert load_workbook(src)["Marks"]["B2"].value == 78     # the source is not touched


@pytest.mark.parametrize("bad, message", [
    (op("set_cell", 9, "Marks", "1"), "isn't a data row"),
    (op("delete_row", 1), "isn't a data row"),               # the header can't be deleted
    (op("set_cell", 2, "Age", "1"), "no column called 'Age'"),
    (op("add_row", values=["a", "b", "c", "d"]), "has 4 values"),
    (op("add_row", values=["", ""]), "at least one value"),
    (op("add_column", column="name"), "already a column"),
])
def test_bad_operations_are_refused(tmp_path, bad, message):
    with pytest.raises(DocumentError, match=message):
        check_ops(make_sheet(tmp_path / "m.xlsx"), SheetEdits(ops=[bad]))


def test_unknown_sheet_and_empty_list_are_refused(tmp_path):
    src = make_sheet(tmp_path / "m.xlsx")
    with pytest.raises(DocumentError, match="no sheet called"):
        check_ops(src, SheetEdits(sheet="Budget", ops=[op("delete_row", 2)]))
    with pytest.raises(DocumentError, match="doesn't change anything"):
        check_ops(src, SheetEdits(ops=[]))


# ---------------------------------------------------------------- the agent in the graph
@pytest.fixture
def home(tmp_path):
    (tmp_path / "assistant_workspace" / ".trash").mkdir(parents=True)
    (tmp_path / "Downloads").mkdir()
    return tmp_path


def setup(home, parser, editor):
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads"])
    audit = AuditLog(home / "audit.jsonl")
    tools = DocumentTools(guard, audit, home / "assistant_workspace" / "generated_documents")
    doc = DocumentAgent(tools, parser, Recorder(), Recorder(), Recorder(), sheet_editor=editor)
    graph = build_graph(FakeListChatModel(responses=["chat"] * 5),
                        lambda _m: RouteDecision(reason="t", intent="document"), InMemorySaver(),
                        document_agent=doc)
    return graph, tools, audit


def update(path="marks.xlsx", source="new"):
    return DocRequest(action="update", format="xlsx", source=source, path=path, title="", filename="")


def test_own_spreadsheet_changes_after_approval_and_the_old_one_goes_to_trash(home):
    editor = Recorder(SheetEdits(sheet="", ops=[op("set_cell", 2, "Marks", "90")]))
    graph, tools, audit = setup(home, Recorder(update()), editor)
    path = make_sheet(tools.output_dir / "marks.xlsx")
    result = graph.invoke({"messages": [HumanMessage("change Ravi's marks to 90 in marks.xlsx")]}, CFG)
    summary = result["__interrupt__"][0].value["summary"]
    assert "marks.xlsx (sheet Marks)" in summary and "Row 2, Marks: 78 -> 90" in summary and ".trash" in summary
    seen = editor.seen[0][1].content
    assert "row 2: Ravi | 78 | 0123" in seen and "Request: change Ravi's marks" in seen
    assert load_workbook(path)["Marks"]["B2"].value == 78          # nothing changed before approval

    result = graph.invoke(Command(resume={"approved": True}), CFG)
    assert result["messages"][-1].content.startswith("Updated ")
    assert "(XLSX," in result["messages"][-1].content
    assert load_workbook(path)["Marks"]["B2"].value == 90
    trashed = list((home / "assistant_workspace" / ".trash").glob("*marks.xlsx"))
    assert len(trashed) == 1 and load_workbook(trashed[0])["Marks"]["B2"].value == 78
    assert "doc_replaced" in [e["event"] for e in audit.tail(10)]


def test_declined_spreadsheet_edit_changes_nothing(home):
    graph, tools, _ = setup(home, Recorder(update()), Recorder(SheetEdits(ops=[op("delete_row", 2)])))
    path = make_sheet(tools.output_dir / "marks.xlsx")
    before = tools.fingerprint(path)
    graph.invoke({"messages": [HumanMessage("delete Ravi from marks.xlsx")]}, CFG)
    result = graph.invoke(Command(resume={"approved": False}), CFG)
    assert result["messages"][-1].content.startswith("Cancelled")
    assert tools.fingerprint(path) == before


def test_a_file_changed_after_the_plan_is_not_touched(home):
    graph, tools, _ = setup(home, Recorder(update()), Recorder(SheetEdits(ops=[op("set_cell", 2, "Marks", "90")])))
    path = make_sheet(tools.output_dir / "marks.xlsx")
    graph.invoke({"messages": [HumanMessage("change Ravi's marks to 90 in marks.xlsx")]}, CFG)
    wb = load_workbook(path)
    wb["Marks"]["B3"] = 99      # the user edits the file while the plan waits
    wb.save(path)
    result = graph.invoke(Command(resume={"approved": True}), CFG)
    assert "changed after I made the plan" in result["messages"][-1].content
    assert load_workbook(path)["Marks"]["B2"].value == 78


def test_users_own_spreadsheet_is_never_replaced(home):
    graph, tools, _ = setup(home, Recorder(update("Downloads/marks.xlsx")),
                            Recorder(SheetEdits(ops=[op("add_row", values=["Anu", "70"])])))
    original = make_sheet(home / "Downloads" / "marks.xlsx")
    before = tools.fingerprint(original)
    result = graph.invoke({"messages": [HumanMessage("add Anu with 70 marks to Downloads/marks.xlsx")]}, CFG)
    reply = result["messages"][-1].content
    assert "__interrupt__" not in result and "isn't a document I made" in reply and "Add row: Anu | 70" in reply
    assert tools.fingerprint(original) == before
    copy = tools.output_dir / "spreadsheets" / "marks_edited.xlsx"
    assert [c.value for c in load_workbook(copy)["Marks"][5]][:2] == ["Anu", 70]


def test_a_bad_operation_from_the_model_is_explained(home):
    graph, tools, _ = setup(home, Recorder(update()), Recorder(SheetEdits(ops=[op("set_cell", 40, "Marks", "1")])))
    make_sheet(tools.output_dir / "marks.xlsx")
    result = graph.invoke({"messages": [HumanMessage("change row 40 in marks.xlsx")]}, CFG)
    assert "Row 40 isn't a data row" in result["messages"][-1].content
    assert "__interrupt__" not in result


def test_rows_of_a_table_in_my_previous_answer_are_added(home):
    editor = Recorder()   # not called: code takes the rows from the table
    graph, tools, _ = setup(home, Recorder(update(path="", source="previous_reply")), editor)
    path = make_sheet(tools.output_dir / "marks.xlsx")
    graph.update_state(CFG, {"messages": [
        HumanMessage("make a marks sheet"), AIMessage(f"Saved {tools.guard.display(path)} (XLSX, 5 KB)."),
        HumanMessage("two more students?"),
        AIMessage("| Name | Marks | Phone |\n|---|---|---|\n| Anu | 70 | 0999 |\n| Raj | 66 | 0888 |"),
    ]})
    result = graph.invoke({"messages": [HumanMessage("add these to the spreadsheet")]}, CFG)
    summary = result["__interrupt__"][0].value["summary"]
    assert "Add row: Anu | 70 | 0999" in summary and "Add row: Raj | 66 | 0888" in summary
    assert editor.seen == []
