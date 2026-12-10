"""Document tools: real files, no model. Read and write every format, plus the safety rules."""

from __future__ import annotations

import pytest

from app.security.audit import AuditLog
from app.security.permissions import PathGuard, PermissionDenied
from app.tools.document_tools import (
    DocumentError,
    DocumentTools,
    parse_markdown,
    render_text,
    safe_stem,
)

MD = """# Weekly report

Sales went **up** this week & costs fell <a lot>.

## Highlights
- New customer signed
- Two releases

1. Plan
2. Ship

| Item | Count |
|---|---|
| Laptops | 4 |
| Phones | 07 |
"""


@pytest.fixture
def env(tmp_path):
    ws = tmp_path / "assistant_workspace"
    (ws / ".trash").mkdir(parents=True)
    dl = tmp_path / "Downloads"
    dl.mkdir()
    guard = PathGuard(ws, [dl])
    tools = DocumentTools(guard, AuditLog(tmp_path / "audit.jsonl"), ws / "generated_documents",
                          max_read_chars=2000, max_pdf_pages=3)
    return tools, ws, dl


def test_parse_markdown_blocks():
    kinds = [b.kind for b in parse_markdown(MD)]
    assert kinds == ["heading", "para", "heading", "bullet", "bullet", "number", "number", "table"]
    table = parse_markdown(MD)[-1]
    assert table.rows == [["Item", "Count"], ["Laptops", "4"], ["Phones", "07"]]


def test_render_text_strips_markup():
    txt = render_text(parse_markdown(MD))
    assert "**" not in txt and "Sales went up" in txt and "  1. Plan" in txt


@pytest.mark.parametrize("fmt", ["md", "txt", "docx", "pdf"])
def test_write_then_read_back(env, fmt):
    tools, ws, _ = env
    path = tools.write_markdown_doc(fmt, MD, filename="weekly report")
    assert path.parent == ws / "generated_documents" and path.name == f"weekly_report.{fmt}"
    text = tools.read(str(path)).text
    assert "Weekly report" in text and "New customer signed" in text and "Laptops" in text


def test_pdf_escapes_markup_from_model_text(env):
    tools, _, _ = env
    path = tools.write_markdown_doc("pdf", "# T\n\nA <b>tag</b> & <font size=99>x</font>")
    text = tools.read(str(path)).text
    assert "<b>tag</b>" in text and "&" in text  # shown literally, not interpreted


def test_never_overwrites_existing_file(env):
    tools, ws, _ = env
    first = tools.write_markdown_doc("md", "# A", filename="notes")
    first_bytes = first.read_bytes()
    second = tools.write_markdown_doc("md", "# B", filename="notes")
    assert first.name == "notes.md" and second.name == "notes (1).md"
    assert first.read_bytes() == first_bytes


def test_filename_cannot_escape_output_folder(env):
    tools, ws, _ = env
    path = tools.write_markdown_doc("txt", "hi", filename="../../.ssh/authorized_keys")
    assert path.parent == ws / "generated_documents" and path.name == "authorized_keys.txt"
    assert safe_stem("../x/.hidden") == "hidden"


def test_xlsx_table_types_and_no_formulas(env):
    from openpyxl import load_workbook

    tools, _, _ = env
    path = tools.write_table(["name", "phone", "amount", "note"],
                             [["Ann", "0412345", "12", "=HYPERLINK(\"http://evil\")"],
                              ["Bob", "555", "3.5", "ok"]], title="Contacts")
    ws = load_workbook(path).active
    assert [c.value for c in ws[1]] == ["name", "phone", "amount", "note"]
    assert ws["B2"].value == "0412345"          # leading zero kept as text
    assert ws["C2"].value == 12 and ws["C3"].value == 3.5
    assert ws["D2"].data_type == "s"             # stored as text, never a formula
    assert "phone" in tools.read(str(path)).text


def test_markdown_table_to_xlsx(env):
    tools, _, _ = env
    path = tools.write_markdown_doc("xlsx", MD, title="Counts")
    assert path.suffix == ".xlsx" and "Laptops\t4" in tools.read(str(path)).text
    with pytest.raises(DocumentError, match="no table"):
        tools.write_markdown_doc("xlsx", "just text")


def test_empty_template_sheet(env):
    tools, _, _ = env
    path = tools.write_table(["name", "email", "phone"], [], title="Contacts")
    assert "name\temail\tphone" in tools.read(str(path)).text


def test_read_docx_written_by_user(env):
    import docx

    tools, _, dl = env
    d = docx.Document()
    d.add_heading("Minutes", level=1)
    d.add_paragraph("Decided to ship.")
    d.save(str(dl / "minutes.docx"))
    text = tools.read("Downloads/minutes.docx").text
    assert "# Minutes" in text and "Decided to ship." in text


def test_read_limits_pdf_pages_and_chars(env):
    from reportlab.pdfgen import canvas

    tools, _, dl = env
    c = canvas.Canvas(str(dl / "long.pdf"))
    for i in range(6):
        c.drawString(72, 720, f"page text {i}")
        c.showPage()
    c.save()
    res = tools.read("Downloads/long.pdf")
    assert "page text 0" in res.text and "page text 5" not in res.text
    assert res.truncated and "first 3 of 6 pages" in res.note

    (dl / "big.txt").write_text("x" * 5000)
    res = tools.read("Downloads/big.txt")
    assert len(res.text) == 2000 and res.truncated


def test_read_refusals(env, tmp_path):
    tools, ws, dl = env
    (tmp_path / "secret.txt").write_text("s")
    with pytest.raises(PermissionDenied):
        tools.read(str(tmp_path / "secret.txt"))           # outside the allowed folders
    with pytest.raises(PermissionDenied):
        tools.read("Downloads/missing.pdf")
    (dl / "tool.exe").write_bytes(b"MZ")
    with pytest.raises(DocumentError, match="can't read"):
        tools.read("Downloads/tool.exe")
    (dl / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(DocumentError, match="couldn't read"):
        tools.read("Downloads/broken.pdf")


def test_reads_and_writes_are_audited(env, tmp_path):
    tools, _, dl = env
    (dl / "a.md").write_text("# hi")
    tools.read("Downloads/a.md", thread_id="t")
    tools.write_markdown_doc("md", "# x", thread_id="t")
    events = [e["event"] for e in AuditLog(tmp_path / "audit.jsonl").tail()]
    assert events == ["doc_read", "doc_written"]


def test_spreadsheet_read_includes_totals_computed_by_code(env):
    from openpyxl import Workbook

    tools, _, dl = env
    wb = Workbook()
    for row in (["item", "cost"], ["rent", 12000], ["food", 6000], ["internet", 800]):
        wb.active.append(row)
    wb.save(dl / "expenses.xlsx")
    assert "[totals computed by the app: cost = 18800]" in tools.read("Downloads/expenses.xlsx").text


def test_numbered_list_on_one_line_is_split():
    """Chat answers often put '1. a. 2. b. 3. c.' on one line; the PDF showed it as one item."""
    blocks = parse_markdown("1. Switch to LED bulbs. 2. Unplug chargers. 3. Use full loads.")
    assert [(b.kind, b.text) for b in blocks] == [
        ("number", "Switch to LED bulbs."), ("number", "Unplug chargers."), ("number", "Use full loads.")]
    # numbers inside a sentence are left alone
    assert [b.text for b in parse_markdown("2. Costs rose 3. 5 percent")] == ["Costs rose 3. 5 percent"]
    assert [b.kind for b in parse_markdown("• one\n• two")] == ["bullet", "bullet"]


def test_pdf_has_page_numbers_and_items(env):
    tools, _, _ = env
    path = tools.write_markdown_doc("pdf", "1. Alpha. 2. Beta. 3. Gamma.", title="Tips")
    text = tools.read(str(path)).text
    assert "Page 1" in text and "Gamma." in text
