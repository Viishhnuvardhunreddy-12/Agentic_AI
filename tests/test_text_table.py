"""The table in a text whose cells are separated by tabs, e.g. a bill (app/tools/text_table.py)."""

from __future__ import annotations

import pytest

from app.tools.text_table import Table, find_table, wants_whole_table, with_markdown_table

BILL = """SRI SAI STORES
Hyderabad Bill No 4821
Rice 5 kg\t1\t385.00
Toor dal 1 kg\t2\t296.00
Milk 500 ml\t4\t112.00
TOTAL\tRs 957.00
Paid by UPI. Thank you!"""
MARKS = "Class 5\nName\tMaths\tTotal\nAarav Mehta\t96\t184\nPriya Sharma\t74\t165"


def test_a_table_with_headings():
    assert find_table(MARKS) == Table(["Name", "Maths", "Total"], [["Aarav Mehta", "96", "184"], ["Priya Sharma", "74", "165"]], 1, 4)


def test_a_bill_has_no_headings_and_its_total_is_kept():
    table = find_table(BILL)
    assert table.columns is None
    assert table.rows == [["Rice 5 kg", "1", "385.00"], ["Toor dal 1 kg", "2", "296.00"], ["Milk 500 ml", "4", "112.00"],
                          ["TOTAL", "", "Rs 957.00"]]


def test_a_row_with_too_many_cells_loses_nothing():
    table = find_table("a\t1\nb\t2\nc\tx\ty\nd\t4")
    assert table.rows[2] == ["c", "x y"]


@pytest.mark.parametrize("text", ["", "just words\nand more", "one\ttwo", "Dear Sir,\nPlease\tcall me.\nBye"])
def test_no_table(text):
    assert find_table(text) is None


def test_as_markdown_for_word_and_pdf():
    md = with_markdown_table(MARKS)
    assert md.startswith("Class 5\n\n| Name | Maths | Total |\n|---|---|---|\n| Aarav Mehta | 96 | 184 |")
    assert with_markdown_table("Dear Ravi,\nCome on Sunday.") == "Dear Ravi,\nCome on Sunday."
    assert "Rice 5 kg   1   385.00" in with_markdown_table(BILL)  # no headings: its lines as they are


@pytest.mark.parametrize("asked, whole", [
    ("make an Excel sheet from this bill", True), ("put this table in excel", True), ("extract it to a spreadsheet", True),
    ("make an excel sheet with only the names", False), ("excel sheet with the columns item and price", False),
    ("put the items above 200 in excel", False), ("make an excel without the total", False),
    ("make an excel sheet and add a column for GST", False)])
def test_when_the_whole_table_is_wanted(asked, whole):
    assert wants_whole_table(asked) is whole
