"""The table in a text whose cells are separated by tabs: a bill or a marks list read in a picture.

Tesseract says where each word stands, so code can rebuild the rows exactly. The 4B model put a whole bill into
one cell when it was asked for an Excel sheet (29 Dec 2026)."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    columns: list[str] | None  # None: the table has no headings
    rows: list[list[str]]
    start: int  # first and last line (exclusive) of the table in the text
    end: int


def find_table(text: str) -> Table | None:
    """The table in a text, or None: at least three rows, most of them with the same number of cells."""
    lines = [[c.strip() for c in line.split("\t") if c.strip()] for line in text.split("\n")]
    counts = Counter(len(cells) for cells in lines if len(cells) > 1)
    if counts.total() < 3:
        return None
    width = max(counts, key=lambda n: (counts[n], n))
    start = next(i for i, cells in enumerate(lines) if len(cells) == width)
    end = max(i for i, cells in enumerate(lines) if len(cells) > 1) + 1
    body = [cells for cells in lines[start:end] if cells]
    if counts[width] * 2 < len(body):
        return None
    rows = [_fit(cells, width) for cells in body]
    has_digit = [any(ch.isdigit() for ch in "".join(row)) for row in rows]
    headed = len(body[0]) == width and not has_digit[0] and sum(has_digit[1:]) * 2 >= len(rows) - 1
    return Table(rows[0] if headed else None, rows[1:] if headed else rows, start, end)


def _fit(cells: list[str], width: int) -> list[str]:
    """"TOTAL 957.00" in a table of three columns: the amount belongs into the last one."""
    if len(cells) <= width:
        return [cells[0], *[""] * (width - len(cells)), *cells[1:]]
    return [*cells[:width - 1], " ".join(cells[width - 1:])]


def with_markdown_table(text: str) -> str:
    """For Word and PDF: a table with headings becomes a Markdown table, other cells stay in their line."""
    lines = [line.replace("\t", "   ") for line in text.split("\n")]
    table = find_table(text)
    if table is None or table.columns is None:
        return "\n".join(lines)
    row = lambda cells: "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"  # noqa: E731
    made = ["", row(table.columns), "|" + "---|" * len(table.columns), *map(row, table.rows), ""]
    return "\n".join([*lines[:table.start], *made, *lines[table.end:]]).strip("\n")


# a part of it, other columns or something worked out: that needs the model
_SPECIAL = re.compile(r"\b(?:only|just\s+the|without|except|columns?|rows?|above|below|over|under|more\s+than|less\s+than|at\s+least|first|last|"
                      r"sort\w*|order\w*|add|calculate|compute|average|percent\w*|translate|(?:in|to|into)\s+(?:hindi|telugu|english))\b", re.I)


def wants_whole_table(asked: str) -> bool:
    return not _SPECIAL.search(asked)
