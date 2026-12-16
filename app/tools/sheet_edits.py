"""Spreadsheet edits (no model): apply a short list of checked operations to an XLSX file.

"Add a row to sales.xlsx", "change Ravi's marks to 90", "add a column Total". The model never
rewrites the sheet: it proposes operations on the numbered rows it was shown (`SheetEdits`),
and code checks every one (the row exists, the column exists, the number of values fits)
before anything is written. The workbook is edited with openpyxl, so other sheets, formatting
and existing formulas stay as they were. New values are typed like new spreadsheets: numbers
stay numbers, leading zeros stay text, and text starting with "=" is never a formula.

Row numbers are the spreadsheet's own (row 1 is the header), so they match what the user sees
in LibreOffice or Excel. All row numbers in one request refer to the sheet as it was BEFORE
the edit: code applies changes first, then deletions from the bottom up, then new rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.tools.document_tools import DocumentError, _set_cell, _typed
from app.tools.fuzzy import best_match

log = logging.getLogger(__name__)

MAX_OPS = 60


class SheetOp(BaseModel):
    """One change. Every field is always written (strict JSON for the small model);
    fields an operation doesn't use are 0, "" or []."""
    model_config = ConfigDict(coerce_numbers_to_str=True)  # 90 -> "90"; typed again when saved
    op: Literal["add_row", "set_cell", "delete_row", "add_column", "rename_column"]
    row: int = 0                     # set_cell, delete_row: the row number shown
    column: str = ""                 # set_cell: column name; add_column: new name; rename_column: old name
    value: str = ""                  # set_cell: the new value; rename_column: the new name
    values: list[str] = Field(default_factory=list)  # add_row: one per column; add_column: one per row


class SheetEdits(BaseModel):
    sheet: str = ""                  # sheet name; "" = the first sheet
    ops: list[SheetOp] = Field(default_factory=list)


@dataclass
class SheetView:
    """What the model sees, and what code checks the operations against."""
    name: str
    header: list[str]
    rows: list[tuple[int, list[str]]]          # (spreadsheet row number, values)
    last_row: int                               # last row with data
    hidden_rows: int = 0                        # rows not shown to the model (too long)
    sheets: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        lines = [f'<sheet name="{self.name}">', "row 1 (header): " + " | ".join(self.header)]
        for n, values in self.rows:
            lines.append(f"row {n}: " + " | ".join(values))
        if self.hidden_rows:
            lines.append(f"({self.hidden_rows} more rows not shown; the last row with data is row {self.last_row})")
        lines.append("</sheet>")
        return "\n".join(lines)


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _sheet(wb, name: str):
    if not name.strip():
        return wb.worksheets[0]
    for ws in wb.worksheets:
        if ws.title.strip().lower() == name.strip().lower():
            return ws
    raise DocumentError(f"There is no sheet called {name!r}. Sheets: {', '.join(wb.sheetnames)}.")


def _last_row(ws) -> int:
    for r in range(ws.max_row, 0, -1):
        if any(c.value not in (None, "") for c in ws[r]):
            return r
    return 0


def _header(ws) -> list[str]:
    width = max((c.column for c in ws[1] if c.value not in (None, "")), default=0)
    return [_text(ws.cell(row=1, column=c).value) for c in range(1, width + 1)]


def read_sheet(path: Path, sheet: str = "", max_chars: int = 4500) -> SheetView:
    """The sheet as numbered rows for the model (values, not formulas), within max_chars:
    the first rows and the last 3 when it is longer."""
    from openpyxl import load_workbook

    wb = load_workbook(str(path), data_only=True)
    try:
        ws = _sheet(wb, sheet)
        header = _header(ws)
        if not header:
            raise DocumentError(f"The sheet {ws.title!r} in {path.name} has no header row (row 1 is empty).")
        last = _last_row(ws)
        rows = [(r, [_text(ws.cell(row=r, column=c).value) for c in range(1, len(header) + 1)])
                for r in range(2, last + 1)]
        view = SheetView(ws.title, header, rows, last, sheets=list(wb.sheetnames))
        if len(view.as_text()) > max_chars:
            tail = rows[-3:]
            shown: list[tuple[int, list[str]]] = []
            budget = max_chars - len(SheetView(ws.title, header, tail, last).as_text()) - 120
            for item in rows[:-3]:
                budget -= len(" | ".join(item[1])) + 12
                if budget < 0:
                    break
                shown.append(item)
            view.rows = shown + tail
            view.hidden_rows = len(rows) - len(view.rows)
        return view
    finally:
        wb.close()


def _column(header: list[str], name: str) -> int:
    """1-based column index for a header name (any case) or a letter such as "C"."""
    wanted = name.strip().lower()
    for i, h in enumerate(header, 1):
        if h.strip().lower() == wanted:
            return i
    if len(wanted) <= 2 and wanted.isalpha():
        from openpyxl.utils import column_index_from_string

        return column_index_from_string(wanted.upper())
    close = best_match(name, header, cutoff=0.75)  # "mark" -> "Marks", "phone no" -> "Phone No."
    if close is not None:
        return header.index(close) + 1
    raise DocumentError(f"There is no column called {name!r}. Columns: {', '.join(header)}.")


@dataclass
class Checked:
    """Operations that passed the checks, in the order they will be applied, and their
    description for the approval prompt."""
    sheet: str
    ops: list[SheetOp]
    lines: list[str]
    warnings: list[str]


def check_ops(path: Path, edits: SheetEdits, *, max_ops: int = MAX_OPS) -> Checked:
    """Validate every operation against the file. Raises DocumentError for the first bad one."""
    from openpyxl import load_workbook

    ops = [op for op in edits.ops]
    if not ops:
        raise DocumentError("That request doesn't change anything in the spreadsheet.")
    if len(ops) > max_ops:
        raise DocumentError(f"That is {len(ops)} changes; I do at most {max_ops} at once.")
    wb = load_workbook(str(path), data_only=True)
    try:
        ws = _sheet(wb, edits.sheet)
        header = _header(ws)
        last = _last_row(ws)
        lines, warnings, seen_deletes = [], [], set()
        names = [h.lower() for h in header]
        for op in ops:
            if op.op == "set_cell":
                if not 2 <= op.row <= last:
                    raise DocumentError(f"Row {op.row} isn't a data row (rows 2 to {last} have data).")
                col = _column(header, op.column)
                old = _text(ws.cell(row=op.row, column=col).value)
                label = header[col - 1] if col <= len(header) else op.column
                lines.append(f"Row {op.row}, {label}: {old or '(empty)'} -> {op.value or '(empty)'}")
            elif op.op == "delete_row":
                if not 2 <= op.row <= last:
                    raise DocumentError(f"Row {op.row} isn't a data row (rows 2 to {last} have data).")
                if op.row in seen_deletes:
                    continue
                seen_deletes.add(op.row)
                values = [_text(ws.cell(row=op.row, column=c).value) for c in range(1, len(header) + 1)]
                lines.append(f"Delete row {op.row}: {' | '.join(values)}")
            elif op.op == "add_row":
                if not any(v.strip() for v in op.values):
                    raise DocumentError("A new row needs at least one value.")
                if len(op.values) > len(header):
                    raise DocumentError(f"The new row has {len(op.values)} values but the sheet has "
                                        f"{len(header)} columns ({', '.join(header)}).")
                lines.append("Add row: " + " | ".join(op.values))
            elif op.op == "add_column":
                name = op.column.strip()
                if not name:
                    raise DocumentError("A new column needs a name.")
                if name.lower() in names:
                    raise DocumentError(f"There is already a column called {name!r}.")
                names.append(name.lower())
                filled = sum(1 for v in op.values if v.strip())
                lines.append(f"Add column {name}" + (f" ({filled} values)" if filled else " (empty)"))
            elif op.op == "rename_column":
                col = _column(header, op.column)
                if not op.value.strip():
                    raise DocumentError("The new column name is empty.")
                lines.append(f"Rename column {header[col - 1]} -> {op.value.strip()}")
        if len(seen_deletes) > 10:
            warnings.append(f"WARNING: {len(seen_deletes)} rows will be deleted.")
        if any(v.startswith("=") for op in ops for v in [op.value, *op.values]):
            warnings.append("Values starting with = are saved as text, not as formulas.")
        return Checked(ws.title, ops, lines, warnings)
    finally:
        wb.close()


def apply_ops(src: Path, dest: Path, checked: Checked) -> None:
    """Write src with the checked changes to dest (src itself is not touched). Order: renames
    and cell changes, new columns, deletions from the bottom up, then new rows at the end, so
    every row number means the row as the user saw it."""
    from openpyxl import load_workbook
    from openpyxl.styles import Font

    wb = load_workbook(str(src))  # formulas and formatting kept
    try:
        ws = _sheet(wb, checked.sheet)
        header = _header(ws)
        last = _last_row(ws)
        ops = checked.ops
        for op in ops:
            if op.op == "rename_column":
                _set_cell(ws.cell(row=1, column=_column(header, op.column)), op.value.strip())
        for op in ops:
            if op.op == "set_cell":
                _set_cell(ws.cell(row=op.row, column=_column(header, op.column)), _typed(op.value))
        width = len(header)
        for op in ops:
            if op.op == "add_column":
                width += 1
                cell = _set_cell(ws.cell(row=1, column=width), op.column.strip())
                cell.font = Font(bold=True)
                for r, value in zip(range(2, last + 1), op.values):
                    _set_cell(ws.cell(row=r, column=width), _typed(value))
        for row in sorted({op.row for op in ops if op.op == "delete_row"}, reverse=True):
            ws.delete_rows(row)
        next_row = _last_row(ws) + 1
        for op in ops:
            if op.op == "add_row":
                for c, value in enumerate(op.values, 1):
                    _set_cell(ws.cell(row=next_row, column=c), _typed(value))
                next_row += 1
        wb.save(str(dest))
    finally:
        wb.close()
