"""Document tools (Stage 5): read and write PDF, DOCX, MD, TXT and XLSX.

Pure Python, no model calls. Safety rules enforced here, not by the model:
  * every input path goes through PathGuard (allowed roots only, no hidden paths)
  * reading is capped (file size, PDF pages, spreadsheet rows, characters) so a large
    file can't flood the model's 8K context
  * text read from a file is DATA; callers must present it to the model as untrusted
  * writing only creates NEW files inside the generated-documents folder, one subfolder per
    type (pdfs, docs, spreadsheets, mds, texts). An existing file is never replaced: a clash
    gets " (1)", " (2)", ... added to the name. Nothing outside that folder is ever written:
    Downloads and Documents are only read
  * the one exception is `replace_document`, called only after the user approved an update
    of a document the assistant made itself: the old version is moved to the trash first
  * each Markdown-based document keeps its Markdown source in generated_documents/.sources/,
    at the same relative path (.sources/pdfs/report.pdf.md; hidden, so PathGuard keeps the
    model away from it), so updates keep the formatting
  * spreadsheet cells that start with "=" are stored as text, never as formulas
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from app.security.audit import AuditLog
from app.security.permissions import PathGuard, PermissionDenied
from app.tools import pdf_fonts
from app.tools.plain_math import for_document
from app.tools.fuzzy import best_match, corrected_note

log = logging.getLogger(__name__)

READABLE = {".pdf", ".docx", ".md", ".txt", ".xlsx", ".csv"}
WRITABLE = ("pdf", "docx", "md", "txt", "xlsx")
# Every new document goes into the subfolder of its type (the user's layout, Dec 2026).
TYPE_FOLDERS: dict[str, str] = {"pdf": "pdfs", "docx": "docs", "xlsx": "spreadsheets",
                                "md": "mds", "txt": "texts"}
# finding a document by name: how far and how much of the allowed folders is searched
_SEARCH_DEPTH = 6
_SEARCH_ENTRIES = 20_000


class DocumentError(Exception):
    """A document could not be read or written. The message is safe to show the user."""


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def unique_path(path: Path) -> Path:
    """`path`, or "name (1).ext", "name (2).ext", ... when that name is taken."""
    if not path.exists():
        return path
    for i in range(1, 10_000):
        cand = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not cand.exists():
            return cand
    raise DocumentError(f"Too many files called {path.name}.")


@dataclass
class ReadResult:
    path: Path
    text: str
    truncated: bool
    note: str = ""  # e.g. "first 30 of 120 pages"


@dataclass
class Block:
    """One piece of a document parsed from simple Markdown."""

    kind: str  # heading | para | bullet | number | table
    text: str = ""
    level: int = 0  # heading level 1-3
    rows: list[list[str]] = field(default_factory=list)  # table rows, first row = header


# --------------------------------------------------------------------------- markdown


_TABLE_SEP = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _split_inline_numbers(line: str) -> list[str]:
    """Split "1. x 2. y 3. z" into ["x", "y", "z"] only when the numbers run 1, 2, 3...;
    otherwise return the line as one item (so "1. Costs rose 2. 5 percent" isn't cut wrongly
    unless the sequence matches)."""
    parts = re.split(r"(?:^|\s)(\d+)[.)]\s+", line)
    # parts = ["", "1", "x", "2", "y", ...]
    nums, items = parts[1::2], [p.strip() for p in parts[2::2]]
    start = int(nums[0]) if nums else 1
    sentence_like = all(re.search(r"[.!?:;)]$", it) for it in items[:-1])
    if (len(nums) > 1 and [int(n) for n in nums] == list(range(start, start + len(nums)))
            and all(items) and sentence_like):
        return items
    return [re.sub(r"^\d+[.)]\s+", "", line).strip()]


def parse_markdown(md: str) -> list[Block]:
    """Parse the small Markdown subset the model is asked to write:
    # headings, paragraphs, - bullets, 1. numbered items and | pipe | tables |."""
    blocks: list[Block] = []
    para: list[str] = []
    lines = md.replace("\r\n", "\n").split("\n")

    def flush() -> None:
        if para:
            # two spaces at the end of a line: a line break that is meant (the name under "Yours,")
            text = "".join(s.strip() + ("\n" if s.endswith("  ") else " ") for s in para)
            blocks.append(Block("para", text.strip()))
            para.clear()

    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("```") or re.fullmatch(r"[-*_]{3,}", s):
            flush()
        elif m := re.match(r"^(#{1,6})\s+(.*)$", s):
            flush()
            blocks.append(Block("heading", m.group(2).strip().rstrip("#").strip(), min(len(m.group(1)), 3)))
        elif s.startswith("|") and i + 1 < len(lines) and _TABLE_SEP.match(lines[i + 1].strip()):
            flush()
            rows = [_split_row(s)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_row(lines[i]))
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        elif re.match(r"^\[\d{1,2}\]\s", s):
            flush()  # a source line "[1] title - url" (research answers) stays on its own line
            blocks.append(Block("para", s))
        elif m := re.match(r"^[-*+•]\s+(.*)$", s):
            flush()
            blocks.append(Block("bullet", m.group(1).strip()))
        elif re.match(r"^\d+[.)]\s+", s):
            flush()
            # "1. a. 2. b. 3. c." on ONE line (chat answers do this) becomes three items
            first = int(re.match(r"\d+", s)[0])
            blocks.extend(Block("number", item, n) for n, item in enumerate(_split_inline_numbers(s), first))
        else:
            para.append(lines[i])
        i += 1
    flush()
    return blocks


def strip_inline(text: str) -> str:
    """Remove **bold**, *italic*, `code` and [link](url) markers for plain-text output."""
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", text)
    return text.replace("`", "")


def _bold_spans(text: str) -> list[tuple[str, bool]]:
    """Split on **bold** markers: [("plain ", False), ("bold", True), ...]."""
    parts = re.split(r"(\*\*.+?\*\*)", text)
    out = []
    for p in parts:
        if p.startswith("**") and p.endswith("**") and len(p) > 4:
            out.append((strip_inline(p[2:-2]), True))
        elif p:
            out.append((strip_inline(p), False))
    return out


def first_table(md: str) -> list[list[str]] | None:
    for b in parse_markdown(md):
        if b.kind == "table" and b.rows:
            return b.rows
    return None


# --------------------------------------------------------------------------- tools


class DocumentTools:
    def __init__(self, guard: PathGuard, audit: AuditLog, output_dir: Path, *,
                 max_read_chars: int = 12_000, max_pdf_pages: int = 30,
                 max_file_bytes: int = 50 * 2**20, max_table_rows: int = 500) -> None:
        self.guard = guard
        self.audit = audit
        self.output_dir = guard.resolve(output_dir)  # must itself be inside an allowed root
        for fmt in TYPE_FOLDERS:  # the user sees the layout from the start
            self.folder_for(fmt).mkdir(parents=True, exist_ok=True)
        self.max_read_chars = max_read_chars
        self.max_pdf_pages = max_pdf_pages
        self.max_file_bytes = max_file_bytes
        self.max_table_rows = max_table_rows

    # ------------------------------------------------------------------ reading
    def read(self, raw_path: str, thread_id: str = "") -> ReadResult:
        path = self.guard.resolve(raw_path, must_exist=True)
        if not path.is_file():
            raise DocumentError(f"{self.guard.display(path)} is a folder, not a document.")
        ext = path.suffix.lower()
        if ext not in READABLE:
            raise DocumentError(
                f"I can't read {ext or 'files without an extension'} files. "
                f"I can read: {', '.join(sorted(READABLE))}."
            )
        size = path.stat().st_size
        if size > self.max_file_bytes:
            raise DocumentError(
                f"{path.name} is {human_size(size)}, over the {human_size(self.max_file_bytes)} limit."
            )
        try:
            if ext == ".pdf":
                text, note = self._read_pdf(path)
            elif ext == ".docx":
                text, note = self._read_docx(path), ""
            elif ext == ".xlsx":
                text, note = self._read_xlsx(path)
            else:
                text, note = path.read_text(encoding="utf-8", errors="replace"), ""
        except DocumentError:
            raise
        except Exception as exc:  # corrupt or unusual file: never crash the assistant
            log.warning("Reading %s failed: %s", path, exc)
            raise DocumentError(f"I couldn't read {path.name}: it may be damaged or in an unusual format.") from exc

        text = text.strip()
        truncated = len(text) > self.max_read_chars
        if truncated:
            text = text[: self.max_read_chars]
            note = ", ".join(filter(None, [note, f"first {self.max_read_chars:,} characters"]))
        self.audit.record("doc_read", thread_id=thread_id, path=path, chars=len(text), truncated=truncated)
        return ReadResult(path, text, truncated or bool(note), note)

    def _read_pdf(self, path: Path) -> tuple[str, str]:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise DocumentError(f"{path.name} is password-protected, so I can't read it.")
            except DocumentError:
                raise
            except Exception as exc:
                raise DocumentError(f"{path.name} is password-protected, so I can't read it.") from exc
        total = len(reader.pages)
        pages = reader.pages[: self.max_pdf_pages]
        chunks, length = [], 0
        for i, page in enumerate(pages, 1):
            t = (page.extract_text() or "").strip()
            chunks.append(f"[page {i}]\n{t}")
            length += len(t)
            if length > self.max_read_chars:
                break
        text = "\n\n".join(chunks)
        if not text.replace("[page", "").strip(" \n0123456789]"):
            raise DocumentError(
                f"{path.name} has no text layer (it is probably a scanned image). "
                "Reading scanned PDFs needs OCR, which isn't set up."
            )
        note = f"first {len(chunks)} of {total} pages" if len(chunks) < total else ""
        return text, note

    def _read_docx(self, path: Path) -> str:
        import docx

        d = docx.Document(str(path))
        lines = []
        for p in d.paragraphs:
            t = p.text.strip()
            if not t:
                continue
            style = (p.style.name or "").lower() if p.style is not None else ""
            if style.startswith("heading"):
                level = style.removeprefix("heading").strip()
                lines.append("#" * (int(level) if level.isdigit() else 1) + " " + t)
            elif style == "title":
                lines.append("# " + t)
            elif "list" in style:
                lines.append("- " + t)
            else:
                lines.append(t)
        for table in d.tables:
            lines.append("")
            for row in table.rows:
                lines.append("| " + " | ".join(c.text.strip() for c in row.cells) + " |")
        return "\n".join(lines)

    def _read_xlsx(self, path: Path) -> tuple[str, str]:
        from openpyxl import load_workbook

        wb = load_workbook(str(path), read_only=True, data_only=True)
        try:
            out, cut = [], False
            for ws in wb.worksheets:
                out.append(f"[sheet {ws.title}]")
                rows: list[tuple] = []
                for n, row in enumerate(ws.iter_rows(values_only=True)):
                    if n >= self.max_table_rows:
                        cut = True
                        break
                    if all(v is None for v in row):
                        continue
                    rows.append(row)
                    out.append("\t".join("" if v is None else str(v) for v in row))
                totals = column_totals(rows)
                if totals:
                    out.append("[totals computed by the app: " + ", ".join(totals) + "]")
            note = f"first {self.max_table_rows} rows per sheet" if cut else ""
            return "\n".join(out), note
        finally:
            wb.close()

    # ------------------------------------------------------------------ writing
    def _new_path(self, filename: str, title: str, fmt: str) -> Path:
        if fmt not in WRITABLE:
            raise DocumentError(f"I can't write .{fmt} files. I can write: {', '.join(WRITABLE)}.")
        stem = safe_stem(filename) or safe_stem(title) or "document"
        folder = self.folder_for(fmt)
        folder.mkdir(parents=True, exist_ok=True)
        path = unique_path(folder / f"{stem}.{fmt}")
        # final guard check: the name can't escape the type folder
        if path.parent != folder:
            raise PermissionDenied("Invalid file name.")
        return path

    def folder_for(self, fmt: str) -> Path:
        """The subfolder new documents of this type go into, e.g. generated_documents/pdfs."""
        return self.output_dir / TYPE_FOLDERS[fmt.lower().lstrip(".")]

    def _reserve(self, path: Path) -> Path:
        """Create the file exclusively, so a file that appeared meanwhile is never replaced."""
        for _ in range(5):
            try:
                with path.open("xb"):
                    return path
            except FileExistsError:
                path = unique_path(path)
        raise DocumentError("Couldn't find a free file name.")

    def write_markdown_doc(self, fmt: str, markdown: str, *, title: str = "", filename: str = "",
                           thread_id: str = "", add_title: bool = True) -> Path:
        """Render model-written Markdown to md, txt, docx or pdf as a NEW file. `add_title`: put the
        title above a text that has no heading (not above the greeting of a letter)."""
        if fmt == "xlsx":
            rows = first_table(markdown)
            if not rows:
                raise DocumentError("There is no table in that text to put in a spreadsheet.")
            return self.write_table(rows[0], rows[1:], title=title, filename=filename, thread_id=thread_id)
        markdown = markdown.strip()
        if not markdown:
            raise DocumentError("There was no content to write.")
        blocks = parse_markdown(markdown if fmt == "md" else for_document(markdown))
        if title and add_title and not (blocks and blocks[0].kind == "heading"):
            blocks.insert(0, Block("heading", title, 1))
            markdown = f"# {title}\n\n{markdown}"
        path = self._reserve(self._new_path(filename, title or _first_heading(blocks), fmt))
        try:
            self._render(fmt, blocks, markdown, path, title or _first_heading(blocks))
        except Exception as exc:
            path.unlink(missing_ok=True)  # our own just-created file; nothing of the user's
            log.exception("Writing %s failed", path)
            raise DocumentError(f"Writing the {fmt.upper()} file failed: {exc}") from exc
        self._save_source(path, markdown)
        self._audit_written(path, fmt, thread_id)
        return path

    @staticmethod
    def _render(fmt: str, blocks: list[Block], markdown: str, path: Path, title: str) -> None:
        if fmt == "md":
            path.write_text(markdown + "\n", encoding="utf-8")
        elif fmt == "txt":
            path.write_text(render_text(blocks), encoding="utf-8")
        elif fmt == "docx":
            render_docx(blocks, path)
        elif fmt == "pdf":
            render_pdf(blocks, path, title=title)
        else:
            raise DocumentError(f"I can't write .{fmt} files this way.")

    # ------------------------------------------------------------------ updating
    def is_own_document(self, path: Path) -> bool:
        """True for files the assistant wrote itself: in a type folder (pdfs/, docs/, ...) or,
        for documents made before the type folders existed, directly in generated_documents."""
        return path.parent == self.output_dir or path.parent in {self.folder_for(f) for f in TYPE_FOLDERS}

    def _source_path(self, path: Path) -> Path:
        """generated_documents/.sources/<path inside generated_documents>.md: a new pdfs/report.pdf
        and an old flat report.pdf keep separate sources."""
        rel = path.relative_to(self.output_dir) if path.is_relative_to(self.output_dir) else Path(path.name)
        return self.output_dir / ".sources" / f"{rel}.md"

    # ------------------------------------------------------------------ finding by name
    def own_documents(self, suffix: str = "") -> list[Path]:
        """The assistant's documents (type folders and the old flat folder), newest first."""
        found = []
        for folder in [self.output_dir, *(self.folder_for(f) for f in TYPE_FOLDERS)]:
            try:
                found += [p for p in folder.iterdir() if p.is_file() and not p.is_symlink()
                          and not p.name.startswith(".") and (not suffix or p.suffix.lower() == suffix)]
            except OSError:
                continue
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)

    def _files_named_in_roots(self) -> dict[str, list[Path]]:
        """Document files in the allowed folders by name (hidden folders, .trash and symlinks
        skipped; the search stops after _SEARCH_ENTRIES entries)."""
        by_name: dict[str, list[Path]] = defaultdict(list)
        seen = 0
        for root in self.guard.roots:
            base_depth = len(root.path.parts)
            for dirpath, dirnames, filenames in os.walk(root.path, followlinks=False):
                seen += len(dirnames) + len(filenames)
                if seen > _SEARCH_ENTRIES:
                    return by_name
                depth = len(Path(dirpath).parts) - base_depth
                dirnames[:] = [] if depth >= _SEARCH_DEPTH else sorted(d for d in dirnames if not d.startswith("."))
                for f in filenames:
                    p = Path(dirpath) / f
                    if not f.startswith(".") and Path(f).suffix.lower() in READABLE and not p.is_symlink():
                        by_name[f].append(p)
        return by_name

    def find_document(self, name: str) -> tuple[Path | None, str]:
        """A document named by the user without its folder: (path, note) or (None, "").
        The assistant's own documents first, then the allowed folders (Downloads, Documents).
        No exact name: the one clearly closest name of the same type ("studnet_marks.xlsx"),
        and the note says so. Several files with that exact name: DocumentError (which one?)."""
        name = Path(name.strip().strip("'\"")).name
        suffix = Path(name).suffix.lower()
        if not name or name.startswith(".") or suffix not in READABLE:
            return None, ""
        mine = self.own_documents(suffix)
        for p in mine:
            if p.name.lower() == name.lower():
                return p, ""
        close = best_match(name, [p.name for p in mine], cutoff=0.8)
        if close is not None:
            return next(p for p in mine if p.name == close), corrected_note(name, close)
        by_name = self._files_named_in_roots()
        exact = [p for n, ps in by_name.items() if n.lower() == name.lower() for p in ps
                 if not self.is_own_document(p)]
        if len(exact) == 1:
            return exact[0], ""
        if exact:
            where = ", ".join(self.guard.display(p.parent) for p in exact[:5])
            raise DocumentError(f"There are {len(exact)} files named {name} (in {where}). "
                                "Please say which one, with its folder.")
        same_kind = {n: ps for n, ps in by_name.items() if Path(n).suffix.lower() == suffix}
        close = best_match(name, same_kind, cutoff=0.8)
        if close is None or len(same_kind[close]) != 1:
            return None, ""
        found = same_kind[close][0]
        return found, f"{corrected_note(name, close)} It is in {self.guard.display(found.parent)}."

    def _save_source(self, path: Path, markdown: str) -> None:
        try:
            src = self._source_path(path)
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_text(markdown.strip() + "\n", encoding="utf-8")
        except OSError as exc:  # the document itself is fine; updates fall back to its text
            log.warning("Couldn't keep the Markdown source of %s: %s", path.name, exc)

    def font_note(self, path: Path) -> str:
        """For one of our PDFs: Hindi/Telugu it can't show on this laptop (missing fonts), else ""."""
        src = self._source_path(path)
        if path.suffix.lower() != ".pdf" or not src.is_file():
            return ""
        try:
            return pdf_fonts.missing_fonts_note(src.read_text(encoding="utf-8"))
        except OSError:
            return ""

    def editable_text(self, path: Path, thread_id: str = "") -> str:
        """The document as Markdown: its saved source if we made it, else its text."""
        src = self._source_path(path)
        if self.is_own_document(path) and src.is_file():
            return src.read_text(encoding="utf-8")
        res = self.read(str(path), thread_id=thread_id)
        if res.truncated:
            raise DocumentError(f"{path.name} is too long for me to change safely "
                                f"(I could read only part of it: {res.note}).")
        if path.suffix.lower() != ".pdf":
            return res.text.strip()
        text = re.sub(r"^\[page \d+\]\s*$", "", res.text, flags=re.M)
        text = re.sub(r"^Page \d+\s*$", "", text, flags=re.M)  # our PDF footer
        return pdf_text_to_markdown(text)

    def replace_document(self, path: Path, markdown: str, *, thread_id: str = "") -> Path:
        """Replace one of the assistant's own documents (after the user approved it).
        The old version goes to the workspace trash, never deleted. Returns its trash path."""
        path = self.guard.resolve(path, must_exist=True)
        if not self.is_own_document(path):
            raise PermissionDenied(f"{path.name} wasn't made by the assistant, so it isn't replaced.")
        fmt = path.suffix.lower().lstrip(".")
        if fmt not in ("pdf", "docx", "md", "txt"):
            raise DocumentError(f"I can't update .{fmt} files yet.")
        markdown = markdown.strip()
        if not markdown:
            raise DocumentError("There was no content to write.")
        blocks = parse_markdown(markdown if fmt == "md" else for_document(markdown))
        tmp = path.with_name(f".{path.stem}.new{path.suffix}")
        try:
            self._render(fmt, blocks, markdown, tmp, _first_heading(blocks))
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            log.exception("Rendering the update of %s failed", path)
            raise DocumentError(f"Writing the {fmt.upper()} file failed: {exc}") from exc
        trashed = self._swap_in(path, tmp)
        self._save_source(path, markdown)
        self.audit.record("doc_replaced", thread_id=thread_id, path=path, format=fmt,
                          bytes=path.stat().st_size, old_version=trashed)
        return trashed

    def _swap_in(self, path: Path, tmp: Path) -> Path:
        """Move the current file to the workspace trash and the new version (tmp) into its place."""
        self.guard.trash.mkdir(parents=True, exist_ok=True)
        trashed = unique_path(self.guard.trash / f"{time.strftime('%Y%m%d-%H%M%S')}_{path.name}")
        os.replace(path, trashed)   # same filesystem: an atomic rename
        os.replace(tmp, path)
        return trashed

    # ------------------------------------------------------------------ spreadsheet edits
    def sheet_view(self, path: Path, sheet: str = "", max_chars: int = 4500):
        """The sheet as numbered rows (app.tools.sheet_edits.SheetView) for the model."""
        from app.tools.sheet_edits import read_sheet

        path = self.guard.resolve(path, must_exist=True)
        self._check_size(path)
        try:
            return read_sheet(path, sheet, max_chars)
        except DocumentError:
            raise
        except Exception as exc:
            log.warning("Reading %s failed: %s", path, exc)
            raise DocumentError(f"I couldn't read {path.name}: it may be damaged or in an unusual format.") from exc

    def _check_size(self, path: Path) -> None:
        size = path.stat().st_size
        if size > self.max_file_bytes:
            raise DocumentError(
                f"{path.name} is {human_size(size)}, over the {human_size(self.max_file_bytes)} limit.")

    @staticmethod
    def fingerprint(path: Path) -> str:
        """SHA-256 of a file: an approved edit is applied only to the file the user saw."""
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    def edited_sheet_copy(self, path: Path, checked, *, thread_id: str = "") -> Path:
        """Apply checked spreadsheet edits to a NEW file "<name> edited.xlsx" in
        generated_documents/spreadsheets/ (for files the assistant didn't make: those are never
        replaced)."""
        from app.tools.sheet_edits import apply_ops

        path = self.guard.resolve(path, must_exist=True)
        dest = self._reserve(self._new_path(f"{path.stem} edited", "", "xlsx"))
        try:
            apply_ops(path, dest, checked)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            log.exception("Editing a copy of %s failed", path)
            raise DocumentError(f"Writing the edited spreadsheet failed: {exc}") from exc
        self._audit_written(dest, "xlsx", thread_id, edited_from=path, changes=len(checked.ops))
        return dest

    def replace_sheet(self, path: Path, checked, *, expected_sha256: str, thread_id: str = "") -> Path:
        """Apply approved spreadsheet edits to one of the assistant's own files. The file must be
        unchanged since the plan was made; the old version goes to the trash. Returns its trash path."""
        from app.tools.sheet_edits import apply_ops

        path = self.guard.resolve(path, must_exist=True)
        if not self.is_own_document(path):
            raise PermissionDenied(f"{path.name} wasn't made by the assistant, so it isn't replaced.")
        if self.fingerprint(path) != expected_sha256:
            raise DocumentError(f"{path.name} changed after I made the plan, so I didn't touch it. "
                                "Please ask again.")
        tmp = path.with_name(f".{path.stem}.new{path.suffix}")
        try:
            apply_ops(path, tmp, checked)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            log.exception("Editing %s failed", path)
            raise DocumentError(f"Writing the spreadsheet failed: {exc}") from exc
        trashed = self._swap_in(path, tmp)
        self.audit.record("doc_replaced", thread_id=thread_id, path=path, format="xlsx",
                          bytes=path.stat().st_size, old_version=trashed, changes=len(checked.ops))
        return trashed

    def write_table(self, columns: list[str], rows: list[list[str]], *, title: str = "",
                    filename: str = "", sheet_name: str = "", thread_id: str = "") -> Path:
        from openpyxl import Workbook
        from openpyxl.styles import Font

        columns = [str(c).strip() for c in columns if str(c).strip()][:50]
        if not columns:
            raise DocumentError("A spreadsheet needs at least one column name.")
        rows = [list(r)[: len(columns)] for r in rows[: self.max_table_rows]]
        path = self._reserve(self._new_path(filename, title or sheet_name, "xlsx"))
        try:
            wb = Workbook()
            ws = wb.active
            ws.title = safe_sheet_name(sheet_name or title) or "Sheet1"
            for col, name in enumerate(columns, 1):
                _set_cell(ws.cell(row=1, column=col), name).font = Font(bold=True)
            for r, row in enumerate(rows, 2):
                for col, value in enumerate(row, 1):
                    _set_cell(ws.cell(row=r, column=col), _typed(value))
            for col, name in enumerate(columns, 1):
                width = max([len(name)] + [len(str(r[col - 1])) for r in rows if len(r) >= col])
                ws.column_dimensions[ws.cell(row=1, column=col).column_letter].width = min(max(width + 2, 10), 60)
            ws.freeze_panes = "A2"
            wb.save(str(path))
        except Exception as exc:
            path.unlink(missing_ok=True)
            log.exception("Writing %s failed", path)
            raise DocumentError(f"Writing the spreadsheet failed: {exc}") from exc
        self._audit_written(path, "xlsx", thread_id, rows=len(rows), columns=len(columns))
        return path

    def _audit_written(self, path: Path, fmt: str, thread_id: str, **extra) -> None:
        self.audit.record("doc_written", thread_id=thread_id, path=path, format=fmt,
                          bytes=path.stat().st_size, **extra)


# --------------------------------------------------------------------------- helpers


def pdf_text_to_markdown(text: str) -> str:
    """Rebuild simple Markdown from text extracted from a PDF (one line per visual line):
    the first line is the title, short lines followed by a capitalised line are headings,
    bullets and "[n]" source lines stay separate, and wrapped lines are joined again."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out: list[str] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            out.append(" ".join(para))
            para.clear()

    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if i == 0:
            out.append(f"# {ln}")
        elif m := re.match(r"^[•\-*]\s+(.*)$", ln):
            flush()
            out.append(f"- {m.group(1)}")
        elif re.match(r"^(\[\d{1,2}\]|\d+[.)])\s", ln):
            flush()
            out.append(ln)
        elif not para and len(ln) < 70 and not re.search(r"[.!?,;]$", ln) and nxt[:1].isupper():
            out.append(f"## {ln.rstrip(':')}" if not ln.endswith(":") else ln)
        else:
            para.append(ln)
            if re.search(r"[.!?:]$", ln) and (not nxt or nxt[:1].isupper() or nxt[:1] in "•-["):
                flush()
    flush()
    return "\n\n".join(out)


def safe_stem(name: str) -> str:
    """A file name stem with only safe characters: no folders, no hidden names."""
    name = Path(name.strip().replace("\\", "/")).name
    stem = name.rsplit(".", 1)[0] if "." in name[1:] else name
    stem = re.sub(r"[^\w\- ]+", "", stem).strip(" ._-")
    stem = re.sub(r"\s+", "_", stem)
    return stem[:60]


def column_totals(rows: list[tuple]) -> list[str]:
    """Sums of numeric columns, so the model never has to add up numbers itself
    (in the laptop eval it first answered 12000 instead of 18800)."""
    if len(rows) < 3:
        return []
    header, body = rows[0], rows[1:]
    out = []
    for i, name in enumerate(header):
        nums = [r[i] for r in body if i < len(r) and isinstance(r[i], (int, float))
                and not isinstance(r[i], bool)]
        if len(nums) >= 2 and isinstance(name, str) and name.strip():
            total = sum(nums)
            out.append(f"{name.strip()} = {round(total, 2) if isinstance(total, float) else total}")
    return out


def safe_sheet_name(name: str) -> str:
    return re.sub(r"[\[\]:*?/\\]", "", name).strip()[:31]


def _first_heading(blocks: list[Block]) -> str:
    return next((b.text for b in blocks if b.kind == "heading"), "")


def _typed(value):
    """Numbers stay numbers so the spreadsheet can sum them; everything else is text."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    s = "" if value is None else str(value).strip()
    if re.fullmatch(r"-?\d{1,15}", s) and not (len(s) > 1 and s.lstrip("-").startswith("0")):
        return int(s)  # leading zeros (phone numbers, IDs) stay text
    if re.fullmatch(r"-?\d{1,15}\.\d+", s):
        return float(s)
    return s


def _set_cell(cell, value):
    cell.value = value
    if isinstance(value, str) and value.startswith("="):
        cell.data_type = "s"  # never a formula: text from a model or web page can't run
    return cell


def render_text(blocks: list[Block]) -> str:
    out: list[str] = []
    n = 0
    for b in blocks:
        n = n + 1 if b.kind == "number" else 0
        if b.kind == "heading":
            t = strip_inline(b.text)
            out += ["", t, ("=" if b.level == 1 else "-") * len(t)]
        elif b.kind == "para":
            out += ["", strip_inline(b.text)]
        elif b.kind == "bullet":
            out.append(f"  - {strip_inline(b.text)}")
        elif b.kind == "number":
            out.append(f"  {b.level or n}. {strip_inline(b.text)}")  # its own number: a formula may stand between two steps
        elif b.kind == "table":
            widths = [max(len(strip_inline(r[i])) if i < len(r) else 0 for r in b.rows)
                      for i in range(len(b.rows[0]))]
            out.append("")
            for j, r in enumerate(b.rows):
                cells = [strip_inline(r[i]) if i < len(r) else "" for i in range(len(widths))]
                out.append("  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip())
                if j == 0:
                    out.append("  ".join("-" * w for w in widths))
    return "\n".join(out).strip() + "\n"


# Word keeps the font and bold of "complex scripts" (Hindi, Telugu) apart from English ones
_DOCX_FONTS = {pdf_fonts.DEVANAGARI: "Noto Sans Devanagari", pdf_fonts.TELUGU: "Noto Sans Telugu"}


def _docx_add(paragraph, text: str, bold: bool | None) -> None:
    """Add text as runs; a Hindi/Telugu run names its Noto font and its own bold flag, so the
    viewer doesn't pick a font that can't join the letters. English runs are as before."""
    from docx.oxml.ns import qn

    for script, chunk in pdf_fonts.split_scripts(text) if text else [(pdf_fonts.LATIN, text)]:
        run = paragraph.add_run(chunk)
        if bold is not None:
            run.bold = bold
        if script in _DOCX_FONTS:
            run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:cs"), _DOCX_FONTS[script])
            if bold:
                run.font.cs_bold = True


def render_docx(blocks: list[Block], path: Path) -> None:
    import docx

    d = docx.Document()
    for b in blocks:
        if b.kind == "heading":
            h = d.add_heading("", level=b.level if b.level > 1 or b is not blocks[0] else 0)
            if b.text:
                _docx_add(h, strip_inline(b.text), None)  # bold comes from the heading style
            continue
        if b.kind == "table":
            ncols = max(len(r) for r in b.rows)
            t = d.add_table(rows=0, cols=ncols)
            t.style = "Table Grid"
            for j, r in enumerate(b.rows):
                cells = t.add_row().cells
                for i in range(ncols):
                    _docx_add(cells[i].paragraphs[0], strip_inline(r[i]) if i < len(r) else "", j == 0)
            continue
        style = {"bullet": "List Bullet", "number": "List Number"}.get(b.kind)
        p = d.add_paragraph(style=style)
        for text, bold in _bold_spans(b.text):
            _docx_add(p, text, bold)
    d.core_properties.author = "Local assistant"
    d.save(str(path))


def _pdf_inline(text: str, *, bold_style: bool = False) -> str:
    """Escape &, < and > first (model text must never become ReportLab markup), then add bold.
    Hindi and Telugu runs get their own font (pdf_fonts); English text is unchanged."""
    fonts = pdf_fonts.get_fonts()
    out = []
    for t, bold in _bold_spans(text):
        e = fonts.markup(t, bold=bold or bold_style)
        out.append(f"<b>{e}</b>" if bold else e)
    return "".join(out).replace("\n", "<br/>")  # a line break that is meant (parse_markdown)


def render_pdf(blocks: list[Block], path: Path, *, title: str = "") -> None:
    """Styled like the Word output: dark-blue title with a rule under it, blue headings,
    11 pt body, real bullets, shaded table header, page numbers in the footer."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (HRFlowable, KeepTogether, ListFlowable, ListItem, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    fonts = pdf_fonts.get_fonts()
    font, bold_font = fonts.latin, fonts.latin_bold
    navy, blue, grey = colors.HexColor("#17365D"), colors.HexColor("#2E74B5"), colors.HexColor("#595959")
    body = ParagraphStyle("body", fontName=font, fontSize=11, leading=15.5, spaceAfter=7, alignment=TA_LEFT)
    title_style = ParagraphStyle("title", fontName=bold_font, fontSize=22, leading=27, textColor=navy,
                                 spaceAfter=4)
    heads = {
        1: ParagraphStyle("h1", fontName=bold_font, fontSize=16, leading=20, textColor=navy,
                          spaceBefore=14, spaceAfter=6),
        2: ParagraphStyle("h2", fontName=bold_font, fontSize=13.5, leading=17, textColor=blue,
                          spaceBefore=12, spaceAfter=5),
        3: ParagraphStyle("h3", fontName=bold_font, fontSize=12, leading=15, textColor=blue,
                          spaceBefore=10, spaceAfter=4),
    }
    item_style = ParagraphStyle("item", parent=body, spaceAfter=3)
    cell = ParagraphStyle("cell", fontName=font, fontSize=9.5, leading=12)
    head_cell = ParagraphStyle("headcell", parent=cell, fontName=bold_font)

    shaped: dict[str, ParagraphStyle] = {}

    def para(text: str, style: ParagraphStyle) -> Paragraph:
        """A paragraph of model text; Hindi/Telugu turns on HarfBuzz shaping for it."""
        if pdf_fonts.has_indic(text):
            if style.name not in shaped:
                shaped[style.name] = pdf_fonts.shaped_style(style)
            style = shaped[style.name]
        return Paragraph(_pdf_inline(text, bold_style=style.fontName == bold_font), style)

    story: list = []
    pending: list[Block] = []

    def flush_list() -> None:
        if not pending:
            return
        numbered = pending[0].kind == "number"
        items = [ListItem(para(b.text, item_style), leftIndent=18,
                          value=(b.level or i) if numbered else None)
                 for i, b in enumerate(pending, 1)]
        story.append(ListFlowable(
            items,
            bulletType="1" if numbered else "bullet",
            start=1 if numbered else "•",
            bulletFormat="%s." if numbered else None,
            leftIndent=18, bulletFontName=font, bulletFontSize=11, bulletColor=navy,
        ))
        story.append(Spacer(1, 5))
        pending.clear()

    for idx, b in enumerate(blocks):
        if b.kind in ("bullet", "number"):
            if pending and pending[0].kind != b.kind:
                flush_list()
            pending.append(b)
            continue
        flush_list()
        if b.kind == "heading":
            if idx == 0 and b.level == 1:  # the document title
                story += [para(b.text, title_style),
                          HRFlowable(width="100%", thickness=1.2, color=blue, spaceBefore=2, spaceAfter=12)]
            else:
                story.append(para(b.text, heads[b.level]))
        elif b.kind == "para":
            story.append(para(b.text, body))
        elif b.kind == "table":
            ncols = max(len(r) for r in b.rows)
            data = [[para(r[i] if i < len(r) else "", head_cell if j == 0 else cell)
                     for i in range(ncols)] for j, r in enumerate(b.rows)]
            t = Table(data, repeatRows=1, colWidths=[(A4[0] - 44 * mm) / ncols] * ncols)
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFBFBF")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DEEAF6")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            story += [KeepTogether(t) if len(b.rows) <= 15 else t, Spacer(1, 10)]
    flush_list()

    def footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont(font, 8.5)
        canvas.setFillColor(grey)
        canvas.drawRightString(A4[0] - 22 * mm, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm,
                            topMargin=20 * mm, bottomMargin=20 * mm, title=strip_inline(title),
                            author="Local assistant")
    doc.build(story or [Paragraph("(empty)", body)], onFirstPage=footer, onLaterPages=footer)
