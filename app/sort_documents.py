"""One-time: sort documents made before Dec 2026 into the type folders.

    python -m app.sort_documents

Since Dec 2026 every new document goes into a type folder of generated_documents/ (pdfs, docs,
spreadsheets, mds, texts). Older documents sit directly in generated_documents/; they still
work there. This command lists them with their new place, asks y/n, and only then moves them.
  * only the assistant's own folder is touched, and only PDF, Word, Excel, Markdown and text
    files; anything else stays where it is
  * nothing is overwritten: a name that is already taken gets " (1)"
  * each document's Markdown source in .sources/ moves along, so updates keep their formatting
  * every move is written to the audit log (event doc_sorted)
No model is involved.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path

from app.config import get_settings
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.document_tools import TYPE_FOLDERS

log = logging.getLogger(__name__)


def _free(path: Path, taken: set[Path]) -> Path:
    """`path`, or "name (1).ext", ... when it exists or another document of this sort takes it."""
    cand, i = path, 0
    while cand.exists() or cand in taken:
        i += 1
        cand = path.with_name(f"{path.stem} ({i}){path.suffix}")
    return cand


def plan_sort(output_dir: Path) -> list[tuple[Path, Path]]:
    """(current path, new path) for every document directly in output_dir."""
    plan: list[tuple[Path, Path]] = []
    taken: set[Path] = set()
    for src in sorted(output_dir.iterdir()):
        fmt = src.suffix.lower().lstrip(".")
        if src.name.startswith(".") or src.is_symlink() or not src.is_file() or fmt not in TYPE_FOLDERS:
            continue
        dst = _free(output_dir / TYPE_FOLDERS[fmt] / src.name, taken)
        taken.add(dst)
        plan.append((src, dst))
    return plan


def apply_sort(plan: list[tuple[Path, Path]], output_dir: Path, audit: AuditLog) -> int:
    """Move each document (and its .sources entry). Returns how many were moved."""
    moved = 0
    for src, dst in plan:
        if dst.exists() or not src.is_file():  # something changed since the plan was shown
            log.warning("Skipped %s: %s already exists or %s is gone", src.name, dst, src)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, dst)  # same folder tree: a rename, nothing is copied or lost
        source = output_dir / ".sources" / f"{src.name}.md"
        if source.is_file():
            new_source = output_dir / ".sources" / f"{dst.relative_to(output_dir)}.md"
            new_source.parent.mkdir(parents=True, exist_ok=True)
            os.rename(source, new_source)
        audit.record("doc_sorted", src=src, dst=dst)
        moved += 1
    return moved


def main(argv: list[str] | None = None, ask: Callable[[str], str] = input) -> int:
    argparse.ArgumentParser(description="Sort old documents into pdfs/, docs/, spreadsheets/, mds/ "
                                        "and texts/ (asks before moving anything)").parse_args(argv)
    settings = get_settings.__wrapped__()  # read .env now (tests change it)
    settings.ensure_dirs()
    guard = PathGuard(settings.workspace_dir)  # the documents folder must be inside the workspace
    output_dir = guard.resolve(settings.documents_dir)
    plan = plan_sort(output_dir)
    if not plan:
        print(f"Nothing to sort: there are no documents directly in {guard.display(output_dir)}.")
        return 0
    print(f"These documents in {guard.display(output_dir)} will move into their type folders:")
    for src, dst in plan:
        print(f"  {src.name}  ->  {dst.relative_to(output_dir).as_posix()}")
    while True:
        try:
            what = "this document" if len(plan) == 1 else f"these {len(plan)} documents"
            answer = ask(f"Move {what}? Type y or n: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        if answer in ("y", "yes", "n", "no"):
            break
        print("Please type y (yes) or n (no).")
    if answer.startswith("n"):
        print("Nothing was moved.")
        return 0
    moved = apply_sort(plan, output_dir, AuditLog(settings.audit_log))
    print(f"Moved {moved} of {len(plan)} documents.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
