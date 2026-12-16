"""One-time sort of documents made before the type folders existed (python -m app.sort_documents)."""

from __future__ import annotations

import pytest

from app.security.audit import AuditLog
from app.sort_documents import apply_sort, main, plan_sort


@pytest.fixture
def out(tmp_path):
    out = tmp_path / "assistant_workspace" / "generated_documents"
    out.mkdir(parents=True)
    for name in ("nipah.pdf", "trip.docx", "marks.xlsx", "notes.md", "todo.txt", "photo.png", ".hidden.pdf"):
        (out / name).write_text(name)
    (out / ".sources").mkdir()
    (out / ".sources" / "nipah.pdf.md").write_text("# Nipah")
    return out


def test_plan_maps_documents_and_leaves_other_files(out):
    plan = {src.name: dst.relative_to(out).as_posix() for src, dst in plan_sort(out)}
    assert plan == {"nipah.pdf": "pdfs/nipah.pdf", "trip.docx": "docs/trip.docx",
                    "marks.xlsx": "spreadsheets/marks.xlsx", "notes.md": "mds/notes.md",
                    "todo.txt": "texts/todo.txt"}


def test_apply_moves_the_file_and_its_source(out, tmp_path):
    moved = apply_sort(plan_sort(out), out, AuditLog(tmp_path / "audit.jsonl"))
    assert moved == 5
    assert (out / "pdfs" / "nipah.pdf").read_text() == "nipah.pdf" and not (out / "nipah.pdf").exists()
    assert (out / ".sources" / "pdfs" / "nipah.pdf.md").read_text() == "# Nipah"
    assert (out / "photo.png").exists()  # not a document type: left alone
    events = [e for e in AuditLog(tmp_path / "audit.jsonl").tail(10) if e["event"] == "doc_sorted"]
    assert len(events) == 5


def test_name_clash_gets_a_number_and_nothing_is_overwritten(out, tmp_path):
    (out / "pdfs").mkdir()
    (out / "pdfs" / "nipah.pdf").write_text("newer one")
    (out / "nipah (1).pdf").write_text("old copy")
    plan = {src.name: dst.name for src, dst in plan_sort(out)}
    assert {plan["nipah.pdf"], plan["nipah (1).pdf"]} == {"nipah (1).pdf", "nipah (2).pdf"}
    apply_sort(plan_sort(out), out, AuditLog(tmp_path / "audit.jsonl"))
    assert (out / "pdfs" / "nipah.pdf").read_text() == "newer one"
    assert {p.read_text() for p in (out / "pdfs").iterdir()} == {"newer one", "nipah.pdf", "old copy"}


def test_answer_no_moves_nothing(out, monkeypatch, capsys):
    monkeypatch.setenv("ASSISTANT_WORKSPACE_DIR", str(out.parent))
    monkeypatch.setenv("ASSISTANT_LOGS_DIR", str(out.parent / "logs"))
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(out.parent / "data"))
    answers = iter(["maybe", "n"])
    assert main([], ask=lambda _prompt: next(answers)) == 0
    assert (out / "nipah.pdf").exists() and not (out / "pdfs" / "nipah.pdf").exists()
    printed = capsys.readouterr().out
    assert "nipah.pdf  ->  pdfs/nipah.pdf" in printed and "Nothing was moved" in printed


def test_answer_yes_moves_and_a_second_run_finds_nothing(out, monkeypatch, capsys):
    monkeypatch.setenv("ASSISTANT_WORKSPACE_DIR", str(out.parent))
    monkeypatch.setenv("ASSISTANT_LOGS_DIR", str(out.parent / "logs"))
    monkeypatch.setenv("ASSISTANT_DATA_DIR", str(out.parent / "data"))
    assert main([], ask=lambda _prompt: "y") == 0
    assert (out / "texts" / "todo.txt").exists()
    assert main([], ask=lambda _prompt: "y") == 0
    assert "Nothing to sort" in capsys.readouterr().out
