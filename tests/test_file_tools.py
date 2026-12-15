"""File tools: read-only results, plans, and the never-overwrite executor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.security.audit import AuditLog
from app.security.permissions import PathGuard, PermissionDenied
from app.tools.file_tools import FileTools, Plan, needs_approval


@pytest.fixture
def ft(tmp_path):
    home = tmp_path / "home"
    ws, dl = home / "assistant_workspace", home / "Downloads"
    ws.mkdir(parents=True)
    (ws / ".trash").mkdir()
    dl.mkdir()
    for name, data in {"a.jpg": "img", "b.pdf": "pdf1", "c.PDF": "pdf2", "notes.txt": "n",
                       "song.mp3": "m", "setup.deb": "d", "big.iso.part": "p", ".hidden": "h"}.items():
        (dl / name).write_text(data)
    (dl / "Images").mkdir()
    (dl / "Images" / "a.jpg").write_text("older image")  # name clash for organize
    guard = PathGuard(ws, [dl])
    return FileTools(guard, AuditLog(tmp_path / "audit.jsonl"), max_operations=50), home


def test_list_folder_hides_hidden(ft):
    tools, _ = ft
    out = tools.list_folder("Downloads")
    assert "b.pdf" in out and ".hidden" not in out and "[folder] Images/" in out


@pytest.mark.parametrize("pattern", ["pdf", ".pdf", "*.pdf", "PDF"])
def test_search_by_extension_is_case_insensitive(ft, pattern):
    tools, _ = ft
    out = tools.search_files("Downloads", pattern)
    assert "Found 2" in out and "b.pdf" in out and "c.PDF" in out


def test_search_by_name_fragment(ft):
    tools, _ = ft
    assert "notes.txt" in tools.search_files("Downloads", "note")


def test_find_duplicates(ft):
    tools, home = ft
    (home / "Downloads" / "copy_of_b.pdf").write_text("pdf1")
    out = tools.find_duplicates("Downloads")
    assert "1 group" in out and "copy_of_b.pdf" in out and "b.pdf" in out


def test_organize_plan_is_safe(ft):
    tools, home = ft
    plan = tools.plan_organize_by_type("Downloads")
    dsts = {o.dst for o in plan.operations if o.op == "move"}
    dl = home / "Downloads"
    assert str(dl / "PDFs" / "b.pdf") in dsts and str(dl / "PDFs" / "c.PDF") in dsts
    assert str(dl / "Images" / "a (1).jpg") in dsts          # clash -> renamed, not overwritten
    assert not any("big.iso.part" in d for d in dsts)         # partial download skipped
    assert not any(".hidden" in d for d in dsts)
    assert any("Skipped 1 partial" in n for n in plan.notes)
    assert (dl / "b.pdf").exists()                            # planning changes nothing


def test_execute_organize(ft):
    tools, home = ft
    dl = home / "Downloads"
    plan = tools.plan_organize_by_type("Downloads")
    ok, problems = tools.execute_plan(plan, "t")
    assert problems == [] and ok == len(plan.operations)
    assert (dl / "PDFs" / "b.pdf").exists()
    assert (dl / "Images" / "a.jpg").read_text() == "older image"   # original untouched
    assert (dl / "Images" / "a (1).jpg").read_text() == "img"
    assert (dl / "Installers" / "setup.deb").exists()
    events = [json.loads(line)["event"] for line in (tools.audit.path).read_text().splitlines()]
    assert events.count("executed") == ok


def test_executor_never_overwrites(ft):
    tools, home = ft
    dl = home / "Downloads"
    plan = tools.plan_move("Downloads/notes.txt", "projects")
    (home / "assistant_workspace" / "projects").mkdir()
    (home / "assistant_workspace" / "projects" / "notes.txt").write_text("existing")  # appears later
    ok, problems = tools.execute_plan(plan)
    assert [o.op for o in plan.operations] == ["mkdir", "move"]
    assert ok == 1 and len(problems) == 1 and "not overwriting" in problems[0]  # mkdir ok, move refused
    assert (home / "assistant_workspace" / "projects" / "notes.txt").read_text() == "existing"
    assert (dl / "notes.txt").exists()


def test_move_into_folder_and_create_parent(ft):
    tools, home = ft
    plan = tools.plan_move("Downloads/b.pdf", "Reports")
    assert [o.op for o in plan.operations] == ["mkdir", "move"]
    assert plan.operations[1].dst == str(home / "assistant_workspace" / "Reports" / "b.pdf")


def test_cannot_move_roots_or_into_itself(ft):
    tools, home = ft
    with pytest.raises(PermissionDenied):
        tools.plan_move("Downloads", "elsewhere")
    with pytest.raises(PermissionDenied):
        tools.plan_trash("Downloads")
    with pytest.raises(PermissionDenied, match="into itself"):
        tools.plan_move("Downloads/Images", "Downloads/Images/sub")


def test_rename_rules(ft):
    tools, _ = ft
    with pytest.raises(PermissionDenied, match="already exists"):
        tools.plan_rename("Downloads/b.pdf", "c.PDF")
    with pytest.raises(PermissionDenied, match="plain file name"):
        tools.plan_rename("Downloads/b.pdf", "../../etc/passwd")
    plan = tools.plan_rename("Downloads/b.pdf", "report.pdf")
    assert plan.operations[0].dst.endswith("Downloads/report.pdf")


def test_trash_is_recoverable(ft):
    tools, home = ft
    plan = tools.plan_trash("Downloads/notes.txt")
    tools.execute_plan(plan)
    assert not (home / "Downloads" / "notes.txt").exists()
    trashed = list((home / "assistant_workspace" / ".trash").iterdir())
    assert len(trashed) == 1 and trashed[0].name.endswith("_notes.txt")


def test_create_folders_project_layout(ft):
    tools, home = ft
    plan = tools.plan_create_folders("projects/app", ["src", "tests"], ["README.md", "src/__init__.py"])
    assert not needs_approval(plan, tools.guard)          # all inside the workspace
    tools.execute_plan(plan)
    base = home / "assistant_workspace" / "projects" / "app"
    assert (base / "src" / "__init__.py").is_file() and (base / "tests").is_dir()
    again = tools.plan_create_folders("projects/app", ["src"], ["README.md"])
    assert again.operations == [] and any("already exists" in n for n in again.notes)


def test_create_folders_cannot_escape_base(ft):
    tools, _ = ft
    with pytest.raises(PermissionDenied):
        tools.plan_create_folders("projects/app", ["../../../Private"])


def test_approval_rules(ft):
    tools, _ = ft
    assert needs_approval(tools.plan_move("Downloads/b.pdf", "Reports"), tools.guard)
    assert needs_approval(tools.plan_create_folders("Downloads/New"), tools.guard)  # outside workspace


def test_plan_size_limit(ft):
    tools, _ = ft
    big = Plan("x", [tools.plan_create_folders(f"d{i}").operations[0] for i in range(51)])
    with pytest.raises(PermissionDenied, match="limit"):
        tools.check_plan_size(big)


def test_plan_roundtrip():
    p = Plan("t", notes=["n"])
    assert Plan.from_dict(p.to_dict()) == p


def test_move_matching_plan(ft):
    tools, home = ft
    dl = home / "Downloads"
    (dl / "Reports").mkdir()
    (dl / "Reports" / "b.pdf").write_text("already there")       # clash + must not be re-moved
    plan = tools.plan_move_matching("Downloads", "pdf", "Downloads/Reports")
    moves = {Path(o.src).name: Path(o.dst).name for o in plan.operations if o.op == "move"}
    assert moves == {"b.pdf": "b (1).pdf", "c.PDF": "c.PDF"}
    assert not any(o.op == "mkdir" for o in plan.operations)      # destination exists


def test_move_matching_nothing_found(ft):
    tools, _ = ft
    plan = tools.plan_move_matching("Downloads", "docx", "Downloads/Word")
    assert plan.operations == [] and "No files matching" in plan.notes[0]


def test_move_matching_destination_must_be_allowed(ft):
    tools, _ = ft
    with pytest.raises(PermissionDenied):
        tools.plan_move_matching("Downloads", "pdf", "/etc/stolen")


def test_create_title_names_the_new_folder_not_the_existing_base(ft):
    # Seen on the laptop: "Done: Create ~/assistant_workspace" when only gen_ai was created.
    tools, home = ft
    plan = tools.plan_create_folders("/assistant_workspace", ["gen_ai"])
    assert [o.dst for o in plan.operations] == [str(home / "assistant_workspace" / "gen_ai")]
    assert plan.title.startswith("Create ") and plan.title.endswith("assistant_workspace/gen_ai")


def test_a_moved_file_is_found_by_name_and_the_plan_says_so(tmp_path):
    # seen on the laptop: the model asked to move ".../generated_documents/gradient_descents.pdf"
    # after it had already been moved to reports/
    from app.security.audit import AuditLog
    from app.security.permissions import PathGuard
    from app.tools.file_tools import FileTools

    ws = tmp_path / "assistant_workspace"
    (ws / "reports").mkdir(parents=True)
    (ws / "reports" / "gradient_descents.pdf").write_bytes(b"%PDF")
    tools = FileTools(PathGuard(ws, []), AuditLog(tmp_path / "a.jsonl"))
    plan = tools.plan_move("/assistant_workspace/generated_documents/gradient_descents.pdf", "/ML")
    move = [o for o in plan.operations if o.op == "move"][0]
    assert move.src == str(ws / "reports" / "gradient_descents.pdf") and move.dst == str(ws / "ML" / "gradient_descents.pdf")
    assert any("found it in ~/assistant_workspace/reports" in n or "found it in" in n for n in plan.notes)
    assert plan.title.endswith(" to " + tools.guard.display(ws / "ML"))

    (ws / "old").mkdir()
    (ws / "old" / "gradient_descents.pdf").write_bytes(b"%PDF")  # two candidates: ask, don't guess
    import pytest
    from app.security.permissions import PermissionDenied
    with pytest.raises(PermissionDenied, match="2 files named gradient_descents.pdf"):
        tools.plan_move("generated_documents/gradient_descents.pdf", "/ML")
