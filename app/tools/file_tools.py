"""Filesystem tools.

Two kinds of functions live here:
  * read-only tools: return text immediately (list, search, duplicates)
  * planners: return a Plan describing changes; nothing is changed until the plan is
    approved and passed to `execute_plan`, which re-checks every operation.

Every path goes through PathGuard. Nothing is ever overwritten or deleted outright:
"delete" moves to the workspace trash, and name clashes get a " (1)" suffix.
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import os
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from app.security.audit import AuditLog
from app.security.permissions import PathGuard, PermissionDenied
from app.tools.fuzzy import best_match, corrected_note

log = logging.getLogger(__name__)

OpKind = Literal["mkdir", "touch", "move", "trash"]

# Partial downloads and OS clutter are never touched by organize.
SKIP_SUFFIXES = {".part", ".crdownload", ".download", ".tmp", ".partial"}

CATEGORIES: dict[str, set[str]] = {
    "Images": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg", ".heic", ".tiff", ".ico"},
    "PDFs": {".pdf"},
    "Documents": {".doc", ".docx", ".odt", ".rtf", ".txt", ".md", ".epub"},
    "Spreadsheets": {".xls", ".xlsx", ".ods", ".csv", ".tsv"},
    "Presentations": {".ppt", ".pptx", ".odp", ".key"},
    "Archives": {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"},
    "Audio": {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac"},
    "Video": {".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv"},
    "Code": {".py", ".js", ".ts", ".html", ".css", ".json", ".yaml", ".yml", ".sh", ".ipynb",
             ".java", ".c", ".cpp", ".go", ".rs", ".sql", ".xml", ".toml"},
    "Installers": {".deb", ".rpm", ".appimage", ".snap", ".flatpak", ".run", ".exe", ".msi"},
}
OTHER = "Other"
KNOWN_EXTENSIONS = set().union(*CATEGORIES.values())


def category_for(path: Path) -> str:
    ext = path.suffix.lower()
    for cat, exts in CATEGORIES.items():
        if ext in exts:
            return cat
    return OTHER


# ===================================================================== plan model


@dataclass
class Operation:
    op: OpKind
    dst: str
    src: str | None = None


@dataclass
class Plan:
    title: str
    operations: list[Operation] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"title": self.title, "operations": [asdict(o) for o in self.operations],
                "notes": list(self.notes)}

    @staticmethod
    def from_dict(d: dict) -> "Plan":
        return Plan(d["title"], [Operation(**o) for o in d["operations"]], list(d.get("notes", [])))


def needs_approval(plan: Plan, guard: PathGuard) -> bool:
    """Moves and trash always need approval; creating things needs it outside the workspace."""
    for o in plan.operations:
        if o.op in ("move", "trash"):
            return True
        if not guard.is_in_workspace(Path(o.dst)):
            return True
    return False


def describe_plan(plan: Plan, guard: PathGuard, limit: int = 25) -> str:
    verbs = {"mkdir": "create folder", "touch": "create empty file", "move": "move", "trash": "move to trash"}
    lines = [f"{plan.title} ({len(plan.operations)} operation{'s' * (len(plan.operations) != 1)})"]
    for o in plan.operations[:limit]:
        if o.src:
            lines.append(f"  - {verbs[o.op]}: {guard.display(Path(o.src))}  ->  {guard.display(Path(o.dst))}")
        else:
            lines.append(f"  - {verbs[o.op]}: {guard.display(Path(o.dst))}")
    if len(plan.operations) > limit:
        lines.append(f"  ... and {len(plan.operations) - limit} more")
    lines += [f"  note: {n}" for n in plan.notes]
    return "\n".join(lines)


def _unique(path: Path, taken: set[Path]) -> Path:
    """Return a path that neither exists nor is already claimed by this plan."""
    if not path.exists() and path not in taken:
        return path
    stem, suffix = path.stem, path.suffix
    for i in range(1, 10_000):
        cand = path.with_name(f"{stem} ({i}){suffix}")
        if not cand.exists() and cand not in taken:
            return cand
    raise PermissionDenied(f"Too many name clashes for {path.name}.")


def normalize_pattern(pattern: str) -> str:
    """'pdf' / '.pdf' / 'PDF' -> '*.pdf';  'report' -> '*report*';  globs are kept (lower-cased)."""
    pat = pattern.strip().lower() or "*"
    if any(ch in pat for ch in "*?["):
        return pat
    bare = pat.lstrip(".")
    return f"*.{bare}" if pat.startswith(".") or f".{bare}" in KNOWN_EXTENSIONS else f"*{pat}*"


def _human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _walk_files(folder: Path, recursive: bool):
    """Yield regular files, skipping hidden entries and never following symlinks."""
    if not recursive:
        for p in sorted(folder.iterdir()):
            if not p.name.startswith(".") and p.is_file() and not p.is_symlink():
                yield p
        return
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if not name.startswith(".") and not p.is_symlink() and p.is_file():
                yield p


# ===================================================================== tool class


def _with_notes(text: str, notes: list[str]) -> str:
    return "\n".join([*(f"({n})" for n in notes), text]) if notes else text


class FileTools:
    def __init__(self, guard: PathGuard, audit: AuditLog, *, max_entries: int = 200,
                 max_operations: int = 500, max_hash_bytes: int = 500 * 2**20) -> None:
        self.guard = guard
        self.audit = audit
        self.max_entries = max_entries
        self.max_operations = max_operations
        self.max_hash_bytes = max_hash_bytes

    def _folder(self, raw: str) -> Path:
        p, _notes = self._existing_folder(raw)
        return p

    def _existing_folder(self, raw: str) -> tuple[Path, list[str]]:
        """A folder that must exist; a misspelt name ("Downlods") is corrected when one existing
        folder is clearly meant, and the note says so."""
        try:
            p = self.guard.resolve(raw, must_exist=True)
            notes: list[str] = []
        except PermissionDenied as exc:
            if "does not exist" not in str(exc):
                raise
            fixed, notes = self.fix_path(raw)
            if not notes or not fixed.exists():
                raise
            p = fixed
        if not p.is_dir():
            raise PermissionDenied(f"'{raw}' is not a folder.")
        return p, notes

    def fix_path(self, raw: str, *, keep_last: bool = False) -> tuple[Path, list[str]]:
        """The path with misspelt folder names corrected ("Documnets/reprots" -> Documents/reports),
        part by part from the top, only where ONE existing folder is clearly meant. Parts that are
        new stay as written (a move creates them). keep_last: never change the last part (a folder
        the user wants to create). Raises PermissionDenied for paths outside the allowed folders."""
        path = self.guard.resolve(raw)
        if path.exists():
            return path, []
        root = self.guard.root_of(path)
        parts = list(path.relative_to(root.path).parts)
        cur, notes = root.path, []
        if root.path == self.guard.workspace and parts and not (cur / parts[0]).exists():
            # "Downlods/x" lands in the workspace: it may be a misspelt allowed folder
            names = {r.name: r.path for r in self.guard.roots if r.path != self.guard.workspace}
            close = best_match(parts[0], list(names), cutoff=0.8)
            if close is not None and not (keep_last and len(parts) == 1):
                notes.append(corrected_note(parts[0], close))
                cur, parts = names[close], parts[1:]
        for i, part in enumerate(parts):
            nxt = cur / part
            last = i == len(parts) - 1
            if nxt.exists() or not cur.is_dir() or "." in part or (keep_last and last):
                cur = nxt
                continue
            subdirs = [c.name for c in cur.iterdir() if c.is_dir() and not c.name.startswith(".")]
            close = best_match(part, subdirs, cutoff=0.8)
            if close is None:
                cur = nxt  # a new folder: the rest of the path is new too
                continue
            notes.append(corrected_note(part, close))
            cur = cur / close
        return self.guard.resolve(cur), notes

    # ------------------------------------------------------------- read-only tools
    def list_folder(self, path: str) -> str:
        folder, notes = self._existing_folder(path)
        return _with_notes(self._list(folder), notes)

    def _list(self, folder: Path) -> str:
        entries = [p for p in sorted(folder.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
                   if not p.name.startswith(".")]
        if not entries:
            return f"{self.guard.display(folder)} is empty."
        lines = [f"{self.guard.display(folder)} ({len(entries)} items):"]
        for p in entries[: self.max_entries]:
            if p.is_dir():
                lines.append(f"  [folder] {p.name}/")
            else:
                lines.append(f"  {p.name}  ({_human_size(p.stat().st_size)})")
        if len(entries) > self.max_entries:
            lines.append(f"  ... and {len(entries) - self.max_entries} more")
        return "\n".join(lines)

    def search_files(self, folder: str, pattern: str, recursive: bool = True) -> str:
        base, notes = self._existing_folder(folder)
        return _with_notes(self._search(base, pattern, recursive), notes)

    def _search(self, base: Path, pattern: str, recursive: bool) -> str:
        pat = normalize_pattern(pattern)
        hits = [p for p in _walk_files(base, recursive) if fnmatch.fnmatch(p.name.lower(), pat)]
        if not hits:
            return f"No files matching '{pat}' in {self.guard.display(base)}."
        lines = [f"Found {len(hits)} file(s) matching '{pat}' in {self.guard.display(base)}:"]
        for p in hits[: self.max_entries]:
            lines.append(f"  {self.guard.display(p)}  ({_human_size(p.stat().st_size)})")
        if len(hits) > self.max_entries:
            lines.append(f"  ... and {len(hits) - self.max_entries} more")
        return "\n".join(lines)

    def find_duplicates(self, folder: str) -> str:
        base = self._folder(folder)
        by_size: dict[int, list[Path]] = defaultdict(list)
        skipped = 0
        for p in _walk_files(base, recursive=True):
            size = p.stat().st_size
            if size == 0:
                continue
            if size > self.max_hash_bytes:
                skipped += 1
                continue
            by_size[size].append(p)
        by_hash: dict[str, list[Path]] = defaultdict(list)
        for paths in by_size.values():
            if len(paths) < 2:
                continue
            for p in paths:
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                by_hash[h.hexdigest()].append(p)
        groups = [g for g in by_hash.values() if len(g) > 1]
        if not groups:
            msg = f"No duplicate files found in {self.guard.display(base)}."
        else:
            wasted = sum(g[0].stat().st_size * (len(g) - 1) for g in groups)
            lines = [f"Found {len(groups)} group(s) of identical files in {self.guard.display(base)} "
                     f"({_human_size(wasted)} could be freed):"]
            for i, g in enumerate(groups[:50], 1):
                lines.append(f"  Group {i} ({_human_size(g[0].stat().st_size)} each):")
                lines += [f"    {self.guard.display(p)}" for p in g]
            msg = "\n".join(lines)
        if skipped:
            msg += f"\n(skipped {skipped} file(s) larger than {_human_size(self.max_hash_bytes)})"
        return msg

    # ------------------------------------------------------------------ planners
    def plan_create_folders(self, base_path: str, subfolders: list[str] | None = None,
                            empty_files: list[str] | None = None) -> Plan:
        base, fixed_notes = self.fix_path(base_path, keep_last=True)  # the new folder's name stays
        plan = Plan(f"Create {self.guard.display(base)}", notes=list(fixed_notes))
        taken: set[Path] = set()
        targets: list[tuple[OpKind, Path]] = [("mkdir", base)]
        for sub in subfolders or []:
            targets.append(("mkdir", self.guard.resolve(str(base / sub))))
        for f in empty_files or []:
            targets.append(("touch", self.guard.resolve(str(base / f))))
        for kind, p in targets:
            if not p.is_relative_to(base):
                raise PermissionDenied(f"'{p.name}' would be created outside {base.name}.")
            if p.exists() or p in taken:
                if kind == "mkdir" and p.is_dir():
                    continue  # already there, nothing to do
                plan.notes.append(f"{self.guard.display(p)} already exists; left unchanged.")
                continue
            taken.add(p)
            plan.operations.append(Operation(kind, str(p)))
        if not plan.operations:
            plan.notes.append("Everything already exists. Nothing to do.")
        else:  # name what is created, not the base folder that may already exist
            made = [self.guard.display(Path(o.dst)) for o in plan.operations]
            plan.title = "Create " + ", ".join(made[:3]) + (f" and {len(made) - 3} more" if len(made) > 3 else "")
        return plan

    def _check_source(self, raw: str) -> Path:
        src = self.guard.resolve(raw, must_exist=True)
        if self.guard.is_root(src):
            raise PermissionDenied(f"'{raw}' is a top-level allowed folder and cannot be moved or trashed.")
        return src

    def find_by_name(self, name: str, *, max_depth: int = 6, max_entries: int = 20000) -> list[Path]:
        """Files called `name` anywhere in the allowed folders (hidden folders, .trash and
        symlinks skipped; the search stops after max_entries entries)."""
        found: list[Path] = []
        seen = 0
        for root in self.guard.roots:
            base_depth = len(root.path.parts)
            for dirpath, dirnames, filenames in os.walk(root.path, followlinks=False):
                seen += len(dirnames) + len(filenames)
                if seen > max_entries:
                    return found
                depth = len(Path(dirpath).parts) - base_depth
                dirnames[:] = [] if depth >= max_depth else sorted(d for d in dirnames if not d.startswith("."))
                if name in filenames:
                    p = Path(dirpath) / name
                    if p.is_file() and not p.is_symlink():
                        found.append(p)
        return found

    def _locate_source(self, raw: str) -> tuple[Path, list[str]]:
        """The source path, or, when it doesn't exist there, the only file with that name in the
        allowed folders (seen on the laptop: the model reused a PDF's old path after the PDF had
        been moved). The plan's notes say so, and the user approves the real path."""
        try:
            return self._check_source(raw), []
        except PermissionDenied as exc:
            name = Path(raw.strip().strip("'\"")).name
            if "does not exist" not in str(exc) or not Path(name).suffix or name.startswith("."):
                raise
            matches = self.find_by_name(name)
            if len(matches) == 1:
                src = self._check_source(str(matches[0]))
                return src, [f"{name} isn't at {raw}; found it in {self.guard.display(src.parent)}."]
            if matches:
                where = ", ".join(self.guard.display(m.parent) for m in matches[:5])
                raise PermissionDenied(f"'{raw}' does not exist, and there are {len(matches)} files named "
                                       f"{name} (in {where}). Please say which one.") from exc
            close = self.closest_file(name)  # a spelling slip: "gradient_descnts.pdf"
            if close is not None:
                src = self._check_source(str(close))
                return src, [f"{corrected_note(name, close.name)} It is in {self.guard.display(close.parent)}."]
            raise

    def closest_file(self, name: str) -> Path | None:
        """The one file in the allowed folders whose name is clearly closest to `name` (same kind
        of file first), or None. The search stops after 20,000 entries like find_by_name."""
        by_name: dict[str, list[Path]] = defaultdict(list)
        seen = 0
        for root in self.guard.roots:
            base_depth = len(root.path.parts)
            for dirpath, dirnames, filenames in os.walk(root.path, followlinks=False):
                seen += len(dirnames) + len(filenames)
                if seen > 20000:
                    break
                depth = len(Path(dirpath).parts) - base_depth
                dirnames[:] = [] if depth >= 6 else sorted(d for d in dirnames if not d.startswith("."))
                for f in filenames:
                    if not f.startswith("."):
                        by_name[f].append(Path(dirpath) / f)
        same_kind = {n: ps for n, ps in by_name.items() if Path(n).suffix.lower() == Path(name).suffix.lower()}
        pool = same_kind or by_name
        close = best_match(name, pool, cutoff=0.8)
        if close is None or len(pool[close]) != 1:
            return None
        return pool[close][0]

    def plan_move(self, source: str, destination: str) -> Plan:
        src, found_notes = self._locate_source(source)
        dst, dest_notes = self.fix_path(destination)  # "Documnets/reports" -> Documents/reports
        found_notes = [*found_notes, *dest_notes]
        if dst.is_dir():
            dst = dst / src.name  # "move X into folder"
        elif not dst.exists() and not dst.suffix and src.is_file() and src.suffix:
            dst = dst / src.name  # "move report.docx to Reports" -> Reports/report.docx
        if dst == src:
            return Plan(f"Move {src.name}", notes=["Source and destination are the same. Nothing to do."])
        if src.is_dir() and dst.is_relative_to(src):
            raise PermissionDenied("Cannot move a folder into itself.")
        final = _unique(dst, set())
        # name the destination: the model reads this "Done: ..." line later to find the file
        plan = Plan(f"Move {self.guard.display(src)} to {self.guard.display(final.parent)}",
                    notes=list(found_notes))
        if final != dst:
            plan.notes.append(f"{dst.name} already exists at the destination; will be saved as {final.name}.")
        if not final.parent.exists():
            plan.operations.append(Operation("mkdir", str(final.parent)))
        plan.operations.append(Operation("move", str(final), str(src)))
        return plan

    def plan_move_matching(self, folder: str, pattern: str, destination: str,
                           recursive: bool = False) -> Plan:
        """Move EVERY file in `folder` whose name matches `pattern` into `destination`.
        Code finds the files, so none are missed (the model doesn't have to list them)."""
        base, notes = self._existing_folder(folder)
        dest, dest_notes = self.fix_path(destination)
        if dest.exists() and not dest.is_dir():
            raise PermissionDenied(f"'{destination}' is a file, not a folder.")
        pat = normalize_pattern(pattern)
        plan = Plan(f"Move files matching '{pat}' from {self.guard.display(base)} "
                    f"to {self.guard.display(dest)}", notes=[*notes, *dest_notes])
        if not dest.exists():
            plan.operations.append(Operation("mkdir", str(dest)))
        taken: set[Path] = set()
        for p in _walk_files(base, recursive):
            if p.is_relative_to(dest) or not fnmatch.fnmatch(p.name.lower(), pat):
                continue  # already in the destination, or not a match
            final = _unique(dest / p.name, taken)
            taken.add(final)
            if final.name != p.name:
                plan.notes.append(f"{p.name} clashes with an existing file; will be saved as {final.name}.")
            plan.operations.append(Operation("move", str(final), str(p)))
        if not any(o.op == "move" for o in plan.operations):
            plan.operations = []
            plan.notes.append(f"No files matching '{pat}' found in {self.guard.display(base)}.")
        return plan

    def plan_rename(self, path: str, new_name: str) -> Plan:
        src, found_notes = self._locate_source(path)
        name = new_name.strip()
        if not name or "/" in name or "\\" in name or name in (".", "..") or name.startswith("."):
            raise PermissionDenied(f"'{new_name}' is not a valid plain file name.")
        dst = src.with_name(name)
        if dst.exists():
            raise PermissionDenied(f"'{name}' already exists in {self.guard.display(src.parent)}; not overwriting.")
        return Plan(f"Rename {self.guard.display(src)} to {name}", [Operation("move", str(dst), str(src))],
                    found_notes)

    def plan_organize_by_type(self, folder: str) -> Plan:
        base, notes = self._existing_folder(folder)
        plan = Plan(f"Organize {self.guard.display(base)} by file type", notes=list(notes))
        taken: set[Path] = set()
        made: set[Path] = set()
        skipped = 0
        for p in _walk_files(base, recursive=False):
            if p.suffix.lower() in SKIP_SUFFIXES:
                skipped += 1
                continue
            target_dir = base / category_for(p)
            if target_dir not in made and not target_dir.is_dir():
                plan.operations.append(Operation("mkdir", str(target_dir)))
                made.add(target_dir)
            final = _unique(target_dir / p.name, taken)
            taken.add(final)
            if final.name != p.name:
                plan.notes.append(f"{p.name} clashes with an existing file; will be saved as {final.name}.")
            plan.operations.append(Operation("move", str(final), str(p)))
        if skipped:
            plan.notes.append(f"Skipped {skipped} partial download(s).")
        if not plan.operations:
            plan.notes.append("No loose files to organize.")
        return plan

    def plan_trash(self, path: str) -> Plan:
        src, found_notes = self._locate_source(path)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dst = _unique(self.guard.trash / f"{stamp}_{src.name}", set())
        return Plan(f"Move {self.guard.display(src)} to the assistant trash",
                    [Operation("trash", str(dst), str(src))],
                    [*found_notes, "Nothing is deleted; it can be restored from ~/assistant_workspace/.trash."])

    @staticmethod
    def combine(*plans: Plan) -> Plan:
        """One plan (one approval) from several, e.g. "create folder ML" + "move the PDF to reports"."""
        ops: list[Operation] = []
        for p in plans:
            for o in p.operations:
                if not any((o.op, o.dst, o.src) == (k.op, k.dst, k.src) for k in ops):
                    ops.append(o)
        titles = [p.title for p in plans if p.operations]
        return Plan("; ".join(titles) or (plans[0].title if plans else ""), ops,
                    [n for p in plans for n in p.notes])

    def check_plan_size(self, plan: Plan) -> None:
        if len(plan.operations) > self.max_operations:
            raise PermissionDenied(
                f"This would change {len(plan.operations)} items (limit {self.max_operations}). "
                "Please narrow the request."
            )

    # ------------------------------------------------------------------ executor
    def _revalidate(self, raw: str) -> Path:
        """Re-check at execution time: things may have changed since the plan was made."""
        p = Path(raw)
        if p.parent == self.guard.trash:  # trash destination is managed by us
            return p
        return self.guard.resolve(p)

    def execute_plan(self, plan: Plan, thread_id: str = "") -> tuple[int, list[str]]:
        """Run an approved plan. Returns (succeeded, problems). Never overwrites anything."""
        ok, problems = 0, []
        for o in plan.operations:
            try:
                dst = self._revalidate(o.dst)
                if o.op == "mkdir":
                    dst.mkdir(parents=True, exist_ok=True)
                elif o.op == "touch":
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with dst.open("x"):  # "x" fails if the file exists: no overwrite
                        pass
                else:  # move / trash
                    src = self._revalidate(o.src or "")
                    if not src.exists():
                        raise FileNotFoundError(f"{src.name} no longer exists")
                    if dst.exists():
                        raise FileExistsError(f"{dst.name} already exists; not overwriting")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
                ok += 1
                self.audit.record("executed", thread_id=thread_id, op=o.op, src=o.src, dst=str(dst))
            except (OSError, PermissionDenied) as exc:
                problems.append(f"{o.op} {Path(o.src or o.dst).name}: {exc}")
                self.audit.record("failed", thread_id=thread_id, op=o.op, src=o.src, dst=o.dst, error=str(exc))
                log.warning("Operation failed: %s %s -> %s: %s", o.op, o.src, o.dst, exc)
        return ok, problems
