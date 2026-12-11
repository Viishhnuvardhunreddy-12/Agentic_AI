"""Path permission guard: the single gatekeeper for every filesystem path.

Rules (deterministic; the LLM cannot change them):
  * a path must resolve (symlinks followed) to a location inside an allowed root
  * no hidden components (".ssh", ".config", ".git", ...) anywhere under the root
  * the assistant's own trash folder is reachable only through the guard's trash API
  * relative paths from the model resolve against the workspace, except that a leading
    root name such as "Downloads" or "Documents" maps to that allowed root
  * people write folder names with a slash ("/Downloads", "/gen_ai"). An absolute path whose
    top-level folder does not exist on this computer is read the same way as without the
    slash. Real system paths ("/etc", "/home/...") exist, so they stay absolute and are refused
    as before; the mapped path still has to pass every check below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class PermissionDenied(Exception):
    """Raised when a path is outside what the assistant may touch."""


@dataclass(frozen=True)
class Root:
    name: str  # e.g. "assistant_workspace", "Downloads"
    path: Path  # resolved absolute path


class PathGuard:
    def __init__(self, workspace: Path | str, extra_roots: list[Path | str] | None = None) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.trash = self.workspace / ".trash"
        roots = [Root(self.workspace.name, self.workspace)]
        for r in extra_roots or []:
            rp = Path(r).expanduser().resolve()
            if rp == Path(rp.anchor) or rp == Path.home().resolve():
                raise ValueError(f"Refusing to allow a whole drive or home folder as a root: {rp}")
            roots.append(Root(rp.name, rp))
        self.roots: tuple[Root, ...] = tuple(roots)

    # ------------------------------------------------------------------ resolution
    def _candidate(self, raw: str) -> Path:
        text = raw.strip().strip('"').strip("'")
        if not text:
            raise PermissionDenied("Empty path.")
        if "\x00" in text:
            raise PermissionDenied("Invalid path.")
        p = Path(os.path.expanduser(text))
        if p.is_absolute():
            parts = p.parts
            if len(parts) < 2 or Path(p.anchor, parts[1]).exists():
                return p
            p = Path(*parts[1:])  # "/Downloads/x" -> "Downloads/x" (no such top-level folder)
        first, *rest = p.parts
        for root in self.roots:
            if first.lower() == root.name.lower():
                return root.path.joinpath(*rest)
        return self.workspace / p

    def root_of(self, path: Path) -> Root | None:
        for root in self.roots:
            if path == root.path or path.is_relative_to(root.path):
                return root
        return None

    def resolve(self, raw: str | Path, *, must_exist: bool = False) -> Path:
        """Turn a model-supplied path into a safe absolute path, or raise PermissionDenied."""
        candidate = self._candidate(str(raw))
        # resolve() follows symlinks and removes "..", so escapes are caught below
        resolved = candidate.resolve()
        root = self.root_of(resolved)
        if root is None:
            allowed = ", ".join(self.display(r.path) for r in self.roots)
            raise PermissionDenied(f"'{raw}' is outside the allowed folders ({allowed}).")
        rel_parts = resolved.relative_to(root.path).parts
        if any(part.startswith(".") for part in rel_parts):
            raise PermissionDenied(f"'{raw}' is a hidden or system path and is off limits.")
        if must_exist and not resolved.exists():
            raise PermissionDenied(f"'{raw}' does not exist.")
        return resolved

    def is_root(self, path: Path) -> bool:
        return any(path == r.path for r in self.roots)

    def is_in_workspace(self, path: Path) -> bool:
        return path == self.workspace or path.is_relative_to(self.workspace)

    def display(self, path: Path) -> str:
        """Short, human-friendly form: ~/Downloads/x.pdf"""
        home = Path.home().resolve()
        return "~/" + str(path.relative_to(home)) if path.is_relative_to(home) else str(path)
