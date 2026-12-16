"""Open things on the desktop (no model, no shell): "open my Downloads folder", "open that PDF",
"open Firefox".

An idea taken from Freefall (an MIT-licensed voice agent that clicks and types for you), without
the part that breaks this project's rules: Freefall controls the mouse and keyboard; this only
asks the desktop to OPEN something, and code decides what may be opened:

  * files and folders only inside the allowed folders (PathGuard), and only kinds of files that
    are viewed, never run: documents, images, audio, video. Scripts, programs, .desktop
    launchers and web pages are refused, because "opening" those can run code;
  * apps only from a fixed list in the settings (`ASSISTANT_OPEN_APPS`), started directly with
    their own name: never through a shell, never a shell or interpreter itself;
  * the request must come from the user's own message, parsed by code. The model, web pages
    and documents can't trigger it.

Opening changes nothing, so it needs no approval; every open is audit-logged.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from app.security.permissions import PathGuard, PermissionDenied
from app.tools.fuzzy import best_match, corrected_note

# Viewed, never run. Anything else (.sh, .py, .desktop, .AppImage, .html, .exe ...) is refused.
OPENABLE = {
    ".pdf", ".docx", ".doc", ".odt", ".rtf", ".xlsx", ".xls", ".ods", ".csv", ".pptx", ".ppt",
    ".odp", ".md", ".txt", ".log", ".json",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg", ".tif", ".tiff",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".mp4", ".mkv", ".webm", ".mov", ".avi",
}
# never started as an "app", whatever the settings say: they run arbitrary commands
FORBIDDEN_PROGRAMS = {"sh", "bash", "zsh", "dash", "fish", "ksh", "csh", "tcsh", "env", "sudo", "su",
                      "pkexec", "doas", "python", "python3", "perl", "ruby", "node", "xdg-open",
                      "gio", "xterm", "nohup", "setsid", "nice", "timeout", "busybox"}

DEFAULT_APPS: dict[str, list[str]] = {
    "firefox": ["firefox"],
    "chrome": ["google-chrome"],
    "files": ["nautilus"],
    "calculator": ["gnome-calculator"],
    "text editor": ["gnome-text-editor"],
    "vs code": ["code"],
    "libreoffice": ["libreoffice"],
    "writer": ["libreoffice", "--writer"],
    "calc": ["libreoffice", "--calc"],
}
_APP_ALIASES = {
    "firefox browser": "firefox", "mozilla firefox": "firefox", "browser": "firefox",
    "web browser": "firefox", "google chrome": "chrome", "chrome browser": "chrome",
    "file manager": "files", "files app": "files", "nautilus": "files",
    "calculator app": "calculator", "gnome calculator": "calculator",
    "text editor app": "text editor", "editor": "text editor", "gedit": "text editor",
    "vscode": "vs code", "visual studio code": "vs code", "code editor": "vs code",
    "libre office": "libreoffice", "word processor": "writer", "libreoffice writer": "writer",
    "libreoffice calc": "calc",
    # Hindi / Telugu (as speech recognition writes them)
    "फायरफॉक्स": "firefox", "फ़ायरफ़ॉक्स": "firefox", "क्रोम": "chrome", "कैलकुलेटर": "calculator",
    "ఫైర్‌ఫాక్స్": "firefox", "ఫైర్ఫాక్స్": "firefox", "క్రోమ్": "chrome", "కాలిక్యులేటర్": "calculator",
}
_FOLDER_ALIASES = {
    "डाउनलोड": "Downloads", "डाउनलोड्स": "Downloads", "डॉक्यूमेंट्स": "Documents",
    "डॉक्युमेंट्स": "Documents", "दस्तावेज़": "Documents", "दस्तावेज": "Documents",
    "డౌన్‌లోడ్స్": "Downloads", "డౌన్లోడ్స్": "Downloads", "డౌన్‌లోడ్": "Downloads",
    "డాక్యుమెంట్స్": "Documents", "డాక్యుమెంట్లు": "Documents",
}

# "open my downloads folder", "please launch firefox", "can you open report.pdf for me"
_EN = re.compile(
    r"^\s*(?:(?:please|pls|hey|ok|okay)\s*,?\s+)*(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
    r"(?:open(?:\s+up)?|launch|start\s+up)\s+(?P<target>.+?)"
    r"(?:\s+(?:for\s+me|please|now|in\s+the\s+file\s+manager))*\s*[.!?]*\s*$", re.I)
_HI = re.compile(r"^\s*(?P<target>.+?)\s+(?:को\s+)?(?:खोलो|खोलिए|खोलें|खोल\s+दो|खोल\s+दीजिए|ओपन\s+करो|ओपन\s+कीजिए|ओपन\s+कर\s+दो)\s*[।.!]*\s*$")
_TE = re.compile(r"^\s*(?P<target>.+?)\s+(?:ని\s+|ను\s+)?(?:తెరువు|తెరవు|తెరవండి|ఓపెన్\s+చెయ్యి|ఓపెన్\s+చేయి|ఓపెన్\s+చేయండి)\s*[.!]*\s*$")
# "it", "that pdf", "the above document", "the new spreadsheet"
_PREVIOUS = re.compile(
    r"^(?:it|that|this|the\s+(?:above|last|previous|same|new|created|saved)\s+(?:\w+\s+)?"
    r"(?:pdf|document|doc|file|docx|word\s+file|spreadsheet|excel(?:\s+file)?|sheet|report)|"
    r"(?:that|this|the)\s+(?:pdf|document|file|spreadsheet|excel\s+file|report|word\s+file))$", re.I)
# "open youtube.com", "open https://example.org/page": the user's own browser, http(s) only
_URL = re.compile(r"^(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,24}(?::\d{2,5})?(?:/\S*)?$", re.I)
_FOLDER_WORDS = re.compile(r"\s+(?:folder|directory|dir|फोल्डर|फ़ोल्डर|ఫోల్డర్)$", re.I)
_LOOKS_LIKE_PATH = re.compile(r"[/~]|\.\w{2,5}$|\s(?:folder|directory)$|फोल्डर|फ़ोल्डर|ఫోల్డర్", re.I)

Runner = Callable[[list[str]], None]


class OpenError(Exception):
    """A clear reason why something wasn't opened."""


@dataclass
class OpenRequest:
    target: str          # as the user wrote it, cleaned ("Downloads", "report.pdf", "firefox")
    raw: str             # the words after "open"
    language: str = "en"


def parse_open_request(text: str) -> OpenRequest | None:
    """An open request if the WHOLE message asks to open one thing, else None
    ("open report.pdf and summarise it" is left to the document agent)."""
    t = re.sub(r"\s+", " ", text).strip()
    if not t or len(t) > 160:
        return None
    for pattern, lang in ((_EN, "en"), (_HI, "hi"), (_TE, "te")):
        m = pattern.match(t)
        if m:
            raw = m.group("target").strip().strip("\"'")
            if re.search(r"\s(?:and|then|और|మరియు)\s|,", raw, re.I):
                return None  # more than one thing to do: not just an open
            target = re.sub(r"^(?:the|my|our|a)\s+", "", raw, flags=re.I).strip()
            target = re.sub(r"\s+(?:app|application|program)$", "", target, flags=re.I)
            target = named_target(target)
            if lang != "en":
                target = re.sub(r"\s*(?:को|ని|ను)$", "", target).strip()
            return OpenRequest(target, raw, lang)
    return None


# "folder named downloads", "the directory called gen_ai", "file named gd.pdf", "folder reports"
_NAMED = re.compile(r"^(?:(?:the|a|my)\s+)?(?P<kind>folder|directory|file|document)\s+"
                    r"(?:(?:named|called)\s+)?['\"]?(?P<name>[^'\"]+?)['\"]?$", re.I)


def named_target(target: str) -> str:
    """"folder named downloads" -> "downloads folder" (seen on the laptop: it went to the file agent,
    which couldn't open anything); "file named gd.pdf" -> "gd.pdf"."""
    m = _NAMED.match(target.strip())
    if not m or m.group("name").lower() in ("manager", "explorer"):
        return target
    name = re.sub(r"^(?:the|my)\s+", "", m.group("name").strip(), flags=re.I)
    return f"{name} folder" if m.group("kind").lower() in ("folder", "directory") else name


def _desktop_available() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _start(argv: list[str]) -> None:
    """Start a program directly (no shell), detached, with no access to our terminal."""
    subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)


@dataclass
class Opened:
    what: str            # "~/Downloads", "Firefox"
    kind: str            # folder / file / app
    note: str = ""


class Opener:
    def __init__(self, guard: PathGuard, apps: dict[str, list[str]] | None = None, *,
                 documents_dir: Path | None = None, runner: Runner = _start,
                 desktop: Callable[[], bool] = _desktop_available,
                 which: Callable[[str], str | None] = shutil.which) -> None:
        self.guard = guard
        self.apps = {k.strip().lower(): list(v) for k, v in (DEFAULT_APPS if apps is None else apps).items()}
        self.documents_dir = documents_dir
        self.run = runner
        self.desktop = desktop
        self.which = which

    # ------------------------------------------------------------------ what is it?
    def app_name(self, target: str) -> str | None:
        key = target.strip().lower()
        key = _APP_ALIASES.get(key, key)
        if key in self.apps:
            return key
        # "firefx", "calculater": the one clearly closest app name (or alias)
        close = best_match(key, [*self.apps, *(a for a in _APP_ALIASES if a.isascii())], cutoff=0.8)
        if close is None:
            return None
        close = _APP_ALIASES.get(close, close)
        return close if close in self.apps else None

    def handles(self, req: OpenRequest) -> bool:
        """True when the target is an app, an earlier document or something path-like; other
        "open ..." messages ("open a new chat") are left to the router model."""
        if self.app_name(req.target) or _PREVIOUS.match(req.target) or self._url(req.target):
            return True
        if _LOOKS_LIKE_PATH.search(req.target) or _FOLDER_ALIASES.get(req.target):
            return True
        name = _FOLDER_WORDS.sub("", req.target).strip()
        known = self._known_names()
        return name.lower() in known or best_match(name, known, cutoff=0.8) is not None

    def _known_names(self) -> set[str]:
        names = {r.name.lower() for r in self.guard.roots} | {"workspace", "assistant workspace", "trash",
                                                              "generated documents", "documents folder"}
        try:  # folders directly inside the allowed folders ("open reports")
            for root in self.guard.roots:
                names |= {p.name.lower() for p in root.path.iterdir() if p.is_dir() and not p.name.startswith(".")}
        except OSError:
            pass
        return names

    # ------------------------------------------------------------------ open
    def open(self, req: OpenRequest, previous: str | None = None) -> Opened:
        """Open the app, file or folder, or raise OpenError / PermissionDenied with the reason."""
        app = self.app_name(req.target)
        if app is not None:
            return self._open_app(app)
        url = self._url(req.target)
        if url is not None:
            return self._open_url(url)
        if _PREVIOUS.match(req.target):
            if not previous:
                raise OpenError("Which file should I open? I haven't saved a document in this conversation yet.")
            path, note = self._find(previous)
        else:
            path, note = self._find(req.target)
        opened = self._open_path(path)
        opened.note = note
        return opened

    @staticmethod
    def _url(target: str) -> str | None:
        """A web address the user typed, or None. "report.pdf" is a file, not a site."""
        t = target.strip()
        if " " in t or not _URL.match(t):
            return None
        host_part = re.sub(r"^https?://", "", t, flags=re.I).split("/", 1)[0]
        if not t.lower().startswith(("http://", "https://")) and f".{host_part.rsplit('.', 1)[-1].lower()}" in OPENABLE:
            return None
        return t if t.lower().startswith(("http://", "https://")) else f"https://{t}"

    def _open_url(self, url: str) -> Opened:
        opener = self.which("xdg-open")
        if opener is None:
            raise OpenError("xdg-open isn't installed, so I can't open the browser here.")
        self._need_desktop()
        self.run([opener, url])  # http(s) only (checked above): the user's default browser
        return Opened(url, "website")

    def _open_app(self, name: str) -> Opened:
        argv = self.apps[name]
        if not argv or Path(argv[0]).name.lower() in FORBIDDEN_PROGRAMS:
            raise OpenError(f"'{name}' is not allowed as an app (it could run any command).")
        exe = self.which(argv[0])
        if exe is None:
            raise OpenError(f"{name.title()} isn't installed on this computer ({argv[0]} not found).")
        self._need_desktop()
        self.run([exe, *argv[1:]])
        return Opened(name.title() if name.islower() else name, "app")

    def _open_path(self, path: Path) -> Opened:
        if path.is_file() and path.suffix.lower() not in OPENABLE:
            raise OpenError(f"For safety I only open documents, pictures, audio, video and folders, "
                            f"not {path.suffix or 'files without an extension'} files (they could run a program).")
        opener = self.which("xdg-open")
        if opener is None:
            raise OpenError("xdg-open isn't installed, so I can't open files here.")
        self._need_desktop()
        self.run([opener, str(path)])
        return Opened(self.guard.display(path), "folder" if path.is_dir() else "file")

    def _need_desktop(self) -> None:
        if not self.desktop():
            raise OpenError("There is no desktop here to open windows on (for example when the assistant "
                            "runs in Docker), so I can't open it.")

    # ------------------------------------------------------------------ where is it?
    def _find(self, target: str) -> tuple[Path, str]:
        name = _FOLDER_WORDS.sub("", target.strip()).strip()
        name = _FOLDER_ALIASES.get(name, name)
        special = {"workspace": self.guard.workspace, "assistant workspace": self.guard.workspace,
                   "assistant_workspace": self.guard.workspace, "trash": self.guard.trash}
        if self.documents_dir is not None:
            special |= {"generated documents": self.documents_dir, "generated_documents": self.documents_dir,
                        "documents folder": self.documents_dir}
        if name.lower() in special and special[name.lower()].exists():
            return special[name.lower()], ""
        path = self.guard.resolve(name)  # PermissionDenied for paths outside the allowed folders
        if path.exists():
            return path, ""
        # not where the name points: look for it by name in the allowed folders
        is_file = bool(Path(name).suffix)
        found = self._search(Path(name).name, file=is_file)
        if len(found) == 1:
            return found[0], ""
        if found:
            where = ", ".join(self.guard.display(p.parent) for p in found[:5])
            raise OpenError(f"There are {len(found)} called {Path(name).name} (in {where}). Please say which one.")
        # a spelling slip ("downloadds", "gradient_descnts.pdf"): the one clearly closest name
        close = self._closest(Path(name).name, file=is_file)
        if close is not None:
            return close, corrected_note(Path(name).name, close.name)
        raise OpenError(f"I can't find {name} in your allowed folders.")

    def _closest(self, name: str, *, file: bool) -> Path | None:
        by_name: dict[str, list[Path]] = {}
        if not file:
            for root in self.guard.roots:
                by_name.setdefault(root.name, []).append(root.path)
        for p in self._search("", file=file, collect=True):
            by_name.setdefault(p.name, []).append(p)
        if file:  # compare like with like: report.pdf with other PDFs first
            same_kind = {n: ps for n, ps in by_name.items() if Path(n).suffix.lower() == Path(name).suffix.lower()}
            by_name = same_kind or by_name
        close = best_match(name, by_name, cutoff=0.8)
        if close is None or len(by_name[close]) != 1:
            return None  # nothing close, or that name exists in two places
        return by_name[close][0]

    def _search(self, name: str, *, file: bool, max_depth: int = 5, max_entries: int = 20000,
                collect: bool = False) -> list[Path]:
        """Files (or folders) called `name` in the allowed folders; with collect=True, all of them."""
        found: list[Path] = []
        seen = 0
        wanted = name.lower()
        for root in self.guard.roots:
            base = len(root.path.parts)
            for dirpath, dirnames, filenames in os.walk(root.path, followlinks=False):
                seen += len(dirnames) + len(filenames)
                if seen > max_entries:
                    return found
                depth = len(Path(dirpath).parts) - base
                dirnames[:] = [] if depth >= max_depth else sorted(d for d in dirnames if not d.startswith("."))
                for entry in (filenames if file else dirnames):
                    if collect or entry.lower() == wanted:
                        p = Path(dirpath) / entry
                        if not p.is_symlink():
                            found.append(p)
        return found


def describe(opened: Opened) -> str:
    if opened.kind == "app":
        text = f"Opened {opened.what}."
    elif opened.kind == "folder":
        text = f"Opened {opened.what} in the file manager."
    elif opened.kind == "website":
        text = f"Opened {opened.what} in your browser."
    else:
        text = f"Opened {opened.what}."
    return f"{text} ({opened.note})" if opened.note else text


def check_apps(apps: dict[str, Sequence[str]]) -> dict[str, list[str]]:
    """Settings check: every app is a list of plain words, and never a shell or interpreter."""
    clean: dict[str, list[str]] = {}
    for name, argv in apps.items():
        argv = [str(a) for a in argv]
        if not argv or not argv[0].strip():
            raise ValueError(f"open_apps[{name!r}] is empty.")
        if Path(argv[0]).name.lower() in FORBIDDEN_PROGRAMS:
            raise ValueError(f"open_apps[{name!r}] starts {argv[0]!r}, which can run any command: not allowed.")
        if any(ch in a for a in argv for ch in ";|&$`<>\n"):
            raise ValueError(f"open_apps[{name!r}] contains shell characters: not allowed.")
        clean[name] = argv
    return clean
