"""Opening folders, files, websites and listed apps: code only, allowed folders only, viewable
file types only, never a shell. The desktop is faked (nothing really opens)."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.open_agent import OpenAgent
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.opener import Opener, check_apps, parse_open_request

CFG = {"configurable": {"thread_id": "t"}}


@pytest.fixture
def home(tmp_path):
    ws = tmp_path / "assistant_workspace"
    (ws / ".trash").mkdir(parents=True)
    (ws / "generated_documents").mkdir()
    (ws / "reports").mkdir()
    (ws / "reports" / "gd.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "Downloads" / "photos").mkdir(parents=True)
    (tmp_path / "Downloads" / "run.sh").write_text("echo hi")
    (tmp_path / "Downloads" / "notes.txt").write_text("hi")
    (tmp_path / "secret").mkdir()
    return tmp_path


class Desktop:
    def __init__(self):
        self.started: list[list[str]] = []

    def run(self, argv):
        self.started.append(argv)


def make(home, desktop, *, has_display=True, installed=("firefox", "xdg-open", "nautilus")):
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads"])
    opener = Opener(guard, documents_dir=home / "assistant_workspace" / "generated_documents",
                    runner=desktop.run, desktop=lambda: has_display,
                    which=lambda name: f"/usr/bin/{name}" if name in installed else None)
    audit = AuditLog(home / "audit.jsonl")
    calls = []

    def router(messages):
        calls.append(messages)
        return RouteDecision(reason="model", intent="chat")

    graph = build_graph(FakeListChatModel(responses=["chat reply"] * 5), router, InMemorySaver(),
                        open_agent=OpenAgent(opener, audit))
    return graph, calls, audit


def say(graph, text):
    return graph.invoke({"messages": [HumanMessage(text)]}, CFG)


@pytest.mark.parametrize("text, target", [
    ("open my Downloads folder", "Downloads folder"),
    ("please open firefox", "firefox"),
    ("can you open report.pdf for me", "report.pdf"),
    ("Open the above PDF.", "above PDF"),
    ("launch the calculator app", "calculator"),
    ("डाउनलोड्स फोल्डर खोलो", "डाउनलोड्स फोल्डर"),
    ("ఫైర్‌ఫాక్స్ ఓపెన్ చేయి", "ఫైర్‌ఫాక్స్"),
])
def test_open_requests_are_understood(text, target):
    req = parse_open_request(text)
    assert req is not None and req.target == target


@pytest.mark.parametrize("text", [
    "open report.pdf and summarise it",        # more than opening: the document agent's job
    "what is open source software",
    "how do I open a bank account",
])
def test_other_messages_are_not_open_requests(text):
    assert parse_open_request(text) is None


def test_folder_opens_in_the_file_manager_without_the_router_model(home):
    desktop = Desktop()
    graph, calls, audit = make(home, desktop)
    out = say(graph, "open my Downloads folder")
    assert calls == [] and out["intent"] == "open"
    assert desktop.started == [["/usr/bin/xdg-open", str(home / "Downloads")]]
    assert out["messages"][-1].content.endswith("Downloads in the file manager.")
    entry = audit.tail(1)[0]
    assert entry["event"] == "open" and entry["ok"] is True and entry["kind"] == "folder"


def test_folders_and_files_are_found_by_name(home):
    desktop = Desktop()
    graph, _, _ = make(home, desktop)
    say(graph, "open the reports folder")                     # inside the workspace
    say(graph, "open gd.pdf")                                 # only one file with that name
    say(graph, "open photos")                                 # a folder inside Downloads
    assert [a[1] for a in desktop.started] == [str(home / "assistant_workspace" / "reports"),
                                              str(home / "assistant_workspace" / "reports" / "gd.pdf"),
                                              str(home / "Downloads" / "photos")]


def test_the_document_saved_earlier_is_opened_even_after_a_move(home):
    desktop = Desktop()
    graph, _, _ = make(home, desktop)
    graph.update_state(CFG, {"messages": [
        HumanMessage("research gradient descent and save a pdf"),
        AIMessage(f"Saved {home}/assistant_workspace/generated_documents/gd.pdf (PDF, 40 KB)."),
    ]})
    out = say(graph, "open that pdf")       # it was moved to reports/ since
    assert desktop.started == [["/usr/bin/xdg-open", str(home / "assistant_workspace" / "reports" / "gd.pdf")]]
    assert out["messages"][-1].content == f"Opened {home}/assistant_workspace/reports/gd.pdf."


def test_apps_come_only_from_the_list(home):
    desktop = Desktop()
    graph, calls, _ = make(home, desktop)
    assert say(graph, "open firefox")["messages"][-1].content == "Opened Firefox."
    assert desktop.started == [["/usr/bin/firefox"]]
    out = say(graph, "open the calculator")      # listed but not installed
    assert "isn't installed" in out["messages"][-1].content and len(desktop.started) == 1
    out = say(graph, "open a new chat")          # not an app or a path: the router decides
    assert out["intent"] == "chat" and len(calls) == 1


def test_websites_open_in_the_browser(home):
    desktop = Desktop()
    graph, _, _ = make(home, desktop)
    assert say(graph, "open youtube.com")["messages"][-1].content == "Opened https://youtube.com in your browser."
    assert desktop.started == [["/usr/bin/xdg-open", "https://youtube.com"]]


def test_refused_things(home):
    desktop = Desktop()
    graph, _, audit = make(home, desktop)
    out = say(graph, "open Downloads/run.sh")                    # a script could run
    assert "only open documents" in out["messages"][-1].content
    out = say(graph, "open /etc/passwd")                         # outside the allowed folders
    assert "outside the allowed folders" in out["messages"][-1].content
    out = say(graph, "open ../secret folder")
    assert "outside the allowed folders" in out["messages"][-1].content
    out = say(graph, "open missing.pdf")
    assert "can't find missing.pdf" in out["messages"][-1].content
    assert desktop.started == []
    assert all(e["ok"] is False for e in audit.tail(4))


def test_no_desktop_means_a_clear_message(home):
    desktop = Desktop()
    graph, _, _ = make(home, desktop, has_display=False)
    out = say(graph, "open Downloads/notes.txt")
    assert "no desktop" in out["messages"][-1].content and desktop.started == []


def test_app_settings_never_allow_a_shell():
    assert check_apps({"gimp": ["gimp"]}) == {"gimp": ["gimp"]}
    for bad in ({"x": ["bash", "-c", "rm -rf ~"]}, {"x": ["/usr/bin/python3"]}, {"x": ["firefox; rm"]}, {"x": []}):
        with pytest.raises(ValueError):
            check_apps(bad)
