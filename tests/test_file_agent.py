"""File agent inside the real graph: plan -> approval pause -> execute, with fake models."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.agents.file_agent import NOT_A_FILE_TASK, FileAgent
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.memory.checkpointer import sqlite_checkpointer
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.file_tools import FileTools


def files_router(_messages):
    return RouteDecision(reason="file task", intent="files")


class ScriptedCaller:
    """Returns a fixed AIMessage (with tool calls) and counts how often it was called."""

    def __init__(self, *tool_calls, content=""):
        self.msg = AIMessage(content=content, tool_calls=[
            {"name": n, "args": a, "id": f"c{i}"} for i, (n, a) in enumerate(tool_calls)
        ])
        self.calls = 0

    def __call__(self, _messages):
        self.calls += 1
        return self.msg


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "home"
    (h / "assistant_workspace" / ".trash").mkdir(parents=True)
    (h / "Downloads").mkdir()
    (h / "Downloads" / "a.pdf").write_text("x")
    (h / "Downloads" / "b.jpg").write_text("y")
    return h


def make(home, caller, checkpointer=None):
    guard = PathGuard(home / "assistant_workspace", [home / "Downloads"])
    tools = FileTools(guard, AuditLog(home / "audit.jsonl"))
    agent = FileAgent(tools, caller)
    graph = build_graph(FakeListChatModel(responses=["chat"]), files_router,
                        checkpointer or InMemorySaver(), file_agent=agent)
    return graph, tools


CFG = {"configurable": {"thread_id": "t"}}


def ask(graph, text):
    return graph.invoke({"messages": [HumanMessage(text)]}, CFG)


def test_organize_pauses_for_approval_then_executes(home):
    caller = ScriptedCaller(("organize_by_type", {"folder": "Downloads"}))
    graph, tools = make(home, caller)
    result = ask(graph, "organize my downloads")
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["type"] == "file_plan_approval" and "PDFs" in payload["summary"]
    assert (home / "Downloads" / "a.pdf").exists()            # nothing changed yet

    result = graph.invoke(Command(resume={"approved": True}), CFG)
    assert (home / "Downloads" / "PDFs" / "a.pdf").exists()
    assert (home / "Downloads" / "Images" / "b.jpg").exists()
    assert result["messages"][-1].content.startswith("Done:")
    assert caller.calls == 1                                   # resume did NOT re-run the model
    assert result.get("file_plan") is None


def test_rejection_changes_nothing(home):
    graph, tools = make(home, ScriptedCaller(("trash_path", {"path": "Downloads/a.pdf"})))
    ask(graph, "delete a.pdf")
    result = graph.invoke(Command(resume={"approved": False}), CFG)
    assert (home / "Downloads" / "a.pdf").exists()
    assert "Nothing was changed" in result["messages"][-1].content
    events = [e["event"] for e in tools.audit.tail()]
    assert events == ["tool_call", "plan_proposed", "rejected"]


def test_safe_workspace_change_runs_without_approval(home):
    caller = ScriptedCaller(("create_folders", {"base_path": "projects/demo", "subfolders": ["src"]}))
    graph, _ = make(home, caller)
    result = ask(graph, "create a project folder")
    assert "__interrupt__" not in result
    assert (home / "assistant_workspace" / "projects" / "demo" / "src").is_dir()


def test_read_only_tool_answers_directly(home):
    graph, _ = make(home, ScriptedCaller(("search_files", {"folder": "Downloads", "pattern": "pdf"})))
    result = ask(graph, "find pdfs")
    assert "__interrupt__" not in result and "a.pdf" in result["messages"][-1].content


def test_denied_path_is_reported_and_audited(home):
    graph, tools = make(home, ScriptedCaller(("list_folder", {"path": "/etc"})))
    result = ask(graph, "show /etc")
    assert "outside the allowed folders" in result["messages"][-1].content
    assert tools.audit.tail()[-1]["event"] == "denied"


def test_misrouted_request_asks_to_rephrase(home):
    graph, _ = make(home, ScriptedCaller(content=NOT_A_FILE_TASK))
    result = ask(graph, "make an excel sheet with columns name and email")
    assert "rephrase" in result["messages"][-1].content


def test_unknown_tool_is_refused(home):
    graph, _ = make(home, ScriptedCaller(("run_shell", {"cmd": "rm -rf ~"})))
    result = ask(graph, "do it")
    assert "Unknown tool" in result["messages"][-1].content


def test_pending_approval_survives_restart(home, tmp_path):
    db = tmp_path / "c.sqlite"
    caller = ScriptedCaller(("trash_path", {"path": "Downloads/a.pdf"}))
    with sqlite_checkpointer(db) as cp:
        graph, _ = make(home, caller, cp)
        assert "__interrupt__" in ask(graph, "delete a.pdf")
    # app restarts
    with sqlite_checkpointer(db) as cp:
        graph, _ = make(home, caller, cp)
        snapshot = graph.get_state(CFG)
        assert snapshot.next == ("file_approval",)
        graph.invoke(Command(resume={"approved": True}), CFG)
    assert not (home / "Downloads" / "a.pdf").exists()
    assert caller.calls == 1
