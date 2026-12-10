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
    """Plays back model turns. Each positional arg is one turn: a list of (tool, args) pairs.
    `content` is the text of the first turn. After the script ends, the model says DONE."""

    def __init__(self, *turns, content=""):
        if turns and isinstance(turns[0], tuple):  # shorthand: tool calls of a single turn
            turns = (list(turns),)
        self.turns = [
            AIMessage(content=content if i == 0 else "", tool_calls=[
                {"name": n, "args": a, "id": f"c{i}_{j}"} for j, (n, a) in enumerate(turn)
            ]) for i, turn in enumerate(turns)
        ] or [AIMessage(content=content)]
        self.calls = 0
        self.seen: list[list] = []

    def __call__(self, messages):
        self.seen.append(list(messages))
        self.calls += 1
        if self.calls <= len(self.turns):
            return self.turns[self.calls - 1]
        return AIMessage("DONE")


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
    reply = result["messages"][-1].content
    assert "__interrupt__" not in result and "a.pdf" in reply and "DONE" not in reply


def test_denied_path_is_reported_and_audited(home):
    graph, tools = make(home, ScriptedCaller(("list_folder", {"path": "/etc"})))
    result = ask(graph, "show /etc")
    assert "outside the allowed folders" in result["messages"][-1].content
    assert tools.audit.tail()[-1]["event"] == "denied"


def test_misrouted_request_asks_to_rephrase(home):
    graph, _ = make(home, ScriptedCaller(content=NOT_A_FILE_TASK))
    result = ask(graph, "make an excel sheet with columns name and email")
    reply = result["messages"][-1].content
    assert "can't do that as a file task" in reply and "Downloads" in reply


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


def test_look_then_act_in_two_rounds(home):
    """'Move all PDFs to Reports': search first, then move what was found."""
    caller = ScriptedCaller(
        [("search_files", {"folder": "Downloads", "pattern": "pdf"})],
        [("move_path", {"source": "Downloads/a.pdf", "destination": "Reports"})],
    )
    graph, _ = make(home, caller)
    result = ask(graph, "move all pdfs in downloads to Reports")
    assert caller.calls == 2
    tool_msgs = [m for m in caller.seen[1] if m.type == "tool"]
    assert tool_msgs and "a.pdf" in tool_msgs[0].content      # model saw the search result
    assert "__interrupt__" in result and "Reports" in result["__interrupt__"][0].value["summary"]
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert (home / "assistant_workspace" / "Reports" / "a.pdf").exists()


def test_loop_is_bounded_and_dedupes_repeats(home):
    class Repeater(ScriptedCaller):
        def __call__(self, messages):
            self.calls += 1
            return AIMessage("", tool_calls=[{"name": "list_folder", "args": {"path": "Downloads"},
                                              "id": f"x{self.calls}"}])

    caller = Repeater()
    graph, tools = make(home, caller)
    result = ask(graph, "list downloads")
    assert caller.calls == 4                                     # max_rounds
    assert result["messages"][-1].content.count("a.pdf") == 1    # shown once
    assert sum(e["event"] == "tool_call" for e in tools.audit.tail(50)) == 1


def test_model_refusal_text_is_passed_on(home):
    graph, _ = make(home, ScriptedCaller(content="I can't access system folders like /etc."))
    result = ask(graph, "show /etc")
    assert "can't access" in result["messages"][-1].content


def test_create_folder_round_does_not_stop_the_moves(home):
    """Real laptop failure: search -> create Reports -> (loop used to stop here) -> moves."""
    (home / "Downloads" / "c.pdf").write_text("z")
    caller = ScriptedCaller(
        [("search_files", {"folder": "Downloads", "pattern": "pdf"})],
        [("create_folders", {"base_path": "Downloads/Reports"})],
        [("move_path", {"source": "Downloads/a.pdf", "destination": "Downloads/Reports"}),
         ("move_path", {"source": "Downloads/c.pdf", "destination": "Downloads/Reports"})],
    )
    graph, _ = make(home, caller)
    result = ask(graph, "find pdfs in downloads and move them to Reports")
    assert caller.calls == 3
    summary = result["__interrupt__"][0].value["summary"]
    assert summary.count("create folder") == 1          # duplicate mkdirs merged
    assert summary.count("move:") == 2
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert sorted(p.name for p in (home / "Downloads" / "Reports").iterdir()) == ["a.pdf", "c.pdf"]


def test_done_with_nothing_done_explains_allowed_folders(home):
    graph, _ = make(home, ScriptedCaller(content="DONE"))
    result = ask(graph, "show me /etc")
    reply = result["messages"][-1].content
    assert "can only work with files in" in reply and "Downloads" in reply


def test_move_matching_moves_every_match_in_one_call(home):
    """Real laptop failure: only a.pdf was planned, b.pdf was missed."""
    (home / "Downloads" / "B.PDF").write_text("z")
    caller = ScriptedCaller(("move_matching", {"folder": "Downloads", "pattern": "pdf",
                                               "destination": "Downloads/Reports"}))
    graph, _ = make(home, caller)
    result = ask(graph, "move all pdfs in downloads to Reports")
    assert caller.calls == 1
    summary = result["__interrupt__"][0].value["summary"]
    assert "a.pdf" in summary and "B.PDF" in summary and "b.jpg" not in summary
    graph.invoke(Command(resume={"approved": True}), CFG)
    assert sorted(x.name for x in (home / "Downloads" / "Reports").iterdir()) == ["B.PDF", "a.pdf"]
