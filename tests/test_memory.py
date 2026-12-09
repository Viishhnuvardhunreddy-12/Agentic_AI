"""Conversations persist in SQLite across app restarts."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.graph.workflow import build_graph
from app.memory.checkpointer import list_threads, sqlite_checkpointer


def test_conversation_survives_restart(tmp_path, chat_model, router):
    db = tmp_path / "data" / "checkpoints.sqlite"
    cfg = {"configurable": {"thread_id": "persist"}}

    # first "app run"
    with sqlite_checkpointer(db) as cp:
        graph = build_graph(chat_model, router, cp)
        graph.invoke({"messages": [HumanMessage("my name is Vishnu")]}, cfg)

    # second "app run": new connection, new graph, same file
    with sqlite_checkpointer(db) as cp:
        graph = build_graph(chat_model, router, cp)
        result = graph.invoke({"messages": [HumanMessage("what is my name?")]}, cfg)

    contents = [m.content for m in result["messages"]]
    assert contents[0] == "my name is Vishnu"
    assert len(contents) == 4


def test_list_threads(tmp_path, chat_model, router):
    db = tmp_path / "c.sqlite"
    assert list_threads(db) == []
    with sqlite_checkpointer(db) as cp:
        graph = build_graph(chat_model, router, cp)
        for t in ("first", "second"):
            graph.invoke({"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": t}})
    assert list_threads(db) == ["second", "first"]
