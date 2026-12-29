"""Saved chats: list with titles and dates, search, delete. Uses the real chat database."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from app.graph.state import AssistantState
from app.memory.checkpointer import list_threads, sqlite_checkpointer
from app.memory.conversations import (Conversation, delete_conversation, load_conversations, memory_reply, period,
                                      search_conversations, without_memory_turns)


def chat_graph(cp):
    """Saves the messages it is given, like a finished turn."""
    g = StateGraph(AssistantState)
    g.add_node("noop", lambda s: {})
    g.add_edge(START, "noop")
    g.add_edge("noop", END)
    return g.compile(checkpointer=cp)


def save_chat(db, thread_id, *messages):
    with sqlite_checkpointer(db) as cp:
        chat_graph(cp).invoke({"messages": list(messages)}, {"configurable": {"thread_id": thread_id}})


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "checkpoints.sqlite"
    save_chat(path, "chat-nipah", HumanMessage("research on Nipah virus"),
              AIMessage("Nipah virus is spread by fruit bats [1]. There is no approved vaccine [2].\n\n"
                        "Sources:\n[1] WHO, https://who.int/nipah"))
    save_chat(path, "chat-email", HumanMessage("write a leave email to my CEO"),
              AIMessage("Subject: Leave request\n\nDear Sir,\n\nI would like to take three days off."))
    save_chat(path, "chat-dogs", HumanMessage("hello"), AIMessage("Hi! How can I help?"),
              HumanMessage("which dogs are good with children"),
              AIMessage("Labradors and Beagles are good with children. Every dog needs training."))
    return path


# ---------------------------------------------------------------- listing
def test_list_newest_first_with_title_and_time(db):
    chats = load_conversations(db)
    assert [c.id for c in chats] == ["chat-dogs", "chat-email", "chat-nipah"]
    assert [c.title for c in chats] == ["hello", "write a leave email to my CEO", "research on Nipah virus"]
    now = datetime.now().astimezone()
    for c in chats:
        assert c.started <= c.updated <= now and now - c.started < timedelta(minutes=5)


def test_list_can_be_limited_and_a_missing_database_is_empty(db, tmp_path):
    assert [c.id for c in load_conversations(db, limit=1)] == ["chat-dogs"]
    assert load_conversations(tmp_path / "none.sqlite") == []
    assert not (tmp_path / "none.sqlite").exists()


# ---------------------------------------------------------------- search
def ids(result):
    return [f.conversation.id for f in result.found]


def test_search_finds_the_right_chat_with_question_and_answer(db):
    r = search_conversations(load_conversations(db), "Nipah virus")
    assert ids(r) == ["chat-nipah"]
    assert r.found[0].question == "research on Nipah virus"
    assert r.found[0].answer.startswith("Nipah virus is spread by fruit bats")
    assert "Sources" not in r.found[0].answer and "who.int" not in r.found[0].answer


def test_the_matching_question_is_shown_not_the_first_one(db):
    r = search_conversations(load_conversations(db), "dogs children")
    assert ids(r) == ["chat-dogs"] and r.found[0].question == "which dogs are good with children"


def test_a_misspelt_word_finds_the_chat_and_is_said(db):
    r = search_conversations(load_conversations(db), "Nipha virus")
    assert ids(r) == ["chat-nipah"]
    assert r.note == "I took 'nipha' to mean 'nipah'."


def test_plural_and_singular_match(db):
    assert ids(search_conversations(load_conversations(db), "leave emails")) == ["chat-email"]


def test_nothing_found(db):
    r = search_conversations(load_conversations(db), "quantum computing")
    assert r.found == [] and r.total == 0


def test_the_best_match_wins_over_the_newest(db):
    save_chat(db, "chat-new", HumanMessage("what is a computer virus"), AIMessage("A harmful program."))
    assert ids(search_conversations(load_conversations(db), "Nipah virus")) == ["chat-nipah"]


def test_earlier_memory_questions_dont_find_themselves(db):
    save_chat(db, "chat-asked", HumanMessage("what did we discuss about Nipah virus?"),
              memory_reply("I found 1 earlier chat about Nipah virus."), HumanMessage("thanks"), AIMessage("Sure."))
    assert ids(search_conversations(load_conversations(db), "Nipah virus")) == ["chat-nipah"]


def test_hindi_words(db):
    save_chat(db, "chat-hi", HumanMessage("छुट्टी के लिए पत्र लिखो"), AIMessage("प्रिय महोदय, मुझे छुट्टी चाहिए।"))
    assert ids(search_conversations(load_conversations(db), "छुट्टी")) == ["chat-hi"]


def test_by_time():
    now = datetime(2026, 12, 29, 15, 0).astimezone()  # a Tuesday
    def chat(name, start, end=None):
        return Conversation(name, [HumanMessage(name)], start, end or start)
    chats = [chat("today", now - timedelta(hours=2)),
             chat("both days", now - timedelta(days=1), now - timedelta(hours=1)),
             chat("yesterday", now - timedelta(days=1)),
             chat("last week", now - timedelta(days=6)),
             chat("last month", now - timedelta(days=35))]
    def found(when):
        return ids(search_conversations(chats, "", when, now=now, limit=9))
    assert found("today") == ["today", "both days"]
    assert found("yesterday") == ["both days", "yesterday"]
    assert found("last week") == ["last week"]
    assert found("this week") == ["today", "both days", "yesterday"]
    assert found("last month") == ["last month"]
    assert ids(search_conversations(chats, "", now=now, limit=2)) == ["today", "both days"]


def test_periods_across_new_year():
    start, end = period("last month", datetime(2027, 1, 5, 9).astimezone())
    assert (start.year, start.month, start.day) == (2026, 12, 1) and (end.year, end.month) == (2027, 1)


def test_more_matches_than_shown_are_counted(db):
    for i in range(5):
        save_chat(db, f"chat-p{i}", HumanMessage("pandas question"), AIMessage("Use groupby."))
    r = search_conversations(load_conversations(db), "pandas")
    assert ids(r) == ["chat-p4", "chat-p3", "chat-p2"] and r.total == 5


def test_a_damaged_chat_is_skipped(db):
    import sqlite3
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE checkpoints SET checkpoint = ? WHERE thread_id = 'chat-email'", (b"\xc1broken",))
    assert [c.id for c in load_conversations(db)] == ["chat-dogs", "chat-nipah"]


# ---------------------------------------------------------------- what research may see
def test_memory_turns_are_left_out():
    msgs = [HumanMessage("remember my manager is Ravi"), memory_reply("Saved. Your manager: Ravi."),
            HumanMessage("hi"), AIMessage("Hello."), HumanMessage("weather in Delhi")]
    assert [m.content for m in without_memory_turns(msgs)] == ["hi", "Hello.", "weather in Delhi"]


# ---------------------------------------------------------------- delete
def test_a_deleted_chat_is_gone_from_the_files_while_the_app_runs(db):
    with sqlite_checkpointer(db) as cp:
        assert delete_conversation(cp, "chat-nipah") is True
        assert list_threads(db) == ["chat-dogs", "chat-email"]
        left = b"".join(p.read_bytes() for p in db.parent.iterdir())
        assert b"fruit bats" not in left and b"Labradors" in left
        assert delete_conversation(cp, "chat-nipah") is False  # already gone
        assert delete_conversation(cp, "") is False


def test_a_chat_can_continue_after_another_is_deleted(db):
    with sqlite_checkpointer(db) as cp:
        delete_conversation(cp, "chat-email")
        chat_graph(cp).invoke({"messages": [HumanMessage("more")]}, {"configurable": {"thread_id": "chat-dogs"}})
    assert [len(c.messages) for c in load_conversations(db)] == [5, 2]
