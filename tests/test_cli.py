"""CLI approval prompt: only an explicit y/n answers it."""

from __future__ import annotations

import pytest

from app import main


@pytest.mark.parametrize(("answers", "expected"), [
    (["", "", "y"], True),        # stray Enters (e.g. from a paste) are ignored
    (["maybe", "n"], False),
    (["YES"], True),
])
def test_approval_needs_explicit_answer(monkeypatch, answers, expected):
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(it))
    assert main.ask_approval({"summary": "plan"}) is expected


def test_approval_eof_means_no(monkeypatch):
    def eof(_prompt=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", eof)
    assert main.ask_approval({"summary": "plan"}) is False


class InvokeGraph:
    """A fake graph written with invoke(); run_turn streams, so stream() replays invoke()."""

    def stream(self, payload, config, stream_mode=None):
        result = dict(self.invoke(payload, config))
        interrupts = result.pop("__interrupt__", None)
        if interrupts:
            yield "updates", {"__interrupt__": interrupts}
        yield "values", result


def test_run_turn_prints_every_new_reply(capsys):
    from langchain_core.messages import AIMessage, HumanMessage

    from app.main import run_turn

    class Graph(InvokeGraph):
        def invoke(self, payload, config):
            return {"messages": [HumanMessage("old"), AIMessage("old reply"), HumanMessage("new"),
                                 AIMessage("Research answer [1]"), AIMessage("Saved x.pdf")]}

    run_turn(Graph(), {"messages": []}, {}, debug=False)
    out = capsys.readouterr().out
    assert "old reply" not in out
    assert "assistant> Research answer [1]" in out and "assistant> Saved x.pdf" in out


def test_run_turn_shows_answer_before_approval_and_calls_voice_hooks(monkeypatch, capsys):
    from types import SimpleNamespace

    from langchain_core.messages import AIMessage, HumanMessage

    import app.main as main_mod

    events = []
    monkeypatch.setattr(main_mod, "ask_approval", lambda payload: events.append("asked") or True)

    class Graph(InvokeGraph):
        calls = 0

        def invoke(self, payload, config):
            Graph.calls += 1
            msgs = [HumanMessage("check X and add it to the pdf"), AIMessage("X is new [1].")]
            if Graph.calls == 1:
                return {"messages": msgs, "__interrupt__": [SimpleNamespace(value={"summary": "s"})]}
            return {"messages": msgs + [AIMessage("Updated x.pdf (PDF, 1 KB).")]}

    replies = main_mod.run_turn(Graph(), {"messages": []}, {}, debug=False,
                                on_reply=lambda r: events.append(r),
                                on_approval=lambda: events.append("notice"))
    assert replies == ["X is new [1].", "Updated x.pdf (PDF, 1 KB)."]
    assert events == ["X is new [1].", "notice", "asked", "Updated x.pdf (PDF, 1 KB)."]


def test_debug_flag_saves_the_apps_debug_lines(tmp_path):
    import logging

    from app.config import Settings
    from app.main import setup_logging

    settings = Settings(_env_file=None, data_dir=tmp_path / "data", logs_dir=tmp_path / "logs",
                        workspace_dir=tmp_path / "ws")
    root, app_log = logging.getLogger(), logging.getLogger("app")
    before = (list(root.handlers), root.level, app_log.level)
    try:
        setup_logging(settings, debug=True)
        logging.getLogger("app.agents.research_agent").debug("Research sources given to the model: x")
        logging.getLogger("httpx").debug("library noise")
        for h in root.handlers:
            h.flush()
        text = (tmp_path / "logs" / "assistant.log").read_text()
        assert "Research sources given to the model" in text and "library noise" not in text
    finally:
        for h in root.handlers[:]:
            if h not in before[0]:
                root.removeHandler(h)
                h.close()
        root.setLevel(before[1])
        app_log.setLevel(before[2])


# "clear" typed in the web page went to the model as a message (laptop, 17 Dec 2026).
@pytest.mark.parametrize("text", ["clear", "/clear", "/new", "Clear chat", "new chat", "start over",
                                  "reset.", "new conversation", "chat clear karo"])
def test_new_conversation_words(text):
    assert main.is_new_conversation_command(text)


@pytest.mark.parametrize("text", ["clear the table in marks.xlsx", "is the sky clear today?",
                                  "explain clear and present danger", "reset my password how?"])
def test_other_messages_are_not_new_conversation_commands(text):
    assert not main.is_new_conversation_command(text)


def test_web_page_uses_the_same_words():
    from pathlib import Path
    import re
    js = (Path(main.__file__).parent / "api" / "static" / "app.js").read_text()
    words = re.search(r"const NEW_CONVERSATION_WORDS = \[(.*?)\];", js, re.S).group(1)
    assert sorted(re.findall(r'"([^"]+)"', words)) == sorted(main.NEW_CONVERSATION_WORDS)


# ---------------------------------------------------------------- saved conversations (Dec 2026)
def _chats():
    from datetime import datetime

    from langchain_core.messages import AIMessage, HumanMessage

    from app.memory.conversations import Conversation

    when = datetime(2026, 12, 15, 10).astimezone()
    return [Conversation("chat-b", [HumanMessage("write an email"), AIMessage("Dear ...")], when, when),
            Conversation("chat-a", [HumanMessage("what is Nipah virus")], when, when)]


def test_threads_are_listed_with_numbers_titles_and_dates():
    lines = main.chat_lines(_chats(), current="chat-a")
    assert "1." in lines[0] and "write an email" in lines[0] and "15 Dec 2026" in lines[0]
    assert "chat-b" in lines[0] and "*" not in lines[0]
    assert "2." in lines[1] and "*" in lines[1]


@pytest.mark.parametrize(("which", "expected"), [
    ("1", "chat-b"), ("2", "chat-a"), ("chat-a", "chat-a"), ("3", None), ("0", None), ("", None),
    ("nonsense", None)])
def test_pick_a_chat_by_number_or_name(which, expected):
    found = main.pick_chat(which, _chats())
    assert (found.id if found else None) == expected


@pytest.mark.parametrize(("text", "which"), [
    ("/delete", ""), ("/delete 2", "2"), ("/delete chat-a", "chat-a"), ("delete this chat", ""),
    ("Delete chat.", ""), ("delete this conversation", ""), ("clear", None), ("delete report.pdf", None),
    ("/deleted", None), ("delete the chat about dogs", None)])
def test_delete_commands(text, which):
    assert main.delete_command(text) == which


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    """A terminal session: the real `main.main()` with fake models, typed lines in, text out."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from app.config import Settings
    from app.graph.routing import RouteDecision

    settings = Settings(_env_file=None, data_dir=tmp_path / "data", logs_dir=tmp_path / "logs",
                        workspace_dir=tmp_path / "ws", extra_roots=[])
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "check_ollama", lambda s: None)
    monkeypatch.setattr(main, "setup_logging", lambda s, debug=False: s.ensure_dirs())
    monkeypatch.setattr(main, "make_chat_model", lambda *a, **k: FakeListChatModel(
        responses=[f"answer {i}" for i in range(1, 30)]))
    monkeypatch.setattr(main, "make_llm_router",
                        lambda _llm: lambda _m: RouteDecision(reason="test", intent="chat"))

    def session(*lines, args=()):
        typed = iter([*lines, "/quit"])
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(typed))
        assert main.main(list(args)) == 0
        return capsys.readouterr().out
    session.settings = settings
    return session


def test_facts_reach_a_new_conversation(cli):
    out = cli("remember that my name is Vishnu", "/new", "/memory", args=["--new"])
    assert "Saved." in out and out.count("Your name: Vishnu") == 2


def test_open_goes_back_to_an_earlier_conversation(cli):
    cli("tell me about pandas", args=["--new"])
    out = cli("hello", "/threads", "/open 2", "/threads", args=["--new"])
    assert "resuming: 2 earlier messages" in out and "you: tell me about pandas" in out
    assert "I can't find" in cli("/open 9")


def test_delete_asks_first(cli):
    from app.memory.checkpointer import list_threads

    db = cli.settings.checkpoint_db
    cli("tell me about pandas", args=["--new"])
    out = cli("/delete", "n")
    assert "tell me about pandas" in out and "can't be undone" in out and len(list_threads(db)) == 1
    out = cli("delete this chat", "y", "hello")
    assert "Deleted" in out and "New conversation" in out
    chats = list_threads(db)
    assert len(chats) == 1  # only the new one, with "hello"
    assert '"event": "chat_deleted"' in cli.settings.audit_log.read_text()


def test_delete_another_conversation_by_number(cli):
    from app.memory.checkpointer import list_threads

    cli("tell me about pandas", args=["--new"])
    out = cli("hello", "/threads", "/delete 2", "y", "still here", args=["--new"])
    assert "New conversation" not in out and "answer" in out
    assert len(list_threads(cli.settings.checkpoint_db)) == 1


def test_a_conversation_named_like_a_number(cli):
    from app.memory.checkpointer import list_threads

    cli("tell me about pandas", args=["--thread", "work"])
    cli("hello", args=["--thread", "1"])
    out = cli("/delete", "y", args=["--thread", "1"])  # this one, not number 1 in a list
    assert 'conversation "hello"' in out and list_threads(cli.settings.checkpoint_db) == ["work"]
    cli("hello", args=["--thread", "2024"])
    assert "you: hello" in cli("/open 2024", args=["--new"])


def test_delete_with_nothing_saved(cli):
    assert "nothing to delete" in cli("/delete", args=["--new"])
