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
