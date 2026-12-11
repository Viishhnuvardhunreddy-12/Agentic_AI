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


def test_run_turn_prints_every_new_reply(capsys):
    from langchain_core.messages import AIMessage, HumanMessage

    from app.main import run_turn

    class Graph:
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

    class Graph:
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
