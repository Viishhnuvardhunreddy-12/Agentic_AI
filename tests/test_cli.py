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
