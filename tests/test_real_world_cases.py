"""The requests of benchmarks/real_world.py: here only that the set is sound (the real model decides them on the laptop)."""

from __future__ import annotations

import json

from benchmarks.real_world import CASES, situations


def test_the_cases_are_sound():
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    before = situations()
    assert len(cases) >= 270 and {c["context"] for c in cases} == set(before)
    assert len({(c["context"], c["message"].lower()) for c in cases}) == len(cases)
    handlers = {"chat", "research", "document", "multi_step", "picture", "clock", "memory", "unsupported"}
    assert all(c["ok"] and set(c["ok"]) <= handlers and c["set"] in ("own", "hidden") for c in cases)
    assert before["none"] == [] and all(m.content for messages in before.values() for m in messages)
