"""Saved facts in data/memory.sqlite: they survive a restart, replace each other, stay small."""

from __future__ import annotations

import pytest

from app.memory.memory_requests import Fact
from app.memory.memory_store import MemoryFull, MemoryStore


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "data" / "memory.sqlite")


def test_facts_survive_a_restart(tmp_path, store):
    store.save(Fact("name", "Vishnu"))
    store.save(Fact("", "I prefer short emails"))
    again = MemoryStore(tmp_path / "data" / "memory.sqlite")
    assert [(f.label, f.value) for f in again.all()] == [("name", "Vishnu"), ("", "I prefer short emails")]


def test_a_new_value_replaces_the_old_one_and_returns_it(store):
    assert store.save(Fact("manager", "Ravi")) is None
    assert store.save(Fact("Manager", "Kumar")) == "Ravi"
    assert [(f.label.lower(), f.value) for f in store.all()] == [("manager", "Kumar")]


def test_the_same_sentence_is_kept_once(store):
    store.save(Fact("", "I prefer short emails"))
    assert store.save(Fact("", "i prefer short emails.")) == "I prefer short emails"
    assert len(store.all()) == 1


def test_find_by_name_value_or_a_misspelt_name(store):
    store.save(Fact("manager", "Ravi"))
    store.save(Fact("", "I prefer short emails"))
    assert store.find("manager").value == "Ravi"
    assert store.find("manger").value == "Ravi"
    assert store.find("I prefer short emails").value == "I prefer short emails"
    assert store.find("short emails").value == "I prefer short emails"
    assert store.find("car") is None


def test_forget(store):
    store.save(Fact("manager", "Ravi"))
    store.save(Fact("name", "Vishnu"))
    store.forget(store.find("manager"))
    assert [f.label for f in store.all()] == ["name"]
    assert store.forget_all() == 1 and store.all() == []


def test_a_forgotten_value_is_gone_from_the_file(tmp_path, store):
    store.save(Fact("address", "42 Banyan Street"))
    store.forget(store.find("address"))
    data = b"".join(p.read_bytes() for p in (tmp_path / "data").iterdir())
    assert b"Banyan" not in data


def test_the_memory_has_a_size_limit(tmp_path):
    store = MemoryStore(tmp_path / "m.sqlite", max_chars=60)
    store.save(Fact("name", "Vishnu"))
    with pytest.raises(MemoryFull):
        store.save(Fact("", "x" * 80))
    assert len(store.all()) == 1


def test_prompt_text(store):
    assert store.prompt() == ""  # nothing saved: the prompt stays as it was
    store.save(Fact("name", "Vishnu"))
    store.save(Fact("", "I prefer short emails"))
    text = store.prompt()
    assert "- The user's name: Vishnu" in text and '- The user said: "I prefer short emails"' in text


def test_a_broken_file_never_stops_the_chat(tmp_path):
    path = tmp_path / "memory.sqlite"
    path.write_bytes(b"this is not a database at all" * 50)
    assert MemoryStore(path).prompt() == ""


def test_saved_values_are_taken_out_of_a_search_query(store):
    store.save(Fact("manager", "Ravi Kumar"))
    store.save(Fact("city", "Hyderabad"))
    assert store.redact("leave policy Ravi Kumar 2026", said="what is the leave policy") == "leave policy 2026"
    # the user wrote it in this conversation: it stays
    assert store.redact("weather Hyderabad", said="weather in hyderabad?") == "weather Hyderabad"
    assert store.redact("Ravi Kumar", said="find it") == ""
    # one part of a name is private too, also from a sentence; ordinary words are not
    assert store.redact("ravi leave policy", said="leave policy") == "leave policy"
    store.save(Fact("", "I work at Zentree as a software engineer"))
    assert store.redact("Zentree software salaries", said="salaries") == "software salaries"
    # part of another word is not the value
    store.save(Fact("nickname", "Vi"))
    assert store.redact("vitamin D", said="") == "vitamin D"


# ---------------------------------------------------------------- blanks in a text (29 Dec 2026)
def test_saved_facts_fill_the_blanks_in_a_letter(store):
    store.save(Fact("name", "Viishhnu"))
    store.save(Fact("manager", "sujeeth"))
    store.save(Fact("designation", "AI Engineer"))
    letter = ("Dear [Manager's Name],\n\nfrom [start date].\n\nBest regards,\n[Your Full Name]\n[Your Job Title]\n"
              "[Your Contact Information]")
    assert store.fill(letter) == ("Dear Sujeeth,\n\nfrom [start date].\n\nBest regards,\nViishhnu\nAI Engineer\n"
                                  "[Your Contact Information]")
    assert store.fill("प्रिय [मैनेजर का नाम], [आपका नाम]") == "प्रिय Sujeeth, Viishhnu"


def test_only_a_clear_blank_is_filled(store):
    store.save(Fact("name", "Viishhnu"))
    for text in ("[Name]", "[Recipient's Name]", "[Colleague's Name]", "[1]", "[your name](https://x.org)", "Your Name"):
        assert store.fill(text) == text
    store.forget_all()
    assert store.fill("[Your Name]") == "[Your Name]"
