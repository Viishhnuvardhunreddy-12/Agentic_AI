"""Pictures on the web page: sending one, showing it again, deleting it with its conversation."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from app.api.server import create_app
from app.api.turns import Busy, TurnRunner
from app.main import run_turn
from app.tools import pictures
from app.tools.pictures import picture_message, picture_of
from tests.test_picture_agent import BILL, Eyes, Kit, Reader, png
from tests.test_web import BASE, TOKEN, events


@pytest.fixture
def web(tmp_path):
    kit = Kit(tmp_path, Eyes("It is a shop bill.", "The milk cost 112.00."), Reader())
    runner = TurnRunner(kit.graph, kit.stream)
    app = create_app(kit.graph, runner, token=TOKEN, port=8765, checkpoint_db=tmp_path / "none.sqlite", audit=kit.audit,
                     info={"model": "fake", "folders": [], "documents": ""}, log_file=tmp_path / "log",
                     new_thread_id=lambda: "new", pictures=kit.store)
    client = TestClient(app, base_url=BASE)
    client.get(f"/?token={TOKEN}")
    client.kit, client.runner = kit, runner
    return client


def send(web, text="what is this?", data=None, thread="t1"):
    body = {"text": text, "picture": base64.b64encode(png() if data is None else data).decode()}
    return web.post(f"/api/threads/{thread}/messages", json=body)


def kept(web):
    folder = web.kit.store.folder
    return [p.name for p in folder.iterdir()] if folder.exists() else []


def test_a_picture_is_sent_with_the_question(web):
    got = events(send(web))
    reply = next(e for e in got if e["type"] == "reply")
    assert got[0]["intent"] == "picture" and reply["text"] == "It is a shop bill."
    assert reply["picture_text"] == BILL and [reply["picture"]] == kept(web)


def test_it_is_still_there_after_a_reload(web):
    events(send(web))
    events(web.post("/api/threads/t1/messages", json={"text": "how much was the milk?"}))
    asked, answer, later, _ = web.get("/api/threads/t1").json()["messages"]
    assert asked["picture"] in kept(web) and "picture_text" not in asked
    assert answer["picture_text"] == BILL and "picture" not in later
    shown = web.get(f"/api/pictures/{asked['picture']}")
    assert shown.status_code == 200 and shown.headers["content-type"] == "image/png"
    assert shown.headers["x-content-type-options"] == "nosniff"


def test_pictures_need_the_link_and_a_real_name(web, tmp_path):
    events(send(web))
    name = kept(web)[0]
    assert TestClient(web.app, base_url=BASE).get(f"/api/pictures/{name}").status_code == 401
    (tmp_path / "x.png").write_bytes(png())
    for bad in ("..%2Fx.png", "x.png", "0" * 32 + ".png"):
        assert web.get(f"/api/pictures/{bad}").status_code == 404


@pytest.mark.parametrize("data", [b"%PDF-1.7 not a picture", b"<svg onload='alert(1)'/>"])
def test_other_files_are_refused_with_a_reason(web, data):
    r = send(web, data=data)
    assert r.status_code == 400 and "PNG, JPG and WebP" in r.json()["detail"] and not kept(web)
    assert web.get("/api/threads/t1").json()["messages"] == []


def test_broken_and_oversized_uploads(web, monkeypatch):
    assert web.post("/api/threads/t1/messages", json={"text": "x", "picture": "not base64!"}).status_code == 400
    monkeypatch.setattr(pictures, "MAX_BYTES", 20)
    r = send(web)
    assert r.status_code == 400 and "MB" in r.json()["detail"]


def test_nothing_is_kept_when_the_assistant_is_busy(web, monkeypatch):
    def busy(*_a, **_k):
        raise Busy("still working")
    monkeypatch.setattr(web.runner, "send", busy)
    assert send(web).status_code == 409 and not kept(web)


def test_deleting_the_conversation_deletes_the_picture(web):
    events(send(web))
    events(send(web, thread="t2"))
    keep = web.get("/api/threads/t2").json()["messages"][0]["picture"]
    assert web.delete("/api/threads/t1").status_code == 200
    assert kept(web) == [keep]


def test_the_page_may_show_a_picture_before_it_is_sent(web):
    csp = web.get("/").headers["content-security-policy"]
    assert "img-src 'self' blob:;" in csp and "script-src 'self';" in csp


def test_the_terminal_prints_the_text_it_read(tmp_path, capsys):
    kit = Kit(tmp_path, Eyes("It is a shop bill."), Reader())
    message = picture_message("what is this?", kit.store.add(png()))
    replies = run_turn(kit.graph, {"messages": [message]}, {"configurable": {"thread_id": "t"}}, False, live=kit.stream)
    out = capsys.readouterr().out
    assert replies == ["It is a shop bill."]
    assert out.index("assistant> It is a shop bill.") < out.index("\n  text in the picture:\n") < out.index("    Toor dal 1 kg\t2\t296.00")


def test_the_real_assistant_can_be_built_with_pictures(tmp_path, monkeypatch):
    from app.config import Settings
    from app.main import build_assistant
    from langgraph.checkpoint.memory import InMemorySaver
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", logs_dir=tmp_path / "logs", workspace_dir=tmp_path / "ws",
                        extra_roots=[])
    assert settings.picture_model == "gemma4:e2b-it-qat" and settings.pictures_dir == tmp_path / "data/pictures"
    assistant = build_assistant(settings)
    graph = assistant.graph(InMemorySaver())
    assert "picture" in graph.get_graph().nodes and assistant.pictures.folder == settings.pictures_dir
    assert picture_of(picture_message("x", "a.png")) == "a.png"


def test_the_page_and_the_server_agree_on_the_limits():
    import re

    from app.api.server import STATIC
    js, html = (STATIC / "app.js").read_text(), (STATIC / "index.html").read_text()
    assert int(re.search(r"PICTURE_LIMIT_MB = (\d+)", js).group(1)) * 2**20 == pictures.MAX_BYTES
    types = re.search(r"PICTURE_TYPES = \[(.*?)\]", js).group(1)
    assert 'accept="' + ",".join(re.findall(r'"(.*?)"', types)) + '"' in html


def test_notes_are_not_shown_to_a_model_or_saved():
    from app.graph.app_lines import without_app_notes
    from app.tools.pictures import HARD_TO_READ, LEFT_OUT
    assert without_app_notes(f"The total is 957.\n\n{LEFT_OUT}\n\n{HARD_TO_READ}") == "The total is 957."


def test_a_live_explanation_also_brings_the_text(tmp_path, capsys):
    from tests.test_picture_agent import COPIED, GARBLED
    kit = Kit(tmp_path, Eyes(COPIED), Reader(GARBLED))
    runner = TurnRunner(kit.graph, kit.stream)
    got = list(runner.send("t", "explain this", kit.store.add(png())))
    end = next(e for e in got if e["type"] == "reply_end")
    assert end["picture_text"] == COPIED and end["plain"] == "It is about eigenvalues. So λ = 4 and λ = 2." and [e for e in got if e["type"] == "part"] and not [e for e in got if e["type"] == "reply"]


def test_the_terminal_prints_the_text_after_a_live_explanation(tmp_path, capsys):
    from tests.test_picture_agent import COPIED, GARBLED
    kit = Kit(tmp_path, Eyes(COPIED), Reader(GARBLED))
    run_turn(kit.graph, {"messages": [picture_message("explain this", kit.store.add(png()))]},
             {"configurable": {"thread_id": "t"}}, False, live=kit.stream)
    out = capsys.readouterr().out
    assert out.count("It is about eigenvalues.") == 1 and "\n  text in the picture:\n    6x + 2y = 2λx\n" in out
