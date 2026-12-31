"""Web UI (Stage 8): security checks, a streamed chat turn, approvals, stop and activity.

FastAPI's TestClient runs the app in-process; fake models, no Ollama.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.api.server import STATIC, create_app
from app.api.turns import TurnRunner
from app.graph.live_reply import ReplyStream
from app.graph.routing import RouteDecision
from app.graph.state import AssistantState
from app.graph.workflow import build_graph
from app.security.audit import AuditLog

TOKEN = "test-token-123"
BASE = "http://127.0.0.1:8765"


def make_client(tmp_path: Path, graph=None, *, model=None, login: bool = True, documents=None):
    stream = ReplyStream()
    if graph is None:
        graph = build_graph(model or FakeListChatModel(responses=["Hello there. How are you today?"] * 5),
                            lambda _m: RouteDecision(reason="small talk", intent="chat"),
                            InMemorySaver(), reply_stream=stream)
    audit = AuditLog(tmp_path / "audit.jsonl")
    log_file = tmp_path / "assistant.log"
    runner = TurnRunner(graph, stream)
    app = create_app(graph, runner, token=TOKEN, port=8765, checkpoint_db=tmp_path / "none.sqlite",
                     audit=audit, info={"model": "fake", "folders": ["/ws"], "documents": "/ws/gen"},
                     log_file=log_file, new_thread_id=lambda: "chat-new1", documents=documents)
    client = TestClient(app, base_url=BASE)
    if login:
        assert client.get(f"/?token={TOKEN}", follow_redirects=False).status_code == 303
    return client, runner, audit, log_file


def events(response) -> list[dict]:
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.split("\n") if line.startswith("data: ")]


# ---------------------------------------------------------------- security
def test_nothing_works_without_the_printed_link(tmp_path):
    client, *_ = make_client(tmp_path, login=False)
    assert client.get("/").status_code == 401
    assert client.get("/api/threads").status_code == 401
    assert client.post("/api/threads/t1/messages", json={"text": "hi"}).status_code == 401
    assert client.get("/?token=wrong").status_code == 401


def test_the_link_sets_a_strict_cookie_and_the_page_has_a_strict_csp(tmp_path):
    client, *_ = make_client(tmp_path, login=False)
    r = client.get(f"/?token={TOKEN}", follow_redirects=False)
    cookie = r.headers["set-cookie"].lower()
    assert r.status_code == 303 and "httponly" in cookie and "samesite=strict" in cookie
    page = client.get("/")
    assert page.status_code == 200 and "<title>Local assistant</title>" in page.text
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "default-src 'none'" in csp and "unsafe-inline" not in csp
    assert page.headers["x-frame-options"] == "DENY"


def test_other_hosts_and_other_websites_are_refused(tmp_path):
    client, *_ = make_client(tmp_path)
    # a DNS-rebinding page reaches 127.0.0.1 under its own name
    assert client.get("/api/threads", headers={"host": "evil.example:8765"}).status_code == 400
    r = client.post("/api/threads/t1/messages", json={"text": "move my files"},
                    headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def test_inputs_are_checked(tmp_path):
    client, *_ = make_client(tmp_path)
    assert client.get("/api/threads/..%2Fetc").status_code in (400, 404)
    assert client.get("/api/threads/bad id!").status_code == 400
    assert client.post("/api/threads/t1/messages", json={"text": "x" * 5000}).status_code == 422
    assert client.get("/static/server.py").status_code == 404


def test_the_page_never_inserts_html():
    scripts = sorted(STATIC.glob("*.js"))
    assert {p.name for p in scripts} >= {"app.js", "render.js", "format.js"}
    js = "\n".join(p.read_text() for p in scripts)
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "eval(" not in js
    assert 'rel = "noopener noreferrer"' in js
    html = (STATIC / "index.html").read_text()
    assert "<script>" not in html and "http" not in html.replace('http-equiv', '')  # nothing from the internet


# ---------------------------------------------------------------- a chat turn
def test_chat_answer_streams_and_is_saved(tmp_path):
    client, *_ = make_client(tmp_path)
    got = events(client.post("/api/threads/t1/messages", json={"text": "hi"}))
    kinds = [e["type"] for e in got]
    assert kinds[0] == "route" and got[0]["intent"] == "chat"
    parts = [e["text"] for e in got if e["type"] == "part"]
    assert parts[0] == "Hello there. " and "".join(parts).strip() == "Hello there. How are you today?"
    assert "reply" not in kinds  # already sent piece by piece
    assert kinds[-1] == "done"
    thread = client.get("/api/threads/t1").json()
    assert [m["role"] for m in thread["messages"]] == ["user", "assistant"]
    assert thread["messages"][1]["text"] == "Hello there. How are you today?" and thread["pending"] is None
    assert client.post("/api/threads").json() == {"id": "chat-new1"}


def test_stop_ends_a_live_answer(tmp_path):
    holder: dict = {}

    class Stoppable(FakeListChatModel):
        def _stream(self, *a, **k):
            from langchain_core.messages import AIMessageChunk
            from langchain_core.outputs import ChatGenerationChunk

            for i, word in enumerate(["One. ", "Two. ", "Three. ", "Four."]):
                if i == 2:
                    holder["runner"].stop()  # the user presses Stop
                yield ChatGenerationChunk(message=AIMessageChunk(word))

    client, runner, *_ = make_client(tmp_path, model=Stoppable(responses=["x"]))
    holder["runner"] = runner
    got = events(client.post("/api/threads/t2/messages", json={"text": "count"}))
    assert "stopped" in [e["type"] for e in got] and got[-1]["type"] == "done"
    assert "Four." not in json.dumps(got)
    assert not runner.busy  # the next message can be sent


def test_one_turn_at_a_time(tmp_path):
    client, runner, *_ = make_client(tmp_path)
    runner._lock.acquire()
    try:
        r = client.post("/api/threads/t1/messages", json={"text": "hi"})
        assert r.status_code == 409 and "still working" in r.json()["detail"]
        assert client.get("/api/info").json()["busy"] is True
    finally:
        runner._lock.release()


# ---------------------------------------------------------------- approvals
def approval_graph():
    def plan(state):
        decision = interrupt({"type": "approval", "summary": "Move a.pdf to /reports"})
        return {"messages": [AIMessage("Moved a.pdf." if decision["approved"] else "Cancelled.")]}

    g = StateGraph(AssistantState)
    g.add_node("plan", plan)
    g.add_edge(START, "plan")
    g.add_edge("plan", END)
    return g.compile(checkpointer=InMemorySaver())


@pytest.mark.parametrize("approved, reply", [(True, "Moved a.pdf."), (False, "Cancelled.")])
def test_approval_waits_for_a_button_press(tmp_path, approved, reply):
    client, *_ = make_client(tmp_path, approval_graph())
    got = events(client.post("/api/threads/t3/messages", json={"text": "move a.pdf to /reports"}))
    assert {"type": "approval", "summary": "Move a.pdf to /reports"} in got
    assert client.get("/api/threads/t3").json()["pending"] == "Move a.pdf to /reports"
    # a new message can't slip past the waiting plan
    assert client.post("/api/threads/t3/messages", json={"text": "also this"}).status_code == 409
    got = events(client.post("/api/threads/t3/approval", json={"approved": approved}))
    assert {"type": "reply", "text": reply} in got
    assert client.get("/api/threads/t3").json()["pending"] is None
    assert client.post("/api/threads/t3/approval", json={"approved": True}).status_code == 409


# ---------------------------------------------------------------- activity
def test_activity_shows_audit_and_log(tmp_path):
    client, _runner, audit, log_file = make_client(tmp_path)
    audit.record("move", src="/ws/a.pdf", dst="/ws/reports/a.pdf")
    log_file.write_text("\n".join(f"line {i}" for i in range(300)) + "\n", encoding="utf-8")
    assert client.get("/api/audit").json()[-1]["event"] == "move"
    lines = client.get("/api/log?lines=5").json()["lines"]
    assert lines == ["line 295", "line 296", "line 297", "line 298", "line 299"]
    assert client.get("/api/info").json()["folders"] == ["/ws"]


def test_after_approval_earlier_replies_are_not_sent_again(tmp_path):
    # seen on the laptop: after Approve, the research answer and "Saved ..." appeared a second time
    def answer(state):
        return {"messages": [AIMessage("Research answer [1]."), AIMessage("Saved report.pdf.")]}

    def plan(state):
        decision = interrupt({"type": "approval", "summary": "Move report.pdf to /reports"})
        return {"messages": [AIMessage("Done: moved." if decision["approved"] else "Cancelled.")]}

    g = StateGraph(AssistantState)
    g.add_node("answer", answer)
    g.add_node("plan", plan)
    g.add_edge(START, "answer")
    g.add_edge("answer", "plan")
    g.add_edge("plan", END)
    client, *_ = make_client(tmp_path, g.compile(checkpointer=InMemorySaver()))
    first = events(client.post("/api/threads/t4/messages", json={"text": "research and save"}))
    assert [e["text"] for e in first if e["type"] == "reply"] == ["Research answer [1].", "Saved report.pdf."]
    second = events(client.post("/api/threads/t4/approval", json={"approved": True}))
    assert [e["text"] for e in second if e["type"] == "reply"] == ["Done: moved."]


# ---------------------------------------------------------------- delete a conversation (Dec 2026)
def saved_chats_client(tmp_path):
    from app.memory.checkpointer import sqlite_checkpointer

    manager = sqlite_checkpointer(tmp_path / "none.sqlite")  # the path make_client uses
    checkpointer = manager.__enter__()
    stream = ReplyStream()
    graph = build_graph(FakeListChatModel(responses=["Hello there."] * 9),
                        lambda _m: RouteDecision(reason="small talk", intent="chat"),
                        checkpointer, reply_stream=stream)
    client, runner, audit, _ = make_client(tmp_path, graph)
    return client, runner, audit, manager


def test_a_conversation_can_be_deleted(tmp_path):
    client, _runner, audit, manager = saved_chats_client(tmp_path)
    for tid in ("t1", "t2"):
        events(client.post(f"/api/threads/{tid}/messages", json={"text": f"hi from {tid}"}))
    assert client.delete("/api/threads/t1").json() == {"ok": True}
    assert [t["id"] for t in client.get("/api/threads").json()] == ["t2"]
    assert client.get("/api/threads/t1").json()["messages"] == []
    assert audit.tail(1)[0]["event"] == "chat_deleted"
    assert client.delete("/api/threads/t1").status_code == 404
    manager.__exit__(None, None, None)


def test_delete_is_protected_like_every_other_change(tmp_path):
    client, runner, _audit, manager = saved_chats_client(tmp_path)
    events(client.post("/api/threads/t1/messages", json={"text": "hi"}))
    assert client.delete("/api/threads/t1", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.delete("/api/threads/bad id!").status_code == 400
    runner._lock.acquire()  # a turn is running: it would write the conversation back
    try:
        assert client.delete("/api/threads/t1").status_code == 409
    finally:
        runner._lock.release()
    client.cookies.clear()
    assert client.delete("/api/threads/t1").status_code == 401
    manager.__exit__(None, None, None)


def test_the_page_confirms_a_delete_and_knows_the_same_words():
    import re

    from app.main import DELETE_CHAT_WORDS

    js = (STATIC / "app.js").read_text()
    listed = re.search(r"const DELETE_CHAT_WORDS = \[(.*?)\];", js, re.S).group(1)
    assert tuple(re.findall(r'"([^"]+)"', listed)) == DELETE_CHAT_WORDS
    html = (STATIC / "index.html").read_text()
    dialog = re.search(r"<dialog.*?</dialog>", html, re.S).group(0)
    assert "can't be undone" in dialog and 'method="dialog"' in dialog
    assert re.search(r'value="cancel"[^>]*autofocus', dialog)  # Enter by accident keeps the chat


# ---------------------------------------------------------------- the page's own files (Dec 2026)
def test_fonts_come_from_this_laptop(tmp_path):
    import re

    client, *_ = make_client(tmp_path)
    assert "font-src 'self'" in client.get("/").headers["content-security-policy"]
    css = (STATIC / "style.css").read_text()
    fonts = re.findall(r'url\("(/static/fonts/[^"]+)"\)', css)
    assert len(fonts) == 4 and "http" not in css  # Latin, Devanagari, Telugu, code
    for url in fonts:
        r = client.get(url)
        assert r.status_code == 200 and r.headers["content-type"] == "font/woff2"
        assert "immutable" in r.headers["cache-control"]  # loaded once, not on every page load
    assert (STATIC / "fonts" / "OFL.txt").exists()  # the licence travels with the fonts


def test_only_the_page_files_are_served(tmp_path):
    client, *_ = make_client(tmp_path)
    for name in ("app.js", "format.js", "render.js", "bloom.js", "theme.js", "style.css", "icon.svg", "bloom.svg", "fonts/jetbrains-mono.woff2"):
        assert client.get(f"/static/{name}").status_code == 200, name
    for name in ("index.html", "fonts/OFL.txt", "fonts/OFL-JetBrainsMono.txt", "../server.py", "..%2Fserver.py", "fonts/../../server.py"):
        assert client.get(f"/static/{name}").status_code == 404, name


def test_every_file_the_page_names_exists():
    import re

    page = "".join((STATIC / n).read_text() for n in ("index.html", "style.css", "app.js", "render.js"))
    formulas = (STATIC / "katex/katex.min.css").read_text()
    for font in re.findall(r"url\(([^)]+)\)", formulas):  # only files from this laptop
        assert font.endswith(".woff2") and (STATIC / "katex" / font).is_file(), font
    for name in set(re.findall(r'"/static/([^"]+)"', page)) | set(re.findall(r'from "\./([^"]+)"', page)):
        assert (STATIC / name).is_file(), name


# ---------------------------------------------------------------- documents (Dec 2026)
@pytest.fixture
def library(tmp_path):
    from app.security.permissions import PathGuard
    from app.tools.document_tools import DocumentTools

    ws = tmp_path / "ws"
    ws.mkdir()
    tools = DocumentTools(PathGuard(ws, []), AuditLog(tmp_path / "tools.jsonl"), ws / "generated_documents")
    tools.write_markdown_doc("pdf", "# Solar\n\nText.", filename="Solar panels (2026)")
    tools.write_markdown_doc("md", "# Notes <script>alert(1)</script>", filename="Notes")
    tools.write_markdown_doc("docx", "Dear Ravi,", filename="Letter")
    return tools


def test_the_documents_list(tmp_path, library):
    client, *_ = make_client(tmp_path, documents=library)
    docs = client.get("/api/documents").json()
    assert {(d["type"], d["path"].split("/")[0]) for d in docs} == {("pdf", "pdfs"), ("md", "mds"),
                                                                   ("docx", "docs")}
    one = next(d for d in docs if d["type"] == "pdf")
    assert one["name"].endswith(".pdf") and one["size"].endswith("B") and one["modified"][:2] == "20"
    assert make_client(tmp_path)[0].get("/api/documents").json() == []


def test_a_document_opens_in_the_browser(tmp_path, library):
    from urllib.parse import quote

    client, _runner, audit, _ = make_client(tmp_path, documents=library)
    docs = {d["type"]: d["path"] for d in client.get("/api/documents").json()}
    pdf = client.get("/api/documents/" + quote(docs["pdf"]))
    assert pdf.content[:5] == b"%PDF-" and pdf.headers["content-type"] == "application/pdf"
    assert pdf.headers["content-disposition"].startswith("inline")
    assert audit.tail(1)[0]["event"] == "doc_opened"
    note = client.get("/api/documents/" + quote(docs["md"]))  # shown as text, never run as a page
    assert note.headers["content-type"] == "text/plain; charset=utf-8" and "<script>" in note.text
    assert note.headers["x-content-type-options"] == "nosniff"
    word = client.get("/api/documents/" + quote(docs["docx"]))  # a browser can't show Word files
    assert word.headers["content-disposition"].startswith("attachment")


def test_only_the_assistants_documents_can_be_opened(tmp_path, library):
    client, *_ = make_client(tmp_path, documents=library)
    (tmp_path / "secret.txt").write_text("secret")
    (library.output_dir / "texts" / "link.txt").symlink_to(tmp_path / "secret.txt")
    for path in ("../../secret.txt", "..%2F..%2Fsecret.txt", "texts/link.txt", ".sources/mds/notes.md.md",
                 "/etc/passwd", "%2Fetc%2Fpasswd", "pdfs", "pdfs/none.pdf"):
        r = client.get(f"/api/documents/{path}")
        assert r.status_code == 404, path
    client.cookies.clear()
    assert client.get("/api/documents").status_code == 401


def test_conversations_have_a_date_for_the_list(tmp_path):
    from datetime import datetime

    client, _runner, _audit, manager = saved_chats_client(tmp_path)
    events(client.post("/api/threads/t1/messages", json={"text": "hi"}))
    chat = client.get("/api/threads").json()[0]
    assert chat["title"] == "hi" and chat["messages"] == 2
    assert abs(datetime.now().astimezone() - datetime.fromisoformat(chat["updated"])).seconds < 60
    manager.__exit__(None, None, None)


def test_the_greeting_knows_the_saved_name(tmp_path):
    from app.api.server import first_name

    client, *_ = make_client(tmp_path)
    assert client.get("/api/info").json()["name"] == ""  # nothing saved
    assert first_name([("manager", "Sujeeth"), ("Name", "Viishhnu Vardhan")]) == "Viishhnu"
    assert first_name([("full name", "Priya Rao")]) == "Priya" and first_name([("manager", "Ravi")]) == ""


def test_the_theme_is_known_before_the_page_is_drawn():
    """Its own small script in the head: the page must not flash in the other colours, and inline script is forbidden."""
    html = (STATIC / "index.html").read_text()
    head = html[:html.index("</head>")]
    assert '<script src="/static/theme.js"></script>' in head and head.index("theme.js") < head.index("style.css")


def test_the_page_and_katex_share_no_style_names():
    """Seen on 30 Dec 2026: the page's ".text" (a grid) also hit KaTeX's span for \\text{max}; "=" stood on top of the digits."""
    import re

    def names(css: str) -> set[str]:
        return set(re.findall(r"\.([a-zA-Z][\w-]*)", re.sub(r"/\*.*?\*/|url\([^)]*\)", "", css, flags=re.S)))

    own, katex = names((STATIC / "style.css").read_text()), names((STATIC / "katex/katex.min.css").read_text())
    assert own & (katex | {"text"}) <= {"katex", "katex-display"}  # "text" is only in KaTeX's script
