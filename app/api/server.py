"""Local web UI (Stage 8): chat, approvals, history and logs in the browser.

    python -m app.web          then open the link it prints (it contains a one-time token)

Security (the page can change the assistant's documents, so it is treated like the terminal):
- listens on 127.0.0.1 only; another computer on the network cannot reach it;
- a random token per start: the printed link sets it as an HttpOnly, SameSite=Strict cookie,
  and every /api call needs it (other programs or users on the laptop can't drive it);
- the Host header must be 127.0.0.1/localhost (blocks DNS-rebinding pages) and a POST must
  come from this page's own origin (blocks other websites, together with SameSite);
- Content-Security-Policy allows only this page's own script and style: no inline script, no
  outside fonts or scripts (nothing is loaded from the internet; "blob:" is a picture the user has
  just chosen, shown before it is sent). Replies are inserted as text,
  never as HTML, so a web page quoted in an answer can't run code here;
- approvals are explicit button presses; the graph's own checks and approval rules apply as in
  the terminal (nothing here bypasses them).
"""

from __future__ import annotations

import base64
import binascii
import hmac
import logging
from collections import deque
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, PlainTextResponse,
                               RedirectResponse, StreamingResponse)
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from app.api.turns import Busy, TurnRunner, picture_fields, plain_fields, sse
from app.memory.conversations import delete_conversation, load_conversations
from app.tools.document_tools import DocumentTools, human_size
from app.tools.pictures import MAX_BYTES, PictureError, PictureStore

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
COOKIE = "assistant_token"
MAX_MESSAGE_CHARS = 4000
SECURITY_HEADERS = {
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self'; "
                                "font-src 'self'; img-src 'self' blob:; connect-src 'self'; base-uri 'none'; "
                                "form-action 'none'; frame-ancestors 'none'"),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
# The files the page may ask for, found once at start: a name from the browser is only looked up.
PAGE_FILES = {p.relative_to(STATIC).as_posix(): p for p in STATIC.rglob("*")
              if p.suffix in (".js", ".css", ".svg", ".woff2")}
# How a document opens in the browser. Text is never served as a page (nosniff + text/plain), so
# a document that quotes HTML can't run it; Word and Excel files are downloaded.
SHOWN_IN_BROWSER = {".pdf": "application/pdf", ".md": "text/plain", ".txt": "text/plain"}
LOCKED_PAGE = """<!doctype html><meta charset="utf-8"><title>Local assistant</title>
<p style="font-family:sans-serif">Open the link the assistant printed in the terminal
(it ends with <code>?token=...</code>).</p>"""


def first_name(facts: Iterable[tuple[str, str]]) -> str:
    """What to call the user in the greeting: the first word of the name they asked to remember, "" without one."""
    saved = {label.lower(): value for label, value in facts}
    return (saved.get("name") or saved.get("full name") or "").split(" ")[0][:40]


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    picture: str = Field("", max_length=MAX_BYTES * 4 // 3 + 1000)  # a file in base64; checked by PictureStore


class Approval(BaseModel):
    approved: bool


def create_app(graph: Any, runner: TurnRunner, *, token: str, port: int, checkpoint_db: Path,
               audit: Any, info: dict[str, Any], log_file: Path,
               new_thread_id: Callable[[], str], documents: DocumentTools | None = None,
               pictures: PictureStore | None = None,
               facts: Callable[[], Iterable[Any]] = tuple) -> FastAPI:
    app = FastAPI(title="Local assistant", docs_url=None, redoc_url=None, openapi_url=None)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{h}" for h in hosts}

    def authorised(request: Request) -> bool:
        return hmac.compare_digest(request.cookies.get(COOKIE, ""), token)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.headers.get("host", "") not in hosts:
            return JSONResponse({"detail": "Wrong host."}, status_code=400)
        if request.method not in ("GET", "HEAD"):
            origin = request.headers.get("origin")
            if origin is not None and origin not in origins:
                return JSONResponse({"detail": "Requests from other websites are refused."}, status_code=403)
        if request.url.path.startswith("/api/") and not authorised(request):
            return JSONResponse({"detail": "Open the link printed in the terminal."}, status_code=401)
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        return response

    # ------------------------------------------------------------------ page and files
    @app.get("/")
    def index(request: Request):
        given = request.query_params.get("token")
        if given is not None:  # the printed link: remember the token, then drop it from the URL
            if not hmac.compare_digest(given, token):
                return HTMLResponse(LOCKED_PAGE, status_code=401)
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/")
            return response
        if not authorised(request):
            return HTMLResponse(LOCKED_PAGE, status_code=401)
        return FileResponse(STATIC / "index.html")

    @app.get("/static/{name:path}")
    def static(name: str):
        file = PAGE_FILES.get(name)
        if file is None:
            raise HTTPException(404)
        keep = {"Cache-Control": "private, max-age=31536000, immutable"} if file.suffix == ".woff2" else None
        return FileResponse(file, headers=keep)

    # ------------------------------------------------------------------ conversations
    def messages_of(thread_id: str) -> list[dict[str, str]]:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        msgs = snapshot.values.get("messages", []) if snapshot else []
        out = []
        for m in msgs:
            if isinstance(m, HumanMessage):  # the text of a picture is shown with the answer
                shown = {k: v for k, v in picture_fields(m).items() if k == "picture"}
                out.append({"role": "user", "text": str(m.content), **shown})
            elif isinstance(m, AIMessage):
                out.append({"role": "assistant", "text": str(m.content), **plain_fields(str(m.content)), **picture_fields(m)})
        return out

    def pending_of(thread_id: str) -> str | None:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        for task in (snapshot.tasks or ()) if snapshot else ():
            for interrupt in task.interrupts:
                return str(interrupt.value.get("summary", ""))
        return None

    @app.get("/api/info")
    def get_info():
        return {**info, "busy": runner.busy, "name": first_name((f.label, f.value) for f in facts())}

    @app.get("/api/threads")
    def threads():
        return [{"id": c.id, "title": c.title, "messages": len(c.messages), "updated": c.updated.isoformat()}
                for c in load_conversations(checkpoint_db, limit=100)]

    @app.post("/api/threads")
    def new_thread():
        return {"id": new_thread_id()}

    def check_id(thread_id: str) -> str:
        if not (0 < len(thread_id) <= 64) or not all(c.isalnum() or c in "-_" for c in thread_id):
            raise HTTPException(400, "Bad conversation name.")
        return thread_id

    @app.get("/api/threads/{thread_id}")
    def thread(thread_id: str):
        check_id(thread_id)
        return {"id": thread_id, "messages": messages_of(thread_id), "pending": pending_of(thread_id)}

    @app.delete("/api/threads/{thread_id}")
    def delete_thread(thread_id: str):  # the page asks for confirmation first
        check_id(thread_id)
        try:
            with runner.idle():
                deleted = delete_conversation(graph.checkpointer, thread_id, pictures)
        except Busy as exc:
            raise HTTPException(409, str(exc)) from exc
        if not deleted:
            raise HTTPException(404, "That conversation no longer exists.")
        audit.record("chat_deleted", thread_id=thread_id)
        return {"ok": True}

    def stream(start: Callable[[], Any]) -> StreamingResponse:
        try:
            events = start()
        except Busy as exc:
            raise HTTPException(409, str(exc)) from exc
        return StreamingResponse(sse(events), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    @app.post("/api/threads/{thread_id}/messages")
    def send(thread_id: str, body: Message):
        check_id(thread_id)
        if pending_of(thread_id) is not None:
            raise HTTPException(409, "A plan is waiting for your approval first.")
        if not body.picture:
            return stream(lambda: runner.send(thread_id, body.text.strip()))
        if pictures is None:
            raise HTTPException(400, "Pictures are not available.")
        try:
            name = pictures.add(base64.b64decode(body.picture, validate=True))
        except binascii.Error as exc:
            raise HTTPException(400, "That picture didn't arrive complete. Please attach it again.") from exc
        except PictureError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            return stream(lambda: runner.send(thread_id, body.text.strip(), name))
        except HTTPException:  # busy: the page keeps the picture and can send it again
            pictures.remove([name])
            raise

    @app.post("/api/threads/{thread_id}/approval")
    def approve(thread_id: str, body: Approval):
        check_id(thread_id)
        if pending_of(thread_id) is None:
            raise HTTPException(409, "Nothing is waiting for approval.")
        return stream(lambda: runner.answer_approval(thread_id, body.approved))

    @app.post("/api/stop")
    def stop():
        runner.stop()
        return {"ok": True}

    # ------------------------------------------------------------------ documents
    def own_documents() -> dict[str, Path]:
        """The assistant's documents by their place in its folder: "pdfs/report.pdf". A request
        is looked up here; no path from the browser is ever joined to a folder."""
        if documents is None:
            return {}
        root = documents.output_dir
        return {p.relative_to(root).as_posix(): p for p in documents.own_documents()
                if p.resolve().is_relative_to(root)}

    @app.get("/api/documents")
    def list_documents():
        out = []
        for name, path in own_documents().items():
            stat = path.stat()
            out.append({"path": name, "name": path.name, "type": path.suffix.lower().lstrip("."),
                        "size": human_size(stat.st_size),
                        "modified": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat()})
        return out

    @app.get("/api/documents/{name:path}")
    def open_document(name: str):
        path = own_documents().get(name)
        if path is None:
            return PlainTextResponse("That document is no longer in the assistant's folder.", status_code=404)
        audit.record("doc_opened", path=name)
        shown = SHOWN_IN_BROWSER.get(path.suffix.lower())
        # the page's own policy would also bind the browser's PDF viewer
        policy = {"Content-Security-Policy": "frame-ancestors 'none'"} if shown == "application/pdf" else None
        return FileResponse(path, media_type=shown, filename=path.name, headers=policy,
                            content_disposition_type="inline" if shown else "attachment")

    @app.get("/api/pictures/{name}")
    def show_picture(name: str):
        path = pictures.path(name) if pictures is not None else None
        if path is None:
            raise HTTPException(404)
        return FileResponse(path, media_type="image/png" if path.suffix == ".png" else "image/jpeg")

    # ------------------------------------------------------------------ activity
    @app.get("/api/audit")
    def audit_tail(limit: int = 50):
        return audit.tail(max(1, min(limit, 500)))

    @app.get("/api/log")
    def log_tail(lines: int = 100):
        if not log_file.exists():
            return {"lines": []}
        with log_file.open(encoding="utf-8", errors="replace") as f:  # the end, not the whole file
            last = deque(f, maxlen=max(1, min(lines, 1000)))
        return {"lines": [line.rstrip("\n") for line in last]}

    return app
