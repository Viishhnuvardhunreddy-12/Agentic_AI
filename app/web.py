"""Start the local web UI (Stage 8).

    python -m app.web             open the printed link in your browser
    python -m app.web --open      ...and open it for you
    python -m app.web --debug     also save the app's details in logs/assistant.log

Listens on 127.0.0.1 only. Stop it with Ctrl+C. The terminal chat (python -m app.main) uses the
same conversations; don't use both on the same conversation at the same time.
"""

from __future__ import annotations

import argparse
import logging
import os
import secrets
import sys
import webbrowser

from app.config import get_settings
from app.graph.live_reply import ReplyStream
from app.llm import OllamaUnavailable, check_ollama
from app.main import build_assistant, new_thread_id, setup_logging
from app.memory.checkpointer import sqlite_checkpointer
from app.security.permissions import PermissionDenied

log = logging.getLogger("app")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local AI assistant: web UI on this laptop only")
    ap.add_argument("--port", type=int, help="port (default ASSISTANT_WEB_PORT, 8765)")
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    ap.add_argument("--debug", action="store_true", help="save the app's details in logs/assistant.log")
    args = ap.parse_args(argv)

    try:
        import uvicorn

        from app.api.server import create_app
        from app.api.turns import TurnRunner
    except ImportError:
        print("❌ The web UI packages are missing. Run: pip install -r requirements.txt")
        return 1

    settings = get_settings()
    try:
        setup_logging(settings, args.debug)
    except PermissionError as exc:  # e.g. logs/ made by root (sudo) or by a container
        print(f"❌ I can't write {exc.filename}. Give the project's data and logs folders back to "
              "your user:\n   sudo chown -R \"$USER:$USER\" data logs")
        return 1
    port = args.port or settings.web_port
    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(f"❌ {exc}")
        return 1
    try:
        assistant = build_assistant(settings)
    except (ValueError, PermissionDenied) as exc:
        print(f"❌ File access settings rejected: {exc}")
        return 1

    token = secrets.token_urlsafe(24)
    reply_stream = ReplyStream()
    with sqlite_checkpointer(settings.checkpoint_db) as checkpointer:
        graph = assistant.graph(checkpointer, reply_stream)
        info = {
            "model": settings.model,
            "folders": [assistant.guard.display(root.path) for root in assistant.guard.roots],
            "documents": assistant.guard.display(assistant.document_agent.tools.output_dir),
        }
        app = create_app(graph, TurnRunner(graph, reply_stream), token=token, port=port,
                         checkpoint_db=settings.checkpoint_db, audit=assistant.audit, info=info,
                         log_file=settings.logs_dir / "assistant.log", new_thread_id=new_thread_id,
                         documents=assistant.document_agent.tools, pictures=assistant.pictures, facts=assistant.memory.all)
        url = f"http://127.0.0.1:{port}/?token={token}"
        print(f"🌐 Local assistant · model {settings.model}")
        print(f"   Open this link in your browser (only on this laptop):\n   {url}")
        print("   Stop: sudo docker compose -f deploy/compose.yaml down" if os.environ.get("RUNNING_IN_DOCKER")
              else "   Stop with Ctrl+C.")
        if args.open:
            webbrowser.open(url)
        # 127.0.0.1 only: the page is never reachable from another computer
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    print("👋 Stopped. Conversations are saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
