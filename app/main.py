"""Command-line chat for the local assistant (Stage 3).

Run from the project root with the venv active:
    python -m app.main                 # continue the most recent conversation
    python -m app.main --new           # start a new conversation
    python -m app.main --thread work   # use / continue a named conversation

Commands inside the chat:  /new  /threads  /help  /quit
"""

from __future__ import annotations

import argparse
import logging
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage

from app.config import Settings, get_settings
from app.graph.nodes import make_llm_router
from app.graph.workflow import build_graph
from app.llm import OllamaUnavailable, check_ollama, make_chat_model
from app.memory.checkpointer import list_threads, sqlite_checkpointer

log = logging.getLogger("app")

HELP = """Commands:
  /new       start a new conversation
  /threads   list saved conversations
  /help      show this help
  /quit      exit (conversation is saved)"""


def setup_logging(settings: Settings) -> None:
    settings.ensure_dirs()
    handler = logging.FileHandler(settings.logs_dir / "assistant.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    root.addHandler(handler)
    # keep HTTP client noise out of the log
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def new_thread_id() -> str:
    return f"chat-{uuid.uuid4().hex[:8]}"


def print_history(graph, config: dict) -> None:
    snapshot = graph.get_state(config)
    messages = snapshot.values.get("messages", []) if snapshot else []
    if not messages:
        return
    print(f"  (resuming: {len(messages)} earlier messages, last 4 shown)")
    for m in messages[-4:]:
        who = "you" if isinstance(m, HumanMessage) else "assistant"
        text = str(m.content).replace("\n", " ")
        print(f"  {who}: {text[:100]}{'…' if len(text) > 100 else ''}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local AI personal assistant (text chat)")
    ap.add_argument("--thread", help="conversation id to use or continue")
    ap.add_argument("--new", action="store_true", help="start a new conversation")
    ap.add_argument("--debug", action="store_true", help="show routing decisions")
    args = ap.parse_args(argv)

    settings = get_settings()
    setup_logging(settings)

    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(f"❌ {exc}")
        return 1

    chat_model = make_chat_model(settings)
    router = make_llm_router(make_chat_model(settings, temperature=settings.router_temperature))

    with sqlite_checkpointer(settings.checkpoint_db) as checkpointer:
        graph = build_graph(
            chat_model,
            router,
            checkpointer,
            max_history_messages=settings.max_history_messages,
            router_context_messages=settings.router_context_messages,
        )

        existing = list_threads(settings.checkpoint_db)
        if args.thread:
            thread_id = args.thread
        elif args.new or not existing:
            thread_id = new_thread_id()
        else:
            thread_id = existing[0]

        print(f"🤖 Local assistant · model {settings.model} · conversation '{thread_id}'")
        print("   Type /help for commands.\n")
        config = {"configurable": {"thread_id": thread_id}}
        print_history(graph, config)

        while True:
            try:
                text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n👋 Saved. Bye!")
                return 0
            if not text:
                continue
            if text in ("/quit", "/exit"):
                print("👋 Saved. Bye!")
                return 0
            if text == "/help":
                print(HELP)
                continue
            if text == "/new":
                thread_id = new_thread_id()
                config = {"configurable": {"thread_id": thread_id}}
                print(f"🆕 New conversation '{thread_id}'")
                continue
            if text == "/threads":
                for t in list_threads(settings.checkpoint_db) or ["(none yet)"]:
                    print(f"  {'*' if t == thread_id else ' '} {t}")
                continue

            try:
                result = graph.invoke({"messages": [HumanMessage(text)]}, config)
            except Exception as exc:  # last-resort guard so the CLI never crashes
                log.exception("Graph run failed")
                print(f"⚠️ Something went wrong: {exc}")
                continue

            if args.debug:
                print(f"  [route: {result.get('intent')} | {result.get('route_reason')}]")
            reply = result["messages"][-1]
            if isinstance(reply, AIMessage):
                print(f"assistant> {reply.content}")


if __name__ == "__main__":
    sys.exit(main())
