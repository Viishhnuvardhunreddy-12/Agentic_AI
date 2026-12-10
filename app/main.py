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
from langgraph.types import Command

from app.agents.file_agent import FileAgent, make_llm_tool_caller
from app.config import Settings, get_settings
from app.graph.nodes import make_llm_router
from app.graph.workflow import build_graph
from app.llm import OllamaUnavailable, check_ollama, make_chat_model
from app.memory.checkpointer import list_threads, sqlite_checkpointer
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.file_tools import FileTools

log = logging.getLogger("app")

HELP = """Commands:
  /new       start a new conversation
  /threads   list saved conversations
  /folders   show which folders the assistant may access
  /audit     show the last 10 file operations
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


def build_file_agent(settings: Settings) -> FileAgent:
    guard = PathGuard(settings.workspace_dir, settings.extra_roots)
    tools = FileTools(
        guard,
        AuditLog(settings.audit_log),
        max_entries=settings.max_listing_entries,
        max_operations=settings.max_plan_operations,
        max_hash_bytes=settings.max_hash_bytes,
    )
    caller = make_llm_tool_caller(make_chat_model(settings, temperature=0.0))
    return FileAgent(tools, caller, context_messages=settings.router_context_messages)


def pending_interrupts(graph, config: dict) -> list:
    snapshot = graph.get_state(config)
    return [i for task in (snapshot.tasks or ()) for i in task.interrupts]


def discard_typeahead() -> None:
    """Drop keystrokes typed or pasted before the prompt appeared (e.g. an extra Enter
    from a paste), so they can't answer the approval question by accident."""
    if not sys.stdin.isatty():
        return
    try:
        import termios

        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except (ImportError, OSError):
        pass


def ask_approval(payload: dict) -> bool:
    print("\n" + "-" * 60)
    print("APPROVAL NEEDED")
    print(payload.get("summary", ""))
    print("-" * 60)
    discard_typeahead()
    while True:
        try:
            answer = input("Approve these changes? Type y or n: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n(no answer: treated as No)")
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please type y (yes) or n (no).")  # empty Enter no longer counts as an answer


def run_turn(graph, payload, config: dict, debug: bool) -> None:
    """Invoke the graph and keep resolving approval pauses until the turn is finished."""
    result = graph.invoke(payload, config)
    while result.get("__interrupt__"):
        approved = ask_approval(result["__interrupt__"][0].value)
        result = graph.invoke(Command(resume={"approved": approved}), config)
    if debug and isinstance(payload, dict):
        print(f"  [route: {result.get('intent')} | {result.get('route_reason')}]")
    reply = result["messages"][-1]
    if isinstance(reply, AIMessage):
        print(f"assistant> {reply.content}")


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
    try:
        file_agent = build_file_agent(settings)
    except ValueError as exc:  # e.g. a dangerous root in .env
        print(f"❌ File access settings rejected: {exc}")
        return 1

    with sqlite_checkpointer(settings.checkpoint_db) as checkpointer:
        graph = build_graph(
            chat_model,
            router,
            checkpointer,
            file_agent=file_agent,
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

        # A plan may have been waiting for approval when the app last closed.
        pending = pending_interrupts(graph, config)
        if pending:
            print("\n  (a file plan from last time is still waiting for your answer)")
            try:
                run_turn(graph, Command(resume={"approved": ask_approval(pending[0].value)}), config, False)
            except Exception as exc:
                log.exception("Resuming pending plan failed")
                print(f"⚠️ Could not resume the pending plan: {exc}")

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
            if text == "/folders":
                for root in file_agent.guard.roots:
                    print(f"  {root.path}")
                print("  (hidden folders such as .ssh and .config are always blocked)")
                continue
            if text == "/audit":
                for e in file_agent.audit.tail(10) or [{"event": "(no file activity yet)"}]:
                    detail = e.get("tool") or e.get("op") or e.get("title") or ""
                    print(f"  {e.get('ts', '')} {e['event']:<14} {detail} {e.get('dst', '')}")
                continue

            try:
                run_turn(graph, {"messages": [HumanMessage(text)]}, config, args.debug)
            except Exception as exc:  # last-resort guard so the CLI never crashes
                log.exception("Graph run failed")
                print(f"⚠️ Something went wrong: {exc}")


if __name__ == "__main__":
    sys.exit(main())
