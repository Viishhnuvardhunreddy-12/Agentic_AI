"""Command-line chat for the local assistant (Stage 3).

Run from the project root with the venv active:
    python -m app.main                 # continue the most recent conversation
    python -m app.main --new           # start a new conversation
    python -m app.main --thread work   # use / continue a named conversation

Commands inside the chat:  /new  /threads  /open  /delete  /memory  /help  /quit
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from app.agents.clock_agent import ClockAgent
from app.agents.document_agent import (
    DocumentAgent,
    make_llm_parser,
    make_llm_sheet_editor,
    make_llm_table_writer,
    make_llm_text_writer,
)
from app.agents.memory_agent import MemoryAgent
from app.agents.multi_step_agent import MultiStepAgent
from app.agents.picture_agent import PictureAgent
from app.agents.research_agent import ResearchAgent, make_llm_answerer, make_llm_query_maker
from app.config import Settings, get_settings
from app.graph.focus import make_calculation, make_judge, make_need_judge
from app.graph.live_reply import ReplyStream
from app.graph.nodes import make_llm_router
from app.graph.telugu import SecondModel, by_language
from app.graph.workflow import build_graph
from app.llm import OllamaUnavailable, check_ollama, installed_models, loaded_models, make_chat_model
from app.memory.checkpointer import list_threads, sqlite_checkpointer
from app.memory.conversations import Conversation, delete_conversation, load_conversations
from app.memory.memory_store import MemoryStore
from app.security.audit import AuditLog
from app.security.permissions import PathGuard, PermissionDenied
from app.tools.document_tools import TYPE_FOLDERS, DocumentTools
from app.tools.ocr import TextReader
from app.tools.picture_code import keeps_counting
from app.tools.pictures import PictureStore, text_of
from app.tools.plain_math import plain_math
from app.terminal_text import TerminalText
from app.timing import describe_steps, take_steps
from app.tools.web_tools import SafeFetcher, SearxClient

log = logging.getLogger("app")

MAX_LISTED = 20  # conversations shown by /threads

# Typed instead of /new (seen on the laptop: "clear" in the web page went to the model). The
# web page (app/api/static/app.js) has the same list; a test keeps the two equal.
NEW_CONVERSATION_WORDS = (
    "/new", "/clear", "clear", "clear chat", "clear the chat", "clear conversation", "new chat",
    "new conversation", "start over", "start again", "reset", "reset chat", "chat clear karo",
    "clear karo",
)


def is_new_conversation_command(text: str) -> bool:
    """True when the whole message asks for a fresh conversation ("clear", "new chat")."""
    return text.strip().lower().rstrip(".!") in NEW_CONVERSATION_WORDS


# Typed instead of /delete; always confirmed first. Same list in app.js (a test keeps them equal).
DELETE_CHAT_WORDS = (
    "/delete", "delete chat", "delete this chat", "delete the chat", "delete conversation",
    "delete this conversation", "delete the conversation", "remove this chat",
    "remove this conversation", "chat delete karo",
)


def delete_command(text: str) -> str | None:
    """"/delete 2" -> "2", "/delete" or "delete this chat" -> "" (this conversation), else None."""
    text = text.strip()
    if text.lower().rstrip(".!") in DELETE_CHAT_WORDS:
        return ""
    return text[len("/delete "):].strip() if text.lower().startswith("/delete ") else None


HELP = """Commands:
  /new       start a new conversation (also: clear, /clear, new chat, start over)
  /threads   list saved conversations, newest first
  /open      go back to one: /open 2 (its number in /threads) or /open chat-1a2b3c4d
  /delete    delete this conversation, or another one: /delete 2 (asks y/n first)
  /memory    what you asked me to remember. Say "remember that my manager is Ravi" to add a
             fact, "forget my manager" to remove it, "what did we discuss about X?" to search
             old conversations
  Pictures   ask about one in Downloads or Documents by its name: "what is the total in
             Downloads/bill.jpg?" (on the web page you can also attach or paste one)
  /folders   show where new documents go and which folders it may read
  /audit     show the last 10 document and research events
  /voice     talk instead of typing: press Enter on an empty line to speak (/voice off to stop);
             the recording stops by itself when you pause
  /handsfree after each answer it listens again by itself, no Enter needed (/handsfree off);
             it pauses after a while without speech. Approvals are always typed.
  /lang      speech language: /lang auto (default), /lang en, /lang te, /lang hi
  Ctrl+C     while recording: cancel it; while it answers or speaks: stop that answer
  /help      show this help
  /quit      exit (conversation is saved)"""


def setup_logging(settings: Settings, debug: bool = False) -> None:
    settings.ensure_dirs()
    handler = logging.FileHandler(settings.logs_dir / "assistant.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    root.addHandler(handler)
    # keep HTTP client noise out of the log
    for noisy in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if debug:  # the app's own details (e.g. the web text research gave the model), not libraries'
        logging.getLogger("app").setLevel(logging.DEBUG)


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


def chat_lines(chats: list[Conversation], current: str) -> list[str]:
    """/threads: "  1. * write an email (15 Dec 2026, 2 messages) [chat-1a2b3c4d]"."""
    return [f"  {k:>2}. {'*' if c.id == current else ' '} {c.title} "
            f"({c.updated.day} {c.updated:%b %Y}, {len(c.messages)} messages) [{c.id}]"
            for k, c in enumerate(chats, 1)]


def pick_chat(which: str, chats: list[Conversation]) -> Conversation | None:
    """The conversation meant by its number in the list or by its name."""
    if which.isdecimal() and 1 <= int(which) <= len(chats):
        return chats[int(which) - 1]
    return next((c for c in chats if c.id == which), None)


def make_telugu_model(settings: Settings) -> SecondModel:
    return SecondModel(settings.telugu_model, lambda: installed_models(settings),
                       lambda **kw: make_chat_model(settings, **kw))


def build_document_agent(settings: Settings, guard: PathGuard, audit: AuditLog,
                         memory: MemoryStore | None = None, telugu: SecondModel | None = None) -> DocumentAgent:
    tools = DocumentTools(
        guard,
        audit,
        settings.documents_dir,
        max_read_chars=settings.doc_max_read_chars,
        max_pdf_pages=settings.doc_max_pdf_pages,
        max_file_bytes=settings.doc_max_file_mb * 2**20,
        max_table_rows=settings.doc_max_table_rows,
    )
    exact = make_chat_model(settings, temperature=0.0, max_tokens=settings.doc_parse_max_tokens)
    writer = make_chat_model(settings, max_tokens=settings.doc_max_output_tokens)
    telugu = telugu or make_telugu_model(settings)

    def in_telugu(messages):  # made when needed: most sessions never use it
        return make_llm_text_writer(telugu.model(max_tokens=settings.doc_max_output_tokens))(messages)

    return DocumentAgent(
        tools,
        parser=make_llm_parser(exact),
        text_writer=by_language(make_llm_text_writer(writer), in_telugu, telugu),
        table_writer=make_llm_table_writer(writer),
        answerer=by_language(make_llm_text_writer(make_chat_model(
            settings, temperature=0.1, max_tokens=settings.doc_max_output_tokens)), in_telugu, telugu),
        telugu=telugu,
        # spreadsheet edits: a list of operations as strict JSON, checked by code
        sheet_editor=make_llm_sheet_editor(make_chat_model(settings, temperature=0.0,
                                                           max_tokens=settings.doc_max_output_tokens)),
        facts=memory.prompt if memory is not None else None,
        fill=memory.fill if memory is not None else None,
    )


def build_research_agent(settings: Settings, audit: AuditLog, memory: MemoryStore | None = None,
                         telugu: SecondModel | None = None) -> ResearchAgent:
    telugu = telugu or make_telugu_model(settings)

    def in_telugu(messages):
        return make_llm_answerer(telugu.model(max_tokens=settings.doc_max_output_tokens))(messages)

    fetcher = SafeFetcher(timeout_s=settings.research_fetch_timeout_s,
                          max_bytes=settings.research_max_page_mb * 2**20,
                          respect_robots=settings.research_respect_robots)
    return ResearchAgent(
        SearxClient(settings.searxng_url),
        fetcher,
        audit,
        query_maker=make_llm_query_maker(make_chat_model(settings, temperature=0.0, max_tokens=60)),
        answerer=by_language(make_llm_answerer(make_chat_model(
            settings, temperature=0.1, max_tokens=settings.doc_max_output_tokens)), in_telugu, telugu),
        max_sources=settings.research_max_sources,
        chars_per_source=settings.research_chars_per_source,
        context_messages=settings.router_context_messages,
        memory=memory,  # only to keep saved facts out of the search queries
    )


def loaded_model(settings: Settings, max_tokens: int = 20):
    """The model for a short question with one word as the answer: whichever is in memory, because a switch takes seconds."""
    try:
        name = settings.picture_model if settings.picture_model in loaded_models(settings) else None
    except OSError:
        name = None
    return make_chat_model(settings, model=name, temperature=0.0, max_tokens=max_tokens)


def build_picture_agent(settings: Settings, guard: PathGuard, audit: AuditLog, store: PictureStore) -> PictureAgent:
    eyes = SecondModel(settings.picture_model, lambda: installed_models(settings),
                       lambda **kw: make_chat_model(settings, temperature=0.1, **kw))
    limit = settings.picture_max_tokens

    def look(messages):  # made when needed: most sessions never use it
        return make_llm_text_writer(eyes.model(max_tokens=limit), keeps_counting)(messages)

    return PictureAgent(store, audit, guard, TextReader(), eyes, look=look, from_text=make_llm_text_writer(
        make_chat_model(settings, temperature=0.1, max_tokens=limit)),
        teacher=make_chat_model(settings, temperature=0.1, max_tokens=settings.chat_writing_max_tokens),
        judge=make_judge(lambda: loaded_model(settings)))


@dataclass
class Assistant:
    """Everything a front end (the terminal chat, the web UI) needs to build the graph."""

    settings: Settings
    audit: AuditLog
    guard: PathGuard
    document_agent: DocumentAgent
    research_agent: ResearchAgent
    chat_model: Any
    router: Any
    memory: MemoryStore
    telugu: SecondModel
    picture_agent: PictureAgent

    @property
    def pictures(self) -> PictureStore:
        return self.picture_agent.store

    def graph(self, checkpointer, reply_stream: ReplyStream | None = None):
        s = self.settings
        progress = reply_stream.progress if reply_stream is not None else None
        self.research_agent.progress = progress  # "Searching the web for ...", "Reading 4 pages"
        self.document_agent.progress = progress  # "Writing the PDF document"
        self.picture_agent.progress = progress  # "Reading the text in the picture"
        self.picture_agent.emit = reply_stream.emit if reply_stream is not None else None
        return build_graph(
            self.chat_model,
            self.router,
            checkpointer,
            document_agent=self.document_agent,
            research_agent=self.research_agent,
            multi_step_agent=MultiStepAgent(self.research_agent, self.document_agent, self.audit),
            clock_agent=ClockAgent(self.audit),
            memory_agent=MemoryAgent(self.memory, self.audit, s.checkpoint_db),
            picture_agent=self.picture_agent,
            max_history_messages=s.max_history_messages,
            router_context_messages=s.router_context_messages,
            reply_stream=reply_stream,
            chat_writing_max_tokens=s.chat_writing_max_tokens,
            # what is left of the context next to the system prompt (about 2,000) and the answer
            history_tokens=max(1000, s.num_ctx - s.chat_writing_max_tokens - 2000),
            telugu=self.telugu,
            need_judge=make_need_judge(lambda: loaded_model(s)),
            work_out=make_calculation(lambda: loaded_model(s, max_tokens=150)),
        )


def build_assistant(settings: Settings) -> Assistant:
    """Models, tools and agents. Raises ValueError/PermissionDenied for unsafe folder settings."""
    chat_model = make_chat_model(settings, max_tokens=settings.chat_max_tokens)
    router = make_llm_router(make_chat_model(settings, temperature=settings.router_temperature,
                                             max_tokens=settings.router_max_tokens))
    guard = PathGuard(settings.workspace_dir, settings.extra_roots)
    audit = AuditLog(settings.audit_log)
    memory = MemoryStore(settings.memory_db, max_chars=settings.memory_max_chars)
    telugu = make_telugu_model(settings)
    document_agent = build_document_agent(settings, guard, audit, memory, telugu)
    research_agent = build_research_agent(settings, audit, memory, telugu)
    picture_agent = build_picture_agent(settings, guard, audit, PictureStore(settings.pictures_dir))
    return Assistant(settings, audit, guard, document_agent, research_agent, chat_model, router, memory, telugu,
                     picture_agent)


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
    return ask_yes_no("Approve these changes? Type y or n: ")


def ask_yes_no(question: str) -> bool:
    discard_typeahead()
    while True:
        try:
            answer = input(question).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n(no answer: treated as No)")
            return False
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please type y (yes) or n (no).")  # empty Enter no longer counts as an answer


def run_graph(graph, payload, config: dict,
              on_route: Callable[[str, str], None] | None = None,
              on_state: Callable[[dict], None] | None = None) -> dict:
    """What graph.invoke returns, but streamed: `on_route(intent, reason)` is called as soon as
    the route is decided, `on_state(state)` after every step (so a reply can be shown before
    the next step starts), and a live chat answer reaches its listener while it is written.
    A single node runs in the caller's thread (no "custom"/"messages" modes), so Ctrl+C stops it."""
    latest: dict = {}
    interrupts: list = []
    for mode, data in graph.stream(payload, config, stream_mode=["updates", "values"]):
        if mode == "values":
            latest = data
            if on_state is not None:
                on_state(data)
        elif isinstance(data, dict):
            interrupts.extend(data.get("__interrupt__", ()))
            route = data.get("supervisor")
            if on_route and isinstance(route, dict) and "intent" in route:
                on_route(route["intent"], route.get("route_reason") or "")
    return {**latest, "__interrupt__": interrupts} if interrupts else latest


def new_reply_messages(result: dict) -> list[AIMessage]:
    """The assistant messages after the user's last message (a multi-step turn adds several:
    the research answer, then "Saved ...")."""
    msgs = result.get("messages", [])
    last_user = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=-1)
    return [m for m in msgs[last_user + 1:] if isinstance(m, AIMessage)]


def new_replies(result: dict) -> list[str]:
    return [str(m.content) for m in new_reply_messages(result)]


def print_route(intent: str, reason: str) -> None:
    print(f"  [route: {intent} | {reason}]")


def print_progress(note: str) -> None:
    print(f"  ... {note}", flush=True)


def run_turn(graph, payload, config: dict, debug: bool, *,
             on_reply: Callable[[str], None] | None = None,
             on_approval: Callable[[], None] | None = None,
             live: ReplyStream | None = None,
             on_part: Callable[[str], None] | None = None) -> list[str]:
    """Run the graph and keep resolving approval pauses until the turn is finished.
    Prints each new assistant reply as soon as its step is done (the clock's time appears
    before the weather search starts; a research answer before the approval question that
    follows it) and returns them all. A chat answer appears sentence by sentence while the
    model writes it (`live`); `on_part` gets each sentence (the voice speaks it), `on_reply`
    every other reply. Research and document steps print progress notes while they work."""
    shown: list[str] = []
    parts: list[str] = []  # live pieces of the current graph call
    readable = TerminalText(bold=sys.stdout.isatty())  # formulas as signs, headings in bold

    def on_piece(piece: str) -> None:
        print(("" if parts else "assistant> ") + readable(piece), end="", flush=True)
        parts.append(piece)
        if on_part:
            on_part(piece)

    def call(p) -> dict:
        parts.clear()
        if live is not None:
            live.listener = on_piece
            live.progress_listener = print_progress
        try:
            return run_graph(graph, p, config, print_route if debug and isinstance(p, dict) else None,
                             on_state=show)
        finally:
            if live is not None:
                live.listener = None
                live.progress_listener = None
            if parts:
                print()  # end the live line (also when Ctrl+C stopped it)

    def show(result: dict) -> None:
        streamed = "".join(parts).strip()
        for message in new_reply_messages(result)[len(shown):]:
            reply = str(message.content)
            shown.append(reply)
            live_one = bool(streamed) and reply == streamed
            if live_one:
                streamed = ""  # already on the screen and spoken, piece by piece
                print()  # end the live line
                parts.clear()
            else:
                print(f"assistant> {TerminalText(bold=sys.stdout.isatty())(reply)}")
            if text_of(message):  # to compare the answer with
                print("  text in the picture:")
                print("\n".join(f"    {line}" for line in plain_math(text_of(message)).splitlines()))
            if on_reply and not live_one:
                on_reply(reply)

    take_steps()  # forget timings from an earlier, interrupted turn
    started = time.monotonic()
    result = call(payload)
    show(result)
    if debug:
        print(f"  [time: {describe_steps(take_steps())}; total {time.monotonic() - started:.1f} s]")
    while result.get("__interrupt__"):
        if on_approval:
            on_approval()
        approved = ask_approval(result["__interrupt__"][0].value)
        started = time.monotonic()
        result = call(Command(resume={"approved": approved}))
        show(result)
        if debug:
            print(f"  [time: {describe_steps(take_steps())}; total {time.monotonic() - started:.1f} s]")
    return shown


def confirm_and_delete(chat: Conversation, checkpointer, audit: AuditLog, pictures: PictureStore | None = None) -> bool:
    print(f"Delete the conversation \"{chat.title}\" ({len(chat.messages)} messages)?")
    print("  This can't be undone. Documents made in it are kept.")
    if not ask_yes_no("Type y or n: "):
        print("Kept.")
        return False
    delete_conversation(checkpointer, chat.id, pictures)
    audit.record("chat_deleted", thread_id=chat.id)
    print("Deleted.")
    return True


def answer_pending(graph, config: dict) -> None:
    """A document change may have been waiting for approval when this conversation was left.
    (A file plan from before Dec 2026 is no longer pending: that step doesn't exist now.)"""
    pending = pending_interrupts(graph, config)
    if not pending:
        return
    print("\n  (a change from last time is still waiting for your answer)")
    try:
        run_turn(graph, Command(resume={"approved": ask_approval(pending[0].value)}), config, False)
    except Exception as exc:
        log.exception("Resuming pending plan failed")
        print(f"⚠️ Could not resume the pending change: {exc}. Type /new to start a new conversation.")


def build_voice(settings: Settings, audit: AuditLog, thread_id: Callable[[], str]):
    """Create the voice session (imports the audio libraries only when voice is used)."""
    from app.voice.audio_io import AudioIO
    from app.voice.speech_to_text import SpeechToText
    from app.voice.text_to_speech import TextToSpeech
    from app.voice.voice_interface import VoiceSession

    stt = SpeechToText(settings.voice_models_dir, default=settings.voice_stt_model,
                       per_language=settings.voice_stt_models,
                       languages=settings.voice_languages, language=settings.voice_language,
                       threads=settings.voice_stt_threads, retry_temperatures=settings.voice_stt_retry)
    stt.model()  # load now (a few seconds) so the first question isn't slow; fails early if missing
    tts = TextToSpeech(settings.voice_tts_voices, settings.piper_voices_dir,
                       max_chars=settings.voice_max_spoken_chars)
    io = AudioIO(settings.voice_input_device, settings.voice_output_device, settings.voice_max_record_s)
    detector = None
    if settings.voice_auto_stop:
        from app.voice import VoiceError
        from app.voice.vad import SpeechDetector, silero_probabilities

        try:
            prob = silero_probabilities()
            detector = lambda: SpeechDetector(prob, threshold=settings.voice_vad_threshold,  # noqa: E731
                                              end_silence_s=settings.voice_end_silence_s)
        except VoiceError as exc:
            print(f"⚠️ {exc}")
    return VoiceSession(stt, tts, io, audit, thread_id=thread_id, detector=detector,
                        handsfree_wait_s=settings.voice_handsfree_wait_s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local AI personal assistant (text chat)")
    ap.add_argument("--thread", help="conversation id to use or continue")
    ap.add_argument("--new", action="store_true", help="start a new conversation")
    ap.add_argument("--debug", action="store_true",
                    help="show routing decisions; save details (e.g. research sources) in logs/assistant.log")
    ap.add_argument("--voice", action="store_true", help="start with voice on (push-to-talk)")
    args = ap.parse_args(argv)

    settings = get_settings()
    try:
        setup_logging(settings, args.debug)
    except PermissionError as exc:  # e.g. logs/ made by root (sudo) or by a container
        print(f"❌ I can't write {exc.filename}. Give the project's data and logs folders back to "
              "your user:\n   sudo chown -R \"$USER:$USER\" data logs")
        return 1

    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(f"❌ {exc}")
        return 1

    try:
        assistant = build_assistant(settings)
    except (ValueError, PermissionDenied) as exc:  # e.g. a dangerous root in .env
        print(f"❌ File access settings rejected: {exc}")
        return 1
    audit, guard, document_agent = assistant.audit, assistant.guard, assistant.document_agent

    reply_stream = ReplyStream()  # the chat answer, sentence by sentence, while it is written
    with sqlite_checkpointer(settings.checkpoint_db) as checkpointer:
        graph = assistant.graph(checkpointer, reply_stream)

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

        answer_pending(graph, config)

        listed: list[Conversation] = []  # what /threads showed last: the numbers for /open, /delete
        voice = None
        handsfree = False
        if args.voice:
            voice = start_voice(settings, audit, lambda: thread_id)

        while True:
            text = ""
            if voice and handsfree:
                print()
                text, handsfree = listen_handsfree(voice)
            if not text:
                try:
                    text = input("\nyou (Enter = talk)> " if voice else "\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n👋 Saved. Bye!")
                    return 0
                if not text and voice:
                    text = listen(voice)
            if not text:
                continue
            if text in ("/voice", "/voice on"):
                voice = voice or start_voice(settings, audit, lambda: thread_id)
                continue
            if text == "/voice off":
                voice, handsfree = None, False
                print("🔇 Voice off. Type your messages.")
                continue
            if text in ("/handsfree", "/handsfree on"):
                voice = voice or start_voice(settings, audit, lambda: thread_id)
                if voice and voice.can_detect_speech:
                    handsfree = True
                    print("🎙️ Hands-free on: after each answer I listen again by myself. "
                          "Press Enter to type instead, /handsfree off to stop.")
                elif voice:
                    print("⚠️ Hands-free needs speech detection (ASSISTANT_VOICE_AUTO_STOP=true).")
                continue
            if text == "/handsfree off":
                handsfree = False
                print("Hands-free off. Press Enter on an empty line to talk.")
                continue
            if text.startswith("/lang"):
                set_language(voice, settings, text)
                continue
            if text in ("/quit", "/exit"):
                print("👋 Saved. Bye!")
                return 0
            if text == "/help":
                print(HELP)
                continue
            if is_new_conversation_command(text):
                thread_id = new_thread_id()
                config = {"configurable": {"thread_id": thread_id}}
                print(f"🆕 New conversation '{thread_id}'")
                continue
            if text == "/threads":
                listed = load_conversations(settings.checkpoint_db)
                print("\n".join(chat_lines(listed, thread_id)[:MAX_LISTED]) or "  (none yet)")
                if len(listed) > MAX_LISTED:
                    print(f"  ... and {len(listed) - MAX_LISTED} older. Ask \"what did we discuss "
                          "about X?\" to find one.")
                continue
            if text == "/open" or text.startswith("/open "):
                chat = pick_chat(text[len("/open"):].strip(),
                                 listed or load_conversations(settings.checkpoint_db))
                if chat is None:
                    print("I can't find that conversation. Type /threads to see them, then /open 2.")
                    continue
                thread_id = chat.id
                config = {"configurable": {"thread_id": thread_id}}
                print(f"📂 Conversation \"{chat.title}\"")
                print_history(graph, config)
                answer_pending(graph, config)
                continue
            which = delete_command(text)
            if which is not None:
                chats = load_conversations(settings.checkpoint_db)
                chat = (pick_chat(which, listed or chats) if which
                        else next((c for c in chats if c.id == thread_id), None))
                if chat is None:
                    print("I can't find that conversation. Type /threads to see them." if which
                          else "This conversation is empty: there is nothing to delete.")
                    continue
                if confirm_and_delete(chat, checkpointer, audit, assistant.pictures):
                    listed = []  # the numbers have changed
                    if chat.id == thread_id:
                        thread_id = new_thread_id()
                        config = {"configurable": {"thread_id": thread_id}}
                        print(f"🆕 New conversation '{thread_id}'")
                continue
            if text == "/folders":
                print(f"  new documents are saved in: {document_agent.tools.output_dir}")
                print(f"    {', '.join(TYPE_FOLDERS.values())} (one folder per type)")
                print("  documents it may read (never changes anything there):")
                for root in guard.roots:
                    print(f"    {root.path}")
                print("  (hidden folders such as .ssh and .config are always blocked)")
                continue
            if text == "/audit":
                for e in audit.tail(10) or [{"event": "(no activity yet)"}]:
                    detail = e.get("tool") or e.get("op") or e.get("title") or e.get("action") or ""
                    where = e.get("dst") or e.get("path") or ""
                    print(f"  {e.get('ts', '')} {e['event']:<14} {detail} {where}")
                continue

            try:
                if voice:
                    voice.begin_turn()
                run_turn(graph, {"messages": [HumanMessage(text)]}, config, args.debug,
                         on_reply=voice.speak_reply if voice else None,
                         on_approval=voice.notify_approval if voice else None,
                         live=reply_stream, on_part=voice.speak_part if voice else None)
                if voice:
                    voice.wait_until_quiet()  # don't open the mic while it is still talking
            except KeyboardInterrupt:  # Ctrl+C while it works or speaks: stop this turn only
                if voice:
                    voice.stop_speaking()
                print("\n  (stopped; type /quit to leave)")
            except Exception as exc:  # last-resort guard so the CLI never crashes
                log.exception("Graph run failed")
                print(f"⚠️ Something went wrong: {exc}")


def start_voice(settings: Settings, audit: AuditLog, thread_id: Callable[[], str]):
    from app.voice import VoiceError

    print("🎙️ Loading the speech model (a few seconds)...")
    try:
        voice = build_voice(settings, audit, thread_id)
    except VoiceError as exc:
        print(f"⚠️ Voice isn't available: {exc}")
        return None
    except Exception as exc:
        log.exception("Starting voice failed")
        print(f"⚠️ Voice isn't available: {exc}")
        return None
    print("🎙️ Voice on. Press Enter on an empty line to talk, press Enter again to stop. "
          "You can still type. Ctrl+C stops the speech. /voice off turns it off.")
    return voice


def listen_handsfree(voice) -> tuple[str, bool]:
    """(what was said, whether to stay hands-free). Nobody speaking for a while, or Ctrl+C,
    pauses hands-free; Enter without speaking gives the typing prompt once."""
    from app.voice import ListenTimeout

    try:
        return listen(voice, handsfree=True, raise_timeout=True), True
    except ListenTimeout as exc:
        print(f"  ({exc} Hands-free paused: press Enter to talk, or /handsfree to listen again.)")
        return "", False


def listen(voice, *, handsfree: bool = False, raise_timeout: bool = False) -> str:
    from app.voice import ListenTimeout, RecordingCancelled, VoiceError

    try:
        heard = voice.listen(handsfree=handsfree)
    except RecordingCancelled:
        print("  (recording cancelled; nothing was sent)")
        if handsfree:
            raise ListenTimeout("Cancelled.") from None
        return ""
    except ListenTimeout:
        if raise_timeout:
            raise
        return ""
    except VoiceError as exc:
        print(f"⚠️ {exc}")
        return ""
    if not heard.text:
        if handsfree and not heard.audio_s:
            return ""  # Enter before anyone spoke: the typing prompt comes next
        if heard.unclear:
            print(f"  (I heard speech but couldn't make out the words [{voice.describe(heard)}]. "
                  "Please try again, or fix the language with /lang en, /lang te or /lang hi.)")
        else:
            print("  (I didn't hear anything. Check the microphone, or speak a little louder.)")
        return ""
    print(f"you said> {heard.text}")
    print(f"  [{voice.describe(heard)}]")
    return heard.text


def set_language(voice, settings: Settings, text: str) -> None:
    from app.voice import VoiceError

    parts = text.split()
    choice = parts[1] if len(parts) > 1 else ""
    if voice is None:
        print("Turn voice on first with /voice.")
        return
    if not choice:
        print(f"Speech language: {voice.stt.language} (choices: auto, {', '.join(settings.voice_languages)})")
        return
    try:
        voice.stt.set_language(choice)
    except VoiceError as exc:
        print(f"⚠️ {exc}")
        return
    print(f"Speech language: {choice}")


if __name__ == "__main__":
    sys.exit(main())
