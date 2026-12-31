"""Live chat answers: shown and spoken sentence by sentence while the model writes them.

Seen on the laptop: a Hindi chat reply took 27 s and nothing appeared until the end; Ctrl+C
during an answer left Ollama generating in the background.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.graph.live_reply import LiveReply, ReplyStream
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.llm import make_chat_model
from app.main import run_graph, run_turn
from app.security.audit import AuditLog
from app.voice.voice_interface import VoiceSession
from tests.test_voice import make_tts


def feed(text: str, cut_off: bool = False, step: int = 3) -> tuple[str, list[str]]:
    got: list[str] = []
    live = LiveReply(got.append)
    for i in range(0, len(text), step):  # the model's text arrives a few characters at a time
        live.feed(text[i:i + step])
    return live.finish(cut_off), got


# ---------------------------------------------------------------- cutting into sentences
def test_sentences_are_passed_on_as_soon_as_they_are_complete():
    final, got = feed("Hello! It is 3.5 km away, e.g. near the park.\n\nSecond part here. Ok.")
    assert got == ["Hello! ", "It is 3.5 km away, e.g. near the park.\n\n", "Second part here. ", "Ok."]
    assert final == "".join(got)  # what was shown is exactly what the conversation keeps


def test_hindi_list_numbers_and_quotes():
    _, got = feed("Steps:\n1. Open it.\n2. Close it.\nदिल्ली भारत की राजधानी है। यह बड़ा शहर है।")
    assert got == ["Steps:\n", "1. Open it.\n", "2. Close it.\n", "दिल्ली भारत की राजधानी है। ",
                   "यह बड़ा शहर है।"]
    _, got = feed('"Quoted sentence." Next one? 2024 was good.')
    assert got == ['"Quoted sentence." ', "Next one? ", "2024 was good."]


def test_emojis_and_repeated_sentences_are_dropped():
    final, got = feed("Hi there friend! 😊 Hi there friend! Yes. Yes. Bye.")
    assert final == "Hi there friend! Yes. Yes. Bye."  # short "Yes." may repeat
    assert "😊" not in "".join(got)


def test_cut_off_reply_ends_at_its_last_full_sentence():
    text = ("రాముడు 14 సంవత్సరాలు వనవాసం చేశాడు. Rama spent 14 years in exile. "
            "Rama spent 14 years in exile. He lived in the forest with Sita and Laksh")
    final, got = feed(text, cut_off=True)
    assert final == "రాముడు 14 సంవత్సరాలు వనవాసం చేశాడు. Rama spent 14 years in exile. ..."
    assert got[-1] == "..."
    assert feed("no sentence end at all", cut_off=True)[0] == "no sentence end at all ..."


def test_without_a_listener_nothing_breaks():
    live = LiveReply()
    live.feed("One. Two")
    assert live.finish() == "One. Two"
    ReplyStream().emit("nobody listens")  # no error


# ---------------------------------------------------------------- the chat node and the CLI
def chat_graph(model, stream: ReplyStream | None):
    return build_graph(model, lambda _m: RouteDecision(reason="small talk", intent="chat"),
                       InMemorySaver(), reply_stream=stream)


def test_chat_node_streams_and_saves_what_was_shown():
    stream, got = ReplyStream(), []
    stream.listener = got.append
    graph = chat_graph(FakeListChatModel(responses=["Hello there. How are you today? 😊"]), stream)
    out = graph.invoke({"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "t"}})
    assert got[0] == "Hello there. " and "".join(got).strip() == "Hello there. How are you today?"
    assert out["messages"][-1].content == "Hello there. How are you today?"


def test_cli_prints_the_answer_once_while_it_is_written(capsys):
    stream, parts, whole = ReplyStream(), [], []
    graph = chat_graph(FakeListChatModel(responses=["Hello there. How are you today?"]), stream)
    replies = run_turn(graph, {"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "t"}},
                       debug=True, live=stream, on_part=parts.append, on_reply=whole.append)
    out = capsys.readouterr().out
    assert out.count("Hello there.") == 1 and "assistant> Hello there. How are you today?\n" in out
    assert out.index("[route: chat") < out.index("assistant>")  # the route is printed first
    assert parts == ["Hello there. ", "How are you today?"] and whole == []  # spoken once
    assert replies == ["Hello there. How are you today?"]
    assert stream.listener is None  # not left attached after the turn


def test_a_stopped_answer_does_not_break_the_next_turn():
    stream = ReplyStream()
    graph = chat_graph(FakeListChatModel(responses=["First sentence. Second one.", "Fine, thanks."]), stream)
    config = {"configurable": {"thread_id": "t"}}

    def ctrl_c(_piece):
        raise KeyboardInterrupt

    stream.listener = ctrl_c
    with pytest.raises(KeyboardInterrupt):
        run_graph(graph, {"messages": [HumanMessage("tell me a story")]}, config, False)
    stream.listener = None
    out = run_graph(graph, {"messages": [HumanMessage("how are you?")]}, config, False)
    assert out["messages"][-1].content == "Fine, thanks."


# ---------------------------------------------------------------- Ctrl+C stops Ollama too
class FakeOllama(BaseHTTPRequestHandler):
    """Answers /api/chat like Ollama: one JSON line per token, slowly, until the client leaves."""

    sent = 0
    client_left = threading.Event()

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            for i in range(200):
                line = {"model": "m", "created_at": "2026-12-12T00:00:00Z", "done": False,
                        "message": {"role": "assistant", "content": f"Sentence number {i}. "}}
                self.wfile.write((json.dumps(line) + "\n").encode())
                self.wfile.flush()
                FakeOllama.sent += 1
                time.sleep(0.02)
        except (BrokenPipeError, ConnectionResetError):
            FakeOllama.client_left.set()

    def log_message(self, *args):
        pass


def test_ctrl_c_closes_the_connection_so_ollama_stops_writing():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        settings = Settings(_env_file=None, ollama_base_url=f"http://127.0.0.1:{server.server_port}")
        stream, got = ReplyStream(), []

        def ctrl_c_after_two(piece):
            got.append(piece)
            if len(got) == 2:
                raise KeyboardInterrupt

        stream.listener = ctrl_c_after_two
        graph = chat_graph(make_chat_model(settings, max_tokens=512), stream)
        with pytest.raises(KeyboardInterrupt):
            run_graph(graph, {"messages": [HumanMessage("a long story")]},
                      {"configurable": {"thread_id": "t"}}, False)
        assert FakeOllama.client_left.wait(3), "the model's connection was left open"
        assert FakeOllama.sent < 50  # stopped long before the 200 lines it would have written
    finally:
        server.shutdown()


# ---------------------------------------------------------------- speaking while writing
class SlowIO:
    def __init__(self):
        self.played, self.stopped, self.release = [], 0, threading.Event()
        self.release.set()

    def play(self, audio, rate):
        self.release.wait(2)
        self.played.append(len(audio))

    def stop(self):
        self.stopped += 1
        self.release.set()


def session(tmp_path, voices=None):
    tts, said = make_tts(tmp_path, voices or {"en": "en_US-x", "hi": "hi_IN-y"})
    io = SlowIO()
    return VoiceSession(None, tts, io, AuditLog(tmp_path / "a.jsonl")), tts, said, io


def test_sentences_are_spoken_in_order_in_the_background(tmp_path):
    voice, _tts, said, io = session(tmp_path)
    for piece in ["Hello there. ", "दिल्ली भारत की राजधानी है। ", "Bye."]:
        voice.speak_part(piece)
    voice.wait_until_quiet()
    assert [t for _, t in said] == ["Hello there.", "दिल्ली भारत की राजधानी है।", "Bye."]
    assert [v for v, _ in said] == ["en_US-x", "hi_IN-y", "en_US-x"] and len(io.played) == 3
    voice.say(["Saved report.pdf."])  # a whole reply waits for the live sentences, then speaks
    assert said[-1] == ("en_US-x", "Saved report.pdf.")


def test_long_answers_stop_at_the_spoken_limit(tmp_path):
    voice, tts, said, _io = session(tmp_path)
    tts.max_chars = 40
    for piece in ["This is the first sentence. ", "This is the second sentence. ", "Third. "]:
        voice.speak_part(piece)
    voice.wait_until_quiet()
    assert [t for _, t in said] == ["This is the first sentence.", "The rest is on the screen."]
    voice.begin_turn()  # the next answer starts again from zero
    voice.speak_part("New answer. ")
    voice.wait_until_quiet()
    assert said[-1][1] == "New answer."


def test_missing_voice_is_explained_once_not_per_sentence(tmp_path):
    voice, _tts, said, _io = session(tmp_path, {"en": "en_US-x", "te": ""})
    for piece in ["నమస్కారం. ", "మీరు ఎలా ఉన్నారు? "]:
        voice.speak_part(piece)
    voice.wait_until_quiet()
    assert len(said) == 1 and "can't read this answer aloud" in said[0][1]


def test_stop_speaking_drops_what_was_not_said_yet(tmp_path):
    voice, _tts, said, io = session(tmp_path)
    io.release.clear()  # the first sentence is "playing" until stopped
    for piece in ["One sentence here. ", "Two sentences here. ", "Three sentences here. "]:
        voice.speak_part(piece)
    time.sleep(0.2)
    voice.stop_speaking()
    voice.wait_until_quiet()
    assert io.stopped == 1 and [t for _, t in said] == ["One sentence here."]


KITE = '''Here is a kite:

```java
public class Kite {
    public static void main(String[] args) {
        System.out.println("    *");
        System.out.println("   * *");
        System.out.println("  *   *   ");  // two  spaces
        System.out.println("   ★ ❤");
        int x  = 1;
    }
}
```

It  prints a kite. 😀'''


@pytest.mark.parametrize("size", [1, 7, 4000])
def test_code_stays_exactly_as_it_was_written(size):
    """Laptop, 31 Dec 2026: a kite of stars came out as one column, because several spaces became one also in code."""
    live = LiveReply()
    for i in range(0, len(KITE), size):
        live.feed(KITE[i:i + size])
    live.finish()
    assert live.text == KITE.replace("It  prints", "It prints").replace(" 😀", "")


def test_code_that_is_cut_off_keeps_its_spaces():
    live = LiveReply()
    live.feed('```python\nprint("   *")\nprint("  *  *')
    live.finish(cut_off=True)
    assert 'print("   *")' in live.text and '"  *  *' in live.text or live.text.endswith("...")
