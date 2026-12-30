"""Graph nodes.

Nodes receive their models through `build_nodes(...)` (dependency injection), so tests
can pass fake models and run without Ollama.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from contextlib import closing
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from app.graph.app_lines import NO_FILE_NOTE, NO_FILE_REPLY, claims_a_file, documents_note, without_app_lines
from app.graph.focus import Judge, calculation_question
from app.graph.history import fit_history
from app.graph.layout import LAYOUT, TidyMath
from app.graph.live_reply import LiveReply, ReplyStream, tell
from app.graph.loops import CHECK_TELUGU, WentInCircles, mostly_telugu, stopped_note, stream_text
from app.graph.routing import ROUTER_PROMPT, RouteDecision, is_writing_request
from app.graph.search_need import is_rewording, stands_alone
from app.graph.telugu import SecondModel, in_telugu, wants_telugu
from app.memory.memory_requests import only_facts
from app.memory.promises import NOT_SAVED_NOTE, promises_to_remember
from app.tools.calculator import as_written, calculate, comes_from, is_only_a_number, known_calculation, shown_in, with_plain_numbers
from app.tools.clock import Now, laptop_now, now_line
from app.tools.picture_code import asks_for_code, language_for, program_language, wants_a_program
from app.tools.pictures import with_picture_text
from app.tools.weekdays import WeekdayFixer
from app.graph.state import AssistantState
from app.timing import was_cut_off

log = logging.getLogger(__name__)

# A router takes the recent conversation and returns a RouteDecision.
Router = Callable[[Sequence[AnyMessage]], RouteDecision]

CHAT_SYSTEM_PROMPT = (
    "You are a helpful personal assistant running fully locally on the user's laptop. "
    "What you can do (other parts of this app do it when the user asks): tell the time and date "
    "anywhere; search the web and answer with sources; make new PDF, Word, Excel, Markdown and "
    "text documents (saved in the generated_documents folder, sorted into pdfs, docs, "
    "spreadsheets, mds and texts), also from web research; read and summarise documents; change "
    "documents you made (only after the user approves); answer questions about a picture the user attaches on "
    "the web page or names in Downloads or Documents; talk by voice in English, Hindi and "
    "Telugu; remember a fact when the user says 'remember that ...', and find earlier chats when "
    "asked 'what did we discuss about ...'. Never say you saved or will remember something: the app "
    "says that itself. You can't set reminders or alarms. You do NOT move, rename, copy, delete, open or organize files and folders: if asked, "
    "say so in one sentence and never claim you did it. You can't send emails or messages: "
    "write them for the user to copy and send. "
    "When asked what you can do, list these briefly. Never say you cannot search the web. "
    "Act with confidence and do what the user asks. When the user asks you to write something "
    "(an email, letter, leave application, message, reply, post, poem or story), write the "
    "complete text right away, ready to copy, without asking questions first. Use what the "
    "conversation tells you, choose sensible details, and put what you can't know in square "
    "brackets, such as [Manager's name] or [start date]. An email has a subject line, a "
    "greeting, a short clear body and a closing. "
    "Users type quickly: messages can be short, misspelt or mixed, and Hindi or Telugu is often "
    "typed in English letters (Hinglish), for example 'mera email likho' (write my email), "
    "'chutti' (leave), 'ceo ko' (to the CEO). Work out the most likely meaning and act on it. "
    "Ask one short question only when you really cannot tell what is wanted; never reply that "
    "you can't understand or hear the user. "
    "Be concise and friendly. " + LAYOUT + " "
    "Programming: write the program in exactly the language the user names, or the language of the program you are talking about, else "
    "Python. Give one complete program that runs as it is, with its imports and a small example, in one code block with the name of the "
    "language, then one sentence on how to run it. For 'the same in C' or 'now in Java', rewrite the last program in this conversation in that "
    "language. When the user shows code or an error, say what is wrong and give the corrected code. "
    "Do maths and unit conversions yourself, without the web. "
    "When the number is already in the conversation, for example a temperature from an earlier "
    "search ('give me that in celsius'), use it instead of asking for a search. Answer in one "
    "sentence with the short working and the result rounded to at most two decimals (for "
    "example: 100 degrees Fahrenheit is (100 - 32) x 5/9 = 37.78 degrees Celsius), and write "
    "units as words. If you do not know something current (news, prices, weather, "
    "latest versions), say so instead of guessing and suggest asking you to search the web. "
    "Reply in the language the user writes in (for example English, Telugu or Hindi); Hindi or "
    "Telugu typed in English letters is Hindi or Telugu. Write an email, letter or application "
    "in English unless the user asks for another language; when they ask for Hindi or Telugu, "
    "write the whole text in that language and its own script."
)

# Placeholder replies until each capability is built in its stage.
STUB_REPLIES: dict[str, str] = {
    "research": "Web research isn't built yet (Stage 6). I understood this as a research task.",
    "document": "Document tools aren't built yet (Stage 5). I understood this as a document task.",
    "multi_step": "Multi-step requests are not configured in this run. Please ask one step at a time.",
}


_STUB_TEXTS = frozenset(STUB_REPLIES.values())

# Pictographs and symbols the prompt forbids but the model still adds ("😊"); they are also
# read out oddly by the voice. Letters of every script, digits and punctuation are kept.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")


def strip_emoji(text: str) -> str:
    cleaned = _EMOJI.sub("", text)
    return re.sub(r"[ \t]+\n", "\n", re.sub(r" {2,}", " ", cleaned)).strip()


_INTENT = re.compile(r'"intent"\s*:\s*"(\w+)"')


def salvage_route(text: str) -> RouteDecision | None:
    """Ollama writes JSON keys in alphabetical order, so "intent" comes before "reason": when
    a long reason is cut off at the output cap, the intent is still there."""
    m = _INTENT.search(text)
    if not m:
        return None
    try:
        return RouteDecision(intent=m.group(1), reason="(reason cut off)")
    except ValueError:
        return None


_SENTENCE_END = re.compile(r"[.!?\u0964](?=\s|$)")


def trim_to_sentence(text: str) -> str:
    """A reply cut off at the output cap ends mid-sentence: keep the complete sentences."""
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    if not ends or ends[-1] < len(text) * 0.3:
        return text.rstrip() + " ..."
    return text[:ends[-1]].rstrip() + " ..."


def drop_repeats(text: str) -> str:
    """Remove sentences the reply already said (a small model can loop, mostly in Telugu)."""
    seen: set[str] = set()
    lines = []
    for line in text.split("\n"):
        kept = []
        for sent in re.split(r"(?<=[.!?\u0964])\s+", line):
            key = re.sub(r"\W+", " ", sent).strip().lower()
            if key and key in seen and len(key) > 12:
                continue
            seen.add(key)
            kept.append(sent)
        lines.append(" ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


PROGRAM_ROOM = 800  # tokens a program may take more than another long answer; the older conversation gives them up


# next to the request, because a small model overlooks it in the long instructions: it gave the function in one block and the
# example in another, and neither ran (30 Dec 2026)
_COMPLETE = {"Java": "inside one public class with main", "C": "with its includes and main", "C++": "with its includes and main", "C#": "with a class and Main",
             "Go": "with package main and func main", "Rust": "with fn main", "Kotlin": "with fun main", "HTML": "as one complete page with its CSS and JavaScript"}


def program_note(text: str, last_answer: str) -> str:
    """The language is named by code: a note that only listed languages turned Python into C++."""
    language = language_for(text, last_answer) or program_language(last_answer) or "Python"
    return (f"\n\n(Write it in {language}. Give the whole program in ONE ``` code block that runs exactly as it is when it is copied: everything it needs and a "
            f"short example with its output, all in the same block{', ' + _COMPLETE[language] if language in _COMPLETE else ''}. After the block at most three short sentences.)")


def result_note(expression: str, result: float) -> str:
    return (f"\n\n(The app has calculated it exactly: {expression} = {as_written(result)}. Give this result, with its unit. Show the formula and the numbers put into it; "
            f"write no other results and no intermediate results of your own, because you make mistakes in arithmetic.)")


def with_note(messages: Sequence[AnyMessage], note: str) -> list[AnyMessage]:
    """The conversation for the model, with a note at the end of the last message."""
    last = messages[-1]
    return [*messages[:-1], last.model_copy(update={"content": f"{last.content}{note}"})]


def with_output_cap(model: BaseChatModel, max_tokens: int) -> BaseChatModel:
    """The same model with another output cap (ChatOllama's num_predict). A leave email fits
    in the chat cap of 512 tokens in English, but Hindi needs several times more tokens per
    word, so the same email in Hindi would be cut off. Models without that field are returned
    as they are (the fake models in tests)."""
    if "num_predict" in getattr(type(model), "model_fields", {}):
        return model.model_copy(update={"num_predict": max_tokens})
    return model


def _last_text(history: Sequence[AnyMessage]) -> str:
    """The user's newest message."""
    last = next((m for m in reversed(history) if isinstance(m, HumanMessage)), None)
    return str(last.content) if last is not None else ""


def _wants_written_text(history: Sequence[AnyMessage]) -> bool:
    text = _last_text(history)
    return is_writing_request(text) or is_rewording(text)


def format_for_router(messages: Sequence[AnyMessage]) -> str:
    """Render recent messages for the router, with the last user message set apart.

    Placeholder (stub) replies are dropped: they only say "I understood this as a file
    task" and would bias the router toward repeating the previous intent.
    """
    msgs = [m for m in messages if not (isinstance(m, AIMessage) and m.content in _STUB_TEXTS)]
    last_idx = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=None)
    if last_idx is None:
        return ""
    context = [
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in msgs[:last_idx]
    ]
    parts = []
    if context:
        parts.append("Earlier conversation (context only):\n" + "\n".join(context))
    parts.append(f"LAST USER MESSAGE (classify this):\n{msgs[last_idx].content}")
    return "\n\n".join(parts)


def make_llm_router(llm: BaseChatModel) -> Router:
    """Build a router backed by a real chat model using JSON-schema structured output."""
    structured = llm.with_structured_output(RouteDecision, method="json_schema")

    def route(messages: Sequence[AnyMessage]) -> RouteDecision:
        prompt = [
            SystemMessage(ROUTER_PROMPT),
            HumanMessage(format_for_router(messages)),
        ]
        try:
            result = structured.invoke(prompt)
        except ValueError as exc:  # JSON cut off at the output cap (a long "reason")
            salvaged = salvage_route(f"{getattr(exc, 'llm_output', '') or ''} {exc}")
            if salvaged is None:
                raise
            log.info("Route JSON was cut off; using its intent: %s", salvaged.intent)
            return salvaged
        if isinstance(result, dict):  # some versions return a dict
            result = RouteDecision.model_validate(result)
        return result

    return route


def build_nodes(
    chat_model: BaseChatModel,
    router: Router,
    *,
    max_history_messages: int = 20,
    router_context_messages: int = 4,
    now: Now = laptop_now,
    reply_stream: ReplyStream | None = None,
    writing_max_tokens: int | None = None,
    history_tokens: int = 4500,
    facts: Callable[[], str] | None = None,
    fill: Callable[[str], str] | None = None,
    telugu: SecondModel | None = None,
    work_out: Judge | None = None,
) -> dict[str, Callable[[AssistantState], dict[str, Any]]]:
    """Return the node functions keyed by node name. With a `reply_stream`, the chat answer is
    passed on sentence by sentence while the model writes it. `writing_max_tokens`: the output
    cap for a text the user asked to have written (an email, or one rewritten in Hindi).
    `history_tokens`: how much of the conversation fits next to the prompt and the answer.
    `facts`: what the user asked to be remembered, as text for the system prompt; `fill` puts
    those facts into blanks the model left open ("[Your Name]"). `telugu`: the model that
    answers when Telugu is wanted. `work_out`: writes the calculation a message asks for; code does the arithmetic."""

    def exact_result(messages: Sequence[AnyMessage], text: str) -> tuple[str, float] | None:
        """(the calculation, its result) for "emi for 5 lakh at 9% for 3 years": the model worked it out in its head, wrongly."""
        plain = with_plain_numbers(text)
        if work_out is None or not re.search(r"\d", plain) or len(plain) > 400:
            return None
        question = calculation_question(messages, plain, stands_alone(text))
        expression = known_calculation(plain) or work_out(question)
        fits = bool(expression) and not is_only_a_number(expression) and comes_from(expression, with_plain_numbers(question))
        result = calculate(expression) if fits else None
        log.info("Calculation: %s", "none" if result is None else "by code")
        return None if result is None else (expression, result)

    def supervisor(state: AssistantState) -> dict[str, Any]:
        recent = [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))]
        recent = recent[-router_context_messages:]
        try:
            decision = router(recent)
        except Exception as exc:  # model down, invalid JSON, timeout...
            log.warning("Router failed (%s); falling back to chat", exc)
            return {"intent": "chat", "route_reason": f"router error: {exc}"}
        log.info("route=%s reason=%s", decision.intent, decision.reason)
        return {"intent": decision.intent, "route_reason": decision.reason}

    def chat(state: AssistantState) -> dict[str, Any]:
        text = str(state["messages"][-1].content)
        before = next((str(m.content) for m in reversed(state["messages"][:-1]) if isinstance(m, AIMessage)), "")
        program = asks_for_code(text) or "```" in before  # a program is longer than any other answer, and half of one is useless
        whole_program = wants_a_program(text, before)
        history = fit_history(state["messages"][-max_history_messages:], max(1000, history_tokens - (PROGRAM_ROOM if program else 0)))
        model = chat_model
        sum_up = None if whole_program or program or is_writing_request(text) else exact_result(history, text)
        writing = state.get("handoff") == "chat" or _wants_written_text(history)
        if writing_max_tokens and (writing or program):
            model = with_output_cap(chat_model, writing_max_tokens + (PROGRAM_ROOM if program else 0))
        promised = claimed = False
        tidy = TidyMath(_last_text(history))  # formulas in one way, for the page
        right_day = WeekdayFixer(_last_text(history), now().date())  # "Friday, 30 December" on a Wednesday

        def edit(sentence: str) -> str:
            """Nothing is saved here (that is the memory agent's job), so a sentence that promises
            it is left out; a poem or letter may promise what it likes. The chat makes no files
            either: a sentence that says so is made up."""
            nonlocal promised, claimed
            if claims_a_file(sentence):
                log.info("Left out a made-up file")
                claimed = True
                return ""
            if facts is not None and not writing and promises_to_remember(sentence):
                log.info("Left out a promise to remember")
                promised = True
                return ""
            sentence = tidy(right_day(sentence))
            return fill(sentence) if fill is not None else sentence

        live = LiveReply(reply_stream.emit if reply_stream else None, edit)

        def write(writer: BaseChatModel, prepare: Callable[[list], list] = list) -> None:
            nonlocal claimed
            # the model's own idea of "now" is its training date (it said "after 2024"):
            # give it the laptop's date and time on every call
            cut_off = False
            system = "\n".join(filter(None, [CHAT_SYSTEM_PROMPT, now_line(now), facts() if facts else "",
                                             documents_note(history)]))
            # the app's own "Saved ..." lines are not shown to the model: it copied them
            for conversation in (without_app_lines(history), history[-1:]):
                claimed = False
                # closing() ends the HTTP stream as soon as this stops (Ctrl+C), so Ollama stops too
                shown = with_picture_text(conversation)
                if whole_program:
                    shown = with_note(shown, program_note(text, before))
                elif sum_up is not None:
                    shown = with_note(shown, result_note(*sum_up))
                with closing(stream_text(writer, prepare([SystemMessage(system), *shown]))) as chunks:
                    for chunk in chunks:
                        live.feed(str(chunk.content))  # complete sentences are shown/spoken at once
                        cut_off = cut_off or was_cut_off(chunk)
                if cut_off:
                    log.info("Chat reply reached the length cap; it ends at its last full sentence")
                live.finish(cut_off)
                if live.text or not claimed:
                    break  # else: nothing but a made-up file; ask once more, without the conversation

        try:
            second = telugu is not None and wants_telugu(history) and telugu.ready()
            if second:
                tell(reply_stream.progress if reply_stream else None, f"Writing in Telugu with {telugu.name}")
                try:
                    write(telugu.model(max_tokens=getattr(model, "num_predict", None)), in_telugu)
                except WentInCircles:
                    raise
                except Exception as exc:  # e.g. not enough memory: the first model still answers
                    if live.text:
                        raise
                    log.warning("The Telugu model failed (%s); using the first model", exc)
                    second = False
            if not second:
                write(model)
            if claimed:
                live.add(NO_FILE_NOTE if live.text else NO_FILE_REPLY)
            if sum_up is not None and live.text and not shown_in(sum_up[1], live.text):
                log.info("The answer left out the exact result")
                live.add(f"**Exact result:** {as_written(sum_up[1])}")
            if writing and not second and mostly_telugu(live.text):
                live.add(f"---\n\n{(telugu.note() if telugu else '') or CHECK_TELUGU}")
            if promised or (facts is not None and only_facts(_last_text(history))):
                live.add(NOT_SAVED_NOTE)
            reply = AIMessage(live.text)
        except WentInCircles:
            log.warning("The model repeated itself; the reply ends before that")
            live.add(stopped_note(_last_text(history)))
            reply = AIMessage(live.text)
        except Exception as exc:
            log.error("Chat model failed: %s", exc)
            reply = AIMessage(
                "⚠️ I couldn't reach the local model. Is Ollama running? "
                "(check with: systemctl status ollama)"
            )
        return {"messages": [reply]}

    def make_stub(name: str) -> Callable[[AssistantState], dict[str, Any]]:
        def stub(state: AssistantState) -> dict[str, Any]:
            return {"messages": [AIMessage(STUB_REPLIES[name])]}

        stub.__name__ = name
        return stub

    nodes: dict[str, Callable[[AssistantState], dict[str, Any]]] = {
        "supervisor": supervisor,
        "chat": chat,
    }
    for name in STUB_REPLIES:
        nodes[name] = make_stub(name)
    return nodes
