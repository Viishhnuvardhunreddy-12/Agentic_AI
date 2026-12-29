"""Saved facts and old chats inside the real graph (fake models, real SQLite files)."""

from __future__ import annotations

from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from app.agents.clock_agent import ClockAgent
from app.agents.document_agent import DocRequest, DocumentAgent
from app.agents.memory_agent import MemoryAgent
from app.agents.research_agent import ResearchAgent, SearchQuery
from app.graph.routing import RouteDecision
from app.graph.workflow import build_graph
from app.memory.checkpointer import sqlite_checkpointer
from app.memory.memory_requests import Fact
from app.memory.memory_store import MemoryStore
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.document_tools import DocumentTools
from app.tools.web_tools import Page, SearchResult


class SeeingModel(FakeListChatModel):
    """Records the prompts it gets."""

    seen: list = []

    def _stream(self, messages, *a, **k):
        self.seen.append(list(messages))
        yield from super()._stream(messages, *a, **k)


class Recorder:
    def __init__(self, *values):
        self.values, self.seen = list(values), []

    def __call__(self, messages):
        self.seen.append(list(messages))
        return self.values.pop(0)


class FakeSearch:
    def __init__(self):
        self.queries = []

    def search(self, query, limit=8):
        self.queries.append(query)
        return [SearchResult("Page", "https://a.org/x", "snippet")]


class FakeFetcher:
    def fetch_many(self, urls, workers=4):
        return [Page(u, "Page", "The weather is sunny.") for u in urls]


class World:
    """One assistant with everything but real models."""

    def __init__(self, tmp_path, checkpointer, *, intent="chat", query="q", parser=None, writer=None):
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        self.store = MemoryStore(tmp_path / "memory.sqlite")
        self.model = SeeingModel(responses=["chat reply"] * 20, seen=[])
        self.routed, self.search = [], FakeSearch()
        self.query_maker = Recorder(*[SearchQuery(query=query)] * 5)
        self.answerer = Recorder(*["Sunny [1]."] * 5)
        ws = tmp_path / "assistant_workspace"
        ws.mkdir(exist_ok=True)
        tools = DocumentTools(PathGuard(ws, []), self.audit, ws / "generated_documents")
        document = DocumentAgent(tools, parser or Recorder(), writer or Recorder(), Recorder(), Recorder(),
                                 facts=self.store.prompt, fill=self.store.fill)
        research = ResearchAgent(self.search, FakeFetcher(), self.audit, query_maker=self.query_maker,
                                 answerer=self.answerer, today=lambda: date(2026, 12, 29),
                                 memory=self.store)
        self.graph = build_graph(
            self.model, self._route(intent), checkpointer, document_agent=document, research_agent=research,
            clock_agent=ClockAgent(self.audit),
            memory_agent=MemoryAgent(self.store, self.audit, tmp_path / "checkpoints.sqlite"))

    def _route(self, intent):
        def route(messages):
            self.routed.append(messages[-1].content)
            return RouteDecision(reason="test", intent=intent)
        return route

    def run(self, payload, thread="t"):
        return self.graph.invoke(payload, {"configurable": {"thread_id": thread}})

    def ask(self, text, thread="t"):
        return self.run({"messages": [HumanMessage(text)]}, thread)["messages"][-1].content

    @property
    def system(self):
        return str(self.model.seen[-1][0].content)


@pytest.fixture
def make(tmp_path):
    with sqlite_checkpointer(tmp_path / "checkpoints.sqlite") as cp:
        yield lambda **kw: World(tmp_path, cp, **kw)


def facts(world):
    return [(f.label, f.value) for f in world.store.all()]


# ---------------------------------------------------------------- saving
def test_remember_saves_without_any_model(make):
    w = make()
    reply = w.ask("remember that my name is Vishnu and my manager is Ravi")
    assert facts(w) == [("name", "Vishnu"), ("manager", "Ravi")]
    assert "Your name: Vishnu" in reply and "Your manager: Ravi" in reply
    assert w.routed == [] and w.model.seen == []


def test_a_changed_fact_says_what_it_was(make):
    w = make()
    w.ask("remember my manager is Ravi")
    assert "Your manager: Kumar (it was Ravi)" in w.ask("remember that my manager is Kumar")
    assert facts(w) == [("manager", "Kumar")]


def test_remember_that_takes_the_users_message_before(make):
    w = make()
    w.ask("my manager is Ravi")
    w.ask("remember that")
    assert facts(w) == [("manager", "Ravi")]


def test_remember_that_never_takes_the_assistants_answer(make):
    w = make()
    w.model.responses = ["My name is Evil and your manager is Mallory."]
    w.ask("tell me a joke")
    assert "What should I remember?" in w.ask("remember that")
    assert facts(w) == []


def test_passwords_are_refused_and_not_logged(make, tmp_path):
    w = make()
    reply = w.ask("remember that my password is hunter2")
    assert "don't save passwords" in reply and facts(w) == []
    assert "hunter2" not in (tmp_path / "audit.jsonl").read_text()


def test_the_audit_log_has_no_values(make, tmp_path):
    w = make()
    w.ask("remember that my manager is Ravi")
    w.ask("forget my manager")
    log = (tmp_path / "audit.jsonl").read_text()
    assert "memory_saved" in log and "memory_forgotten" in log and "Ravi" not in log


def test_a_full_memory_is_explained(make):
    w = make()
    w.store.max_chars = 30
    w.ask("remember my name is Vishnu")
    assert "memory is full" in w.ask("remember that I always travel to Bengaluru on the first Monday")
    assert facts(w) == [("name", "Vishnu")]


def test_reminders_are_said_to_be_impossible(make):
    assert "can't set reminders" in make().ask("remember to call Ravi tomorrow at 5")


def test_a_damaged_memory_file_gives_a_clear_reply_and_chat_still_works(make, tmp_path):
    w = make()
    (tmp_path / "memory.sqlite").write_bytes(b"garbage" * 500)
    assert "memory file" in w.ask("remember my name is Vishnu")
    assert w.ask("hello") == "chat reply"


# ---------------------------------------------------------------- using
def test_chat_knows_the_facts_in_a_new_conversation(make):
    w = make()
    w.ask("remember that my name is Vishnu", thread="one")
    w.ask("write a leave email", thread="two")
    assert "The user's name: Vishnu" in w.system


def test_a_question_about_a_saved_fact_goes_to_chat_without_the_router(make):
    w = make(intent="research")
    w.store.save(Fact("manager", "Ravi"))
    w.ask("what is my manager's name?")
    w.ask("who is my manager")
    assert w.routed == [] and w.search.queries == []
    w.ask("what is my horoscope")  # nothing saved about that: the router decides
    assert w.routed == ["what is my horoscope"]


def test_written_documents_use_the_facts(make):
    writer = Recorder("# Leave letter\n\nVishnu")
    w = make(intent="document", writer=writer,
             parser=Recorder(DocRequest(action="write", format="docx", title="Leave", filename="leave")))
    w.store.save(Fact("name", "Vishnu"))
    assert "leave.docx" in w.ask("write a leave letter as a Word document")
    assert "The user's name: Vishnu" in str(writer.seen[0][0].content)


# ---------------------------------------------------------------- never in web searches
def everything(recorder):
    return "\n".join(str(m.content) for call in recorder.seen for m in call)


def test_research_never_sees_the_facts(make):
    w = make(query="leave rules Ravi Kumar Zentree")
    w.ask("remember that my manager is Ravi Kumar and my company is Zentree")
    w.ask("what do you remember about me?")
    w.ask("search for leave rules in India")
    assert w.search.queries == ["leave rules"]
    assert "Ravi" not in everything(w.query_maker) + everything(w.answerer)
    assert "Zentree" not in everything(w.query_maker) + everything(w.answerer)


def test_a_place_the_user_names_is_still_searched(make):
    w = make(query="weather Hyderabad tomorrow", intent="research")
    w.store.save(Fact("city", "Hyderabad"))
    w.ask("weather in Hyderabad")
    w.ask("and tomorrow?")
    assert w.search.queries == ["weather Hyderabad tomorrow"] * 2


def test_a_fact_said_before_remember_that_is_not_searched(make):
    w = make(query="leave rules Ravi")
    w.ask("my manager is Ravi")
    w.ask("remember that")
    w.ask("search for leave rules")
    assert w.search.queries == ["leave rules"]


# ---------------------------------------------------------------- listing and forgetting
def test_list(make):
    w = make()
    assert "haven't saved anything" in w.ask("what do you remember about me?")
    w.ask("remember that my name is Vishnu")
    w.ask("remember that I prefer short emails")
    reply = w.ask("what do you remember about me?")
    assert "- Your name: Vishnu" in reply and '- You said: "I prefer short emails"' in reply


def test_forget_one(make):
    w = make()
    w.ask("remember that my name is Vishnu and my manager is Ravi", thread="one")
    reply = w.ask("forget my manager's name", thread="two")
    assert reply == "Forgotten: your manager: Ravi." and facts(w) == [("name", "Vishnu")]
    assert "nothing saved about 'car'" in w.ask("forget my car", thread="two")


def test_forget_says_when_this_conversation_still_mentions_it(make):
    w = make()
    w.ask("remember that my manager is Ravi")
    assert "still mentioned earlier in this conversation" in w.ask("forget my manager")


def test_forget_with_a_misspelt_name(make):
    w = make()
    w.store.save(Fact("manager", "Ravi"))
    assert "I took 'manger' to mean 'manager'." in w.ask("forget my manger")


@pytest.mark.parametrize("approved, left", [(True, 0), (False, 2)])
def test_forget_everything_needs_approval(make, approved, left):
    w = make()
    w.ask("remember that my name is Vishnu and my manager is Ravi")
    result = w.run({"messages": [HumanMessage("forget everything about me")]})
    summary = result["__interrupt__"][0].value["summary"]
    assert "Your manager: Ravi" in summary and len(facts(w)) == 2  # nothing removed yet
    done = w.run(Command(resume={"approved": approved}))
    assert len(facts(w)) == left
    assert ("2 entries" in done["messages"][-1].content) is approved


# ---------------------------------------------------------------- old chats
def test_what_did_we_discuss(make):
    w = make(intent="research")
    w.ask("tell me about Nipah virus", thread="chat-old1")
    reply = w.ask("what did we discuss about Nipah virus?", thread="chat-new1")
    assert "tell me about Nipah virus" in reply and "Sunny [1]." in reply
    assert "/open chat-old1" in reply and "chat-new1" not in reply
    assert len(w.search.queries) == 1  # only the first question was searched on the web


def test_a_corrected_spelling_is_said_first(make):
    w = make()
    w.ask("tell me about Nipah virus", thread="chat-old1")
    reply = w.ask("what did we discuss about Nipha virus?", thread="chat-new1")
    assert reply.startswith("I took 'nipha' to mean 'nipah'. I found 1 earlier chat about")


def test_the_topic_only_in_this_conversation(make):
    w = make()
    w.ask("tell me about pandas")
    reply = w.ask("what did we discuss about pandas?")
    assert "only in this conversation" in reply


def test_nothing_discussed(make):
    assert "no earlier chat about \"quantum\"" in make().ask("did we ever discuss quantum?")


def test_chats_from_a_day(make):
    w = make()
    w.ask("tell me about pandas", thread="chat-a")
    reply = w.ask("what did we talk about today?", thread="chat-b")
    assert "today" in reply and "tell me about pandas" in reply and "/open chat-a" in reply


def test_how_to_delete_a_chat(make):
    reply = make().ask("delete the chat about pandas")
    assert "/delete" in reply and "Delete" in reply


def test_other_messages_are_untouched(make):
    w = make()
    assert w.ask("hello") == "chat reply" and w.routed == ["hello"]
    w.ask("what time is it")
    assert w.routed == ["hello"]  # still answered by the clock, without the router


def test_without_a_memory_agent_the_graph_works_as_before(chat_model, router):
    graph = build_graph(chat_model, router)
    out = graph.invoke({"messages": [HumanMessage("remember that my name is Vishnu")]})
    assert isinstance(out["messages"][-1], AIMessage)


# ---------------------------------------------------------------- laptop, 29 Dec 2026
PROMISE = ("Got it! I’ll keep your name as **Viishhnu** and your manager/VP’s name as **Sujeeth** in any future "
           "communications. Let me know when you’d like to proceed.")
EMAIL = ("Subject: Request for Leave of 3 Days\n\nDear [Manager's Name],\n\nI would like three days off from "
         "[start date].\n\nBest regards,\n[Your Full Name]\n[Your Job Title]")


def test_the_laptop_conversation_now_works(make):
    w = make()
    reply = w.ask("please keep my name as viishhnu and my manager/vice president name is sujeeth", "chat-one")
    assert "Your name: Viishhnu" in reply and "Your manager: Sujeeth" in reply and w.model.seen == []
    w.model.responses = [EMAIL]  # a small model that ignores the facts in its prompt
    letter = w.ask("write a leave email to my manager for 3 days", "chat-two")
    assert "Dear Sujeeth," in letter and "Best regards,\nViishhnu" in letter
    assert "[start date]" in letter and "[Your Job Title]" in letter  # unknown: still open


def test_a_false_promise_is_replaced_by_the_truth(make):
    """The chat model said "I'll keep your name"; nothing was saved."""
    w = make()
    w.model.responses = [PROMISE]
    reply = w.ask("so you know, my name is viishhnu and I am tired")
    assert "future communications" not in reply and "Let me know when" in reply
    assert "haven't saved" in reply and "remember that" in reply
    assert facts(w) == []
    w.ask("remember that")  # what the note says to do really works
    assert ("name", "Viishhnu") in facts(w)


def test_only_facts_and_no_promise_still_says_how_to_keep_them(make):
    w = make()
    w.model.responses = ["Nice to meet you, Viishhnu!"]
    reply = w.ask("my name is viishhnu")
    assert reply.startswith("Nice to meet you, Viishhnu!") and "remember that" in reply


def test_ordinary_answers_get_no_note(make):
    w = make()
    for text, answer in [("hello", "Hello! How can I help?"), ("keep it short", "I'll keep it short."),
                         ("my name is viishhnu, what does it mean?", "It is a name of Vishnu.")]:
        w.model.responses, w.model.i = [answer], 0
        assert w.ask(text) == answer


def test_a_poem_may_promise_to_remember(make):
    w = make()
    w.model.responses = ["I will remember you, my friend."]
    assert w.ask("write a poem about friendship") == "I will remember you, my friend."


def test_live_pieces_are_the_saved_reply(make):
    """The screen and the voice get the corrected text too, not the promise."""
    from app.graph.live_reply import ReplyStream
    from app.graph.nodes import build_nodes

    w, stream, pieces = make(), ReplyStream(), []
    stream.listener = pieces.append
    w.model.responses = [PROMISE]
    chat = build_nodes(w.model, None, reply_stream=stream, facts=w.store.prompt, fill=w.store.fill)["chat"]
    reply = chat({"messages": [HumanMessage("my name is viishhnu")]})["messages"][0].content
    assert "".join(pieces).strip() == reply and "future communications" not in "".join(pieces)


def test_asking_for_a_fact_that_was_never_saved(make):
    w = make()
    reply = w.ask("what is my name")
    assert "don't have your name saved" in reply and w.model.seen == []
    assert "Your name: Viishhnu" in w.ask("my name is viishhnu")  # the answer to that question is kept
    assert facts(w) == [("name", "Viishhnu")]


def test_a_one_word_answer_to_that_question(make):
    w = make()
    w.ask("who is my manager?")
    assert "Your manager: Sujeeth" in w.ask("sujeeth")
    w.ask("what is my name")
    w.ask("never mind")
    assert facts(w) == [("manager", "Sujeeth")]


def test_a_name_said_in_this_chat_is_still_known_here(make):
    w = make()
    w.ask("my name is viishhnu")
    assert w.ask("what is my name") == "Your name is Viishhnu."
    assert facts(w) == [] and len(w.model.seen) == 1  # known in this chat, not saved


def test_other_questions_about_me_stay_in_the_chat(make):
    w = make()
    for text in ("what is my horoscope", "what is my ip address", "who is my favourite actor"):
        w.ask(text)
    assert len(w.model.seen) == 3


def test_change_updates_only_what_is_saved(make):
    w = make()
    w.ask("change my manager to sujeeth")
    assert facts(w) == [] and len(w.model.seen) == 1
    w.ask("remember my manager is Ravi")
    assert "(it was Ravi)" in w.ask("change my manager name to sujeeth")
    assert facts(w) == [("manager", "Sujeeth")]


def test_a_document_uses_the_saved_names(make):
    req = DocRequest(action="write", format="txt", source="new", path="", title="Leave", filename="leave")
    w = make(intent="document", parser=Recorder(req), writer=Recorder(EMAIL))
    w.store.save(Fact("name", "Viishhnu"))
    w.store.save(Fact("manager", "Sujeeth"))
    w.ask("write a leave letter to my manager as a text file")
    [saved] = list((w.audit.path.parent / "assistant_workspace").rglob("leave.txt"))
    text = saved.read_text()
    assert "Dear Sujeeth," in text and "Viishhnu" in text and "[start date]" in text


def test_remember_that_after_a_change_that_was_not_a_memory_request(make):
    w = make()
    w.ask("set my name as viishhnu")  # nothing saved yet: could be about a text
    w.ask("remember that")
    assert facts(w) == [("name", "Viishhnu")]


def test_a_problem_gets_help_not_a_memory_note(make):
    w = make()
    w.model.responses = ["Which error do you see?"]
    assert w.ask("my code is broken") == "Which error do you see?"


# the 4B model answered "My name is Viishhnu." and three rambling sentences (laptop, 29 Dec 2026)
@pytest.mark.parametrize("question,answer", [
    ("what is my name", "Your name is Viishhnu."),
    ("What's my name?", "Your name is Viishhnu."),
    ("do you know my name", "Your name is Viishhnu."),
    ("who am i?", "Your name is Viishhnu."),
    ("who is my manager", "Your manager is Sujeeth."),
    ("what is my manager's name?", "Your manager is Sujeeth."),
    ("who is my vice president", "Your vice president is Sujeeth."),
    ("mera naam kya hai", "Aapka naam Viishhnu hai."),
    ("mera manager kaun hai", "Aapka manager Sujeeth hai."),
])
def test_a_question_about_a_saved_fact_is_answered_by_code(make, question, answer):
    w = make()
    w.ask("please keep my name as viishhnu and my manager/vice president name is sujeeth", "old")
    assert w.ask(question, "new") == answer
    assert w.model.seen == [] and w.routed == []


def test_what_was_said_last_in_this_chat_wins(make):
    w = make()
    w.store.save(Fact("manager", "Ravi"))
    w.ask("my manager is Sujeeth")
    assert w.ask("who is my manager") == "Your manager is Sujeeth."
    assert facts(w) == [("manager", "Ravi")]


def test_a_longer_question_still_goes_to_the_model(make):
    w = make()
    w.store.save(Fact("name", "Viishhnu"))
    w.ask("what is my name in Telugu script")
    w.ask("write a poem about my name")
    assert len(w.model.seen) == 2 and "your name is" in w.system.lower()  # told whose name it is


def test_what_was_saved_or_forgotten_later_in_the_chat_counts(make):
    w = make()
    w.ask("my manager is Ravi")
    w.ask("remember that my manager is Kumar")
    assert w.ask("who is my manager") == "Your manager is Kumar."
    w.ask("my name is viishhnu")
    w.ask("remember that")
    w.ask("forget my name")
    assert "don't have your name saved" in w.ask("what is my name")


def test_the_words_alone_are_not_a_question(make):
    w = make()
    w.store.save(Fact("name", "Viishhnu"))
    w.ask("my name")  # e.g. the answer to "Which name should I put in the letter?"
    assert len(w.model.seen) == 1
    assert w.ask("my name?") == "Your name is Viishhnu."


def test_asking_in_hindi_first_changes_nothing(make):
    w = make()
    w.store.save(Fact("name", "Viishhnu"))
    w.ask("mera naam kya hai")
    assert w.ask("who am i") == "Your name is Viishhnu."
    w.ask("mera naam kya hai")
    w.ask("remember that")
    assert facts(w)[0] == ("name", "Viishhnu") and "kya" not in str(facts(w)).lower()
