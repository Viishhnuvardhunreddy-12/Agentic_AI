"""A second local model writes Telugu (29 Dec 2026): the default model can't, Gemma 4 can."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph.loops import CHECK_TELUGU
from app.graph.nodes import build_nodes
from app.graph.telugu import SecondModel, by_language, wants_telugu

LETTER = "ప్రియమైన రాహుల్,\n\nఆదివారం మా ఇంటికి భోజనానికి రా.\n\nనీ మిత్రుడు,\nవిష్ణు"


# ---------------------------------------------------------------- when Telugu is wanted
@pytest.mark.parametrize("text", [
    "write a letter to my friend in telugu asking to meet for dinner", "write a short letter in Telugu to Rahul as a PDF",
    "translate it to telugu", "email telugu lo rayi", "write a telugu poem about rain", "translate this from hindi to telugu",
    "నాకు ఒక లేఖ రాయండి", "దీన్ని తెలుగులో రాయి", "summarise report.pdf in telugu", "say good morning in simple Telugu",
])
def test_telugu_is_wanted(text):
    assert wants_telugu([HumanMessage(text)])


@pytest.mark.parametrize("text", [
    "write a letter to Rahul", "translate this telugu letter to english", "hindi me likho", "research telugu cinema",
    "tell me about the telugu language", "translate from telugu into hindi", "ఈ లేఖను ఇంగ్లీష్ లో రాయి in english", "ela unnavu",
])
def test_telugu_is_not_wanted(text):
    assert not wants_telugu([HumanMessage(text)])


def test_a_rewording_of_a_telugu_answer_stays_telugu():
    before = [HumanMessage("write a letter in telugu"), AIMessage(LETTER)]
    assert wants_telugu([*before, HumanMessage("make it shorter")])
    assert not wants_telugu([*before, HumanMessage("write it in english")])
    assert not wants_telugu([*before, HumanMessage("what is 12 times 7")])
    assert not wants_telugu([HumanMessage("write a letter"), AIMessage("Dear Rahul"), HumanMessage("make it shorter")])


def test_only_the_question_counts_not_the_file_or_the_web_page():
    page = "<source id=1>He acts in Telugu and Hindi films.</source>\n\nQuestion: who is Prabhas?\n\nAnswer from the sources above."
    assert not wants_telugu([HumanMessage(page)])
    assert wants_telugu([HumanMessage(page.replace("who is Prabhas?", "who is Prabhas? answer in telugu"))])
    document = f"<document>\n{LETTER}\n</document>\n\nRequest: change the day to Monday\n\nApply the request to the document above."
    assert wants_telugu([HumanMessage(document)])  # a Telugu document stays Telugu
    assert not wants_telugu([HumanMessage(document.replace("change the day to Monday", "translate it to English"))])


# ---------------------------------------------------------------- the second model
class Model(FakeListChatModel):
    seen: list = []
    broken: bool = False

    def _stream(self, messages, *a, **k):
        self.seen.append(messages)
        if self.broken:
            raise RuntimeError("out of memory")
        yield from super()._stream(messages, *a, **k)


def second(answer=LETTER, installed=("gemma4:e2b-it-qat",), broken=False, name="gemma4:e2b-it-qat"):
    model = Model(responses=[answer] * 5, seen=[], broken=broken)
    return SecondModel(name, lambda: set(installed), lambda **_k: model), model


def test_ready_only_when_installed():
    names: set[str] = set()
    m = SecondModel("gemma4:e2b-it-qat", lambda: names, lambda **_k: None)
    assert not m.ready() and "ollama pull gemma4:e2b-it-qat" in m.note()
    names.add("gemma4:e2b-it-qat")  # pulled while the app runs: used from the next message on
    assert m.ready() and m.note() == ""
    assert not SecondModel("", lambda: {"x"}, lambda **_k: None).ready()
    assert SecondModel("", lambda: {"x"}, lambda **_k: None).note() == CHECK_TELUGU  # switched off: no advert

    def down():
        raise OSError("no Ollama")
    assert not SecondModel("g", down, lambda **_k: None).ready()


def chat(main, telugu, text, **kw):
    node = build_nodes(main, None, telugu=telugu, **kw)["chat"]
    return node({"messages": [HumanMessage(text)]})["messages"][0].content


def test_the_chat_uses_it_for_telugu_only():
    main, (telugu, gemma) = Model(responses=["Hello."] * 3, seen=[]), second()
    assert chat(main, telugu, "write a letter to Rahul in telugu") == LETTER  # and no "please check" note
    assert len(gemma.seen) == 1 and main.seen == []
    assert chat(main, telugu, "hello") == "Hello." and len(gemma.seen) == 1


def test_without_it_the_first_model_answers_and_says_how_to_get_it():
    main, (telugu, gemma) = Model(responses=[LETTER], seen=[]), second(installed=())
    reply = chat(main, telugu, "write a letter to Rahul in telugu")
    assert reply.startswith(LETTER) and "ollama pull gemma4:e2b-it-qat" in reply and gemma.seen == []


def test_when_it_fails_the_first_model_answers():
    main, (telugu, _g) = Model(responses=[LETTER], seen=[]), second(broken=True)
    reply = chat(main, telugu, "write a letter to Rahul in telugu")
    assert reply.startswith(LETTER) and "check the Telugu" in reply


def test_the_user_sees_which_model_is_loading():
    from app.graph.live_reply import ReplyStream

    stream, notes = ReplyStream(), []
    stream.progress_listener = notes.append
    telugu, _ = second()
    chat(Model(responses=["x"], seen=[]), telugu, "write a letter in telugu", reply_stream=stream)
    assert notes == ["Writing in Telugu with gemma4:e2b-it-qat"]


def test_texts_are_written_by_the_model_for_their_language():
    telugu, _ = second()
    write = by_language(lambda _m: "first model", lambda _m: "second model", telugu)
    ask = lambda text: write([SystemMessage("s"), HumanMessage(text)])  # noqa: E731
    assert ask("write a letter in Telugu") == "second model" and ask("write a letter") == "first model"

    def broken(_m):
        raise RuntimeError("out of memory")
    assert by_language(lambda _m: "first model", broken, telugu)([HumanMessage("in telugu please")]) == "first model"
    missing, _ = second(installed=())
    assert by_language(lambda _m: "first model", broken, missing)([HumanMessage("in telugu please")]) == "first model"


def test_a_document_by_the_second_model_needs_no_warning(tmp_path):
    from app.agents.document_agent import DocRequest, DocumentAgent
    from app.security.audit import AuditLog
    from app.security.permissions import PathGuard
    from app.tools.document_tools import DocumentTools

    tools = DocumentTools(PathGuard(tmp_path, []), AuditLog(tmp_path / "a.jsonl"), tmp_path / "generated_documents")
    req = DocRequest(action="write", format="txt", source="new", path="", title="Letter", filename="letter")
    for installed, warned in ((("gemma4:e2b-it-qat",), False), ((), True)):
        telugu, _ = second(installed=installed)
        agent = DocumentAgent(tools, lambda _m: req, lambda _m: LETTER, None, None, telugu=telugu)
        reply = agent.handle({"messages": [HumanMessage("write a letter in Telugu to Rahul as a text file")]}, {})
        assert ("check the Telugu" in reply["messages"][0].content) == warned


# ---------------------------------------------------------------- settings
def test_the_real_app_is_wired(tmp_path, monkeypatch):
    from app import main
    from app.config import Settings

    s = Settings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs", workspace_dir=tmp_path / "ws", extra_roots=[], _env_file=None)
    assert s.telugu_model == "gemma4:e2b-it-qat" and s.model.startswith("qwen3")
    made = []

    def fake(settings, *, model=None, **_k):
        made.append(model or settings.model)
        return Model(responses=[LETTER if model else "Hello."] * 5, seen=[])
    monkeypatch.setattr(main, "make_chat_model", fake)
    for maker in ("make_llm_router", "make_llm_parser", "make_llm_table_writer", "make_llm_sheet_editor", "make_llm_query_maker"):
        monkeypatch.setattr(main, maker, lambda _llm: None)  # structured output needs a real model
    monkeypatch.setattr(main, "installed_models", lambda _s: {s.model, s.telugu_model})
    from langgraph.checkpoint.memory import InMemorySaver
    graph = main.build_assistant(s).graph(InMemorySaver())
    out = graph.invoke({"messages": [HumanMessage("write a letter to Rahul in telugu")]}, {"configurable": {"thread_id": "t"}})
    assert out["messages"][-1].content == LETTER and s.telugu_model in made


def test_the_second_model_is_told_to_write_everything_in_telugu():
    """The real Gemma 4 wrote "Dear [Manager's Name]" and "Thank you" around a Telugu text."""
    telugu, gemma = second()
    chat(Model(responses=["x"], seen=[]), telugu, "write a leave request in telugu")
    system = str(gemma.seen[0][0].content)
    assert "in Telugu script" in system and "Sunday = ఆదివారం" in system

    seen = []
    write = by_language(lambda _m: "first", lambda m: seen.append(m) or "second", telugu)
    write([SystemMessage("You write documents."), HumanMessage("a letter in telugu")])
    assert str(seen[0][0].content).startswith("You write documents.") and "in Telugu script" in seen[0][0].content


def test_the_language_of_the_answer_is_not_searched_for():
    from app.agents.research_agent import tidy_query

    assert tidy_query("nipah virus in telugu", "search the web for nipah virus and tell me in telugu") == "nipah virus"
    assert tidy_query("nipah virus Telugu", "explain the nipah virus news in Telugu") == "nipah virus"
    assert tidy_query("best movies in telugu", "search for the best movies in telugu") == "best movies in telugu"
