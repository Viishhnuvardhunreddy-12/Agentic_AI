"""A small model can go round in circles; that text must not be saved or shown (29 Dec 2026).

The real qwen3:4b, asked for a Telugu letter, wrote the same two words until its output cap."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage

from app.agents.document_agent import make_llm_text_writer
from app.graph.loops import WentInCircles, goes_in_circles
from app.graph.nodes import build_nodes

LOOP = "రాహులు గారు హెచ్చు స్థాయిలో ఉన్నారు. మనం చాలా సమయం " + "కొంచెం సమయం " * 40
SAME_SENTENCES = "స్పష్టమైన పత్రం ఇచ్చాను. మీకు సహాయం చేస్తున్నాను.\n\n" * 6


# 1,500 tokens (four minutes in the cloud) of this went into a PDF before the rule for whole sentences
REAL = ("ఈ లెటర్ మీకు మీ సమయం మరియు స్థానం గురించి చెప్పడానికి ఉంటుంది. మీరు చేసిన పనులు మరియు మీ ప్రయత్నాలు నాకు చాలా "
        "ప్రభావం కలిగించాయి. మీ సహాయం మరియు సమర్పణ నాకు చాలా సహాయపడింది. మీరు చేసిన పనులు నాకు సంతోషంగా ఉన్నాయి.\n\n"
        + "స్వాగతం పొందారు రాహులు, మీకు సమయం మరియు స్థానం గురించి ఎంతో ప్రభావం కలిగించాయి.  \n\n" * 3)


@pytest.mark.parametrize("text", [LOOP, SAME_SENTENCES, REAL, "very very very very very very very very very good " * 3,
                                  "I like tea. " * 8])
def test_circles(text):
    assert goes_in_circles(text)


@pytest.mark.parametrize("text", [
    "Dear Rahul,\n\nPlease join us for dinner on Sunday with your family.\n\nYours,\nViishhnu",
    "No, no, no! That is not what I meant.", "ha ha ha ha", "",
    "| Name | Marks |\n|---|---|\n" + "".join(f"| Student {i} | 50 |\n" for i in range(30)),
    "Happy birthday to you,\nHappy birthday to you,\nHappy birthday, dear Rahul,\nHappy birthday to you!",
    "- Yes\n- No\n- Yes\n- No\n- Yes\n- No\n- Yes\n- No",
    "ప్రియమైన రాహుల్, నువ్వు ఎలా ఉన్నావు? మేము ఇక్కడ బాగున్నాము. ఆదివారం మా ఇంటికి భోజనానికి రా. మీ కుటుంబాన్ని కూడా తీసుకురా.",
    "प्रिय राहुल, आप कैसे हैं? हम यहाँ ठीक हैं। रविवार को हमारे घर खाने पर आइए। परिवार को भी साथ लाइए।",
])
def test_not_circles(text):
    assert not goes_in_circles(text)


class Slow(FakeListChatModel):
    """Counts how much was written before the reader stopped it."""

    written: list = []

    def _stream(self, *a, **k):
        for chunk in super()._stream(*a, **k):
            self.written.append(1)
            yield chunk


def test_the_document_writer_stops_early():
    model = Slow(responses=[LOOP * 20], written=[])
    with pytest.raises(WentInCircles):
        make_llm_text_writer(model)([HumanMessage("write a letter in Telugu")])
    assert len(model.written) < len(LOOP) * 3  # not the whole thing
    assert make_llm_text_writer(Slow(responses=["Dear Rahul"], written=[]))([HumanMessage("x")]) == "Dear Rahul"


def test_the_chat_stops_and_says_so():
    model = Slow(responses=["నమస్తే! " + LOOP * 20], written=[])
    reply = build_nodes(model, None)["chat"]({"messages": [HumanMessage("write a letter in telugu")]})
    text = reply["messages"][0].content
    assert "కొంచెం సమయం కొంచెం సమయం కొంచెం" not in text and "repeating" in text and "Telugu" in text
    assert len(model.written) < len(LOOP) * 3


def test_no_file_from_a_text_that_goes_in_circles(tmp_path):
    from langchain_core.messages import AIMessage  # noqa: F401
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agents.document_agent import DocRequest, DocumentAgent
    from app.graph.routing import RouteDecision
    from app.graph.workflow import build_graph
    from app.security.audit import AuditLog
    from app.security.permissions import PathGuard
    from app.tools.document_tools import DocumentTools

    tools = DocumentTools(PathGuard(tmp_path, []), AuditLog(tmp_path / "a.jsonl"), tmp_path / "generated_documents")
    req = DocRequest(action="write", format="pdf", source="new", path="", title="Letter", filename="letter")
    agent = DocumentAgent(tools, lambda _m: req, make_llm_text_writer(Slow(responses=[LOOP * 5], written=[])), None, None)
    graph = build_graph(FakeListChatModel(responses=["x"]), lambda _m: RouteDecision(reason="t", intent="document"),
                        InMemorySaver(), document_agent=agent)
    out = graph.invoke({"messages": [HumanMessage("write a letter in Telugu to Rahul as a PDF")]},
                       {"configurable": {"thread_id": "t"}})["messages"][-1].content
    assert tools.own_documents() == [] and "didn't make a file" in out and "Telugu" in out
