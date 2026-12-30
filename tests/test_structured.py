"""Structured answers: formulas stay whole and keep their LaTeX, every place shows them in its own way (30 Dec 2026)."""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.graph.history import fit_history
from app.graph.layout import LAYOUT, TidyMath, open_formula
from app.graph.live_reply import LiveReply
from app.graph.loops import goes_in_circles
from app.graph.nodes import CHAT_SYSTEM_PROMPT, build_nodes
from app.terminal_text import TerminalText
from app.tools.document_tools import parse_markdown, render_text
from app.tools.plain_math import for_document
from app.voice.text_to_speech import speakable

# from the laptop: the matrices arrived as "begin{bmatrix} ... x \\ y \end{bmatrix} 0 \\ 0", without "=" and brackets
MATRIX = r"""We can write this in matrix form as:

$$
\begin{bmatrix}
6 - 2\lambda & 2 \\
2 & 6 - 2\lambda
\end{bmatrix}
\begin{bmatrix}
x \\ y
\end{bmatrix}
=
\begin{bmatrix}
0 \\ 0
\end{bmatrix}
$$

For a non-trivial solution the determinant must be zero."""


def live(text, edit=None, size=7):
    got: list[str] = []
    reply = LiveReply(got.append, edit)
    for i in range(0, len(text), size):
        reply.feed(text[i:i + size])
    reply.finish()
    assert "".join(got).strip() == reply.text
    return reply.text, got


# ---------------------------------------------------------------- whole formulas
def test_a_matrix_arrives_whole():
    text, pieces = live(MATRIX, TidyMath("solve step by step"))
    assert text == MATRIX
    assert sum("bmatrix" in p for p in pieces) == 1  # never half a formula on the screen


def test_a_formula_may_come_again():
    steps = "First:\n$$\nx^2 = 4 + 0\n$$\nWe check it again:\n$$\nx^2 = 4 + 0\n$$\nSo x = 2 or x = -2.\nSo x = 2 or x = -2."
    assert live(steps)[0].count("x^2 = 4 + 0") == 2


def test_repeated_lines_of_code_and_tables_stay():
    code = "```python\nif a:\n    return result_a\nif b:\n    return result_a\n```\n| Name | Works |\n|---|---|\n| Yes, always | on |\n| Yes, always | on |"
    assert live(code)[0] == code


def test_repeated_sentences_are_still_dropped():
    assert live("I like green tea. I like green tea. Bye.")[0] == "I like green tea. Bye."


def test_an_unfinished_formula_is_not_held_back_for_ever():
    text, pieces = live("$$\n" + "x + 1\n" * 900)
    assert len(pieces) > 1 and len(text) > 4000


@pytest.mark.parametrize("text, unfinished", [
    ("$$\nx = 1", True), ("$$\nx = 1\n$$", False), (r"\[ x", True), (r"\begin{pmatrix} 1", True), (r"\begin{pmatrix} 1 \end{pmatrix}", False),
    ("It costs $5. And", False), ("`$$` is a sign", False), ("plain", False)])
def test_when_a_formula_is_unfinished(text, unfinished):
    assert open_formula(text) is unfinished


# ---------------------------------------------------------------- one way to write formulas
@pytest.mark.parametrize("written, kept", [
    (r"\(x^2\) and \[y = 1\]", "$x^2$ and $$y = 1$$"), ("$ 6x + 2y = 2x $", "$6x + 2y = 2x$"), ("so $ f(x, y) $ is $ 4 $.", "so $f(x, y)$ is $4$."),
    ("It costs $ 5 and $ 10.", "It costs $ 5 and $ 10."), (r"so \lambda = 4 here", "so λ = 4 here"),
    ("It costs $5 and $10.", "It costs $5 and $10."), ("$$\nx = 1\n$$", "$$\nx = 1\n$$"), (r"`\lambda` is code", r"`\lambda` is code"),
    (r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}", r"$$\begin{pmatrix} 1 \\ 2 \end{pmatrix}$$"), (r"C:\new\times", r"C:\new\times")])
def test_formulas_are_written_in_one_way(written, kept):
    assert TidyMath("")(written) == kept


def test_the_chat_keeps_latex_for_the_page():
    graph = build_nodes(FakeListChatModel(responses=[MATRIX]), lambda m: None)
    reply = graph["chat"]({"messages": [HumanMessage("write it as a matrix")]})["messages"][0].content
    assert reply == MATRIX


# ---------------------------------------------------------------- shown in the terminal, spoken, in documents
def test_the_terminal_shows_signs_and_bold():
    show = TerminalText(bold=True)
    assert show("## Step 1\n") == "\033[1mStep 1\033[0m\n" and show("The **root** is $x^2$.") == "The \033[1mroot\033[0m is x²."
    plain = TerminalText(bold=False)
    assert plain("## Step 1\nThe **root**: $$\nx^2 = 4\n$$") == "Step 1\nThe root: x² = 4"
    assert "".join(map(plain, ["```\n", "a = '**x** $y^2$'\n", "```\n"])) == "```\na = '**x** $y^2$'\n```\n"


def test_speech_leaves_out_signs_code_and_tables():
    said = speakable("## Step 1: Solve it\nSo $\\lambda = 4$.\n```\nx = 1\n```\n| a | b |\n|---|---|\n| 1 | 2 |\n**Done.**")
    assert said == "Step 1: Solve it. So λ = 4. Done."


def test_documents_get_signs_and_keep_their_lines():
    md = "# Page\n\n1. Start\n\n$$\nx^2 = 4 \\\\\nx = 2\n$$\n\n2. End with $\\lambda$"
    text = render_text(parse_markdown(for_document(md)))
    assert "x² = 4\nx = 2" in text and "2. End with λ" in text and "$" not in text


# ---------------------------------------------------------------- prompts and length
def test_the_layout_is_in_the_prompts():
    from app.agents.document_agent import READ_PROMPT
    from app.agents.picture_agent import MATHS_PROMPT
    from app.agents.research_agent import ANSWER_PROMPT
    assert LAYOUT in CHAT_SYSTEM_PROMPT and "LaTeX" in LAYOUT and "one or two" in LAYOUT
    for prompt in (CHAT_SYSTEM_PROMPT, MATHS_PROMPT, READ_PROMPT, ANSWER_PROMPT):
        assert "##" in prompt and "read aloud" not in prompt and "not LaTeX" not in prompt


def test_long_answers_fit():
    from app.config import Settings
    s = Settings(_env_file=None)
    assert s.chat_max_tokens >= 1200 and s.chat_writing_max_tokens >= s.chat_max_tokens


def test_the_conversation_is_cut_to_what_fits():
    history = [m for i in range(10) for m in (HumanMessage(f"question {i}"), AIMessage(f"answer {i} " + "word " * 800))]
    kept = fit_history([*history, HumanMessage("and now?")], 3000)
    assert kept[-1].content == "and now?" and 3 <= len(kept) < 8 and isinstance(kept[0], HumanMessage)
    assert fit_history([HumanMessage("x" * 90000)], 100)[0].content  # the question itself always stays
    telugu = fit_history([HumanMessage("a"), AIMessage("అ" * 2500), HumanMessage("b")], 2000)
    assert [m.content for m in telugu] == ["b"]  # Telugu takes several times more room


def test_matrices_are_no_loop():
    assert not goes_in_circles("$$\n\\begin{bmatrix} 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\end{bmatrix}\n$$\n" * 3)
    assert goes_in_circles("I like tea. " * 8)


def test_a_system_prompt_exists():
    assert SystemMessage(CHAT_SYSTEM_PROMPT)
