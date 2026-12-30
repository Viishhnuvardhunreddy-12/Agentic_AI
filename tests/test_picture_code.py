"""Code from a picture (30 Dec 2026). Laptop: "give me the python code to draw this" about a graph was refused; Gemma also read only one
of its five formulas and couldn't name the colours."""

from __future__ import annotations

import io
import math

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image, ImageDraw

from app.tools.graph_program import Look, look_of
from app.tools.picture_code import asks_for_code, code_notes, language_for, merge_copies, only_the_drawing, refuses, wanted_language, whole_numbers, wished_look, without_counting
from app.tools.picture_look import close_parts, colour_name, swatches
from app.tools.pictures import picture_of, text_of
from tests.test_graph_check import CIRCLE, ELLIPSE, drawing
from tests.test_graph_check import CUBIC as CUBIC_CURVE
from tests.test_picture_agent import SEEN, Eyes, Kit, Reader

PANEL = "$x^2 + y^2 = 1$\n$3x^2 + 2xy + 3y^2 = 2$\n$3x^2 + 2xy + 3y^2 = 4$\n$y = x$\n$y = -x$"
MIDDLE = "$3x^2 + 2$\n$(0.7071, -0.7071)$\n$4$\n$3$"
RIGHT = "$(0.70711, -0.70711)$\n6"
COLOURS = ("red", "blue", "green", "purple", "black")
RGB = {"red": (220, 30, 30), "blue": (40, 90, 200), "green": (0, 150, 70), "purple": (120, 0, 200), "black": (0, 0, 0)}
CODE = "It draws the graph.\n\n```python\nimport numpy as np\n# x^2 + y^2 = 1\n# 3x^2 + 2xy + 3y^2 = 2\n# 3x^2 + 2xy + 3y^2 = 4\n# y = x\n# y = -x\n# (0.7071, -0.7071)\nprint(np.pi)\n```\n\nRun it with python."


def tilted(k):
    """3x^2 + 2xy + 3y^2 = k"""
    a, b = math.sqrt(k / 8), math.sqrt(k / 4)
    return lambda t: (a * math.cos(t) + b * math.sin(t), a * math.cos(t) - b * math.sin(t))


ROUND = 2 * math.pi
LINES = [("purple", lambda t: (t, t), -4, 4), ("black", lambda t: (t, -t), -4, 4)]
CURVES = [("red", lambda t: (math.cos(t), math.sin(t)), 0, ROUND), ("blue", tilted(2), 0, ROUND), ("green", tilted(4), 0, ROUND), *LINES]
CUBIC_CURVES = [ELLIPSE, CUBIC_CURVE, CIRCLE, *LINES]


def graph(curves=CURVES, scale=150) -> Image.Image:
    """Like a graph calculator: a list with a coloured sign for each formula, and the drawing."""
    im = drawing(curves, scale, (1300, 600), (800, 300), left=300)
    d = ImageDraw.Draw(im)
    for i, colour in enumerate(COLOURS):
        y = 40 + i * 60
        d.ellipse((12, y - 11, 34, y + 11), fill=RGB[colour])
        for k in range(9):  # the text of the formula
            d.line((60 + k * 14, y - 6, 66 + k * 14, y + 6), fill="black", width=2)
    return im


def png(im) -> bytes:
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


# ---------------------------------------------------------------- looking closely
def test_a_wide_picture_is_looked_at_in_parts():
    parts = close_parts(graph())
    assert len(parts) == 3 and all(p.height == 600 and 430 < p.width < 540 for p in parts)
    assert len(close_parts(Image.new("RGB", (500, 1200)))) == 3 and len(close_parts(Image.new("RGB", (2400, 2000)))) == 4
    assert close_parts(Image.new("RGB", (800, 700))) == []  # small and square: once is enough


@pytest.mark.parametrize("name", COLOURS)
def test_colour_names(name):
    assert colour_name(RGB[name]) == name and colour_name((255, 255, 255)) == colour_name((200, 200, 205)) == ""


def test_the_colours_of_a_list_are_measured():
    assert swatches(close_parts(graph())[0]) == list(COLOURS)


def test_a_sign_with_a_tick_and_the_selected_row():
    im = graph()
    d = ImageDraw.Draw(im)
    d.line((14, 282, 21, 288, 32, 272), fill="white", width=4)  # the black sign, ticked
    d.rectangle((0, 130, 40, 190), fill=RGB["purple"])          # a bar around the green one
    d.ellipse((12, 149, 34, 171), fill=RGB["green"])
    assert swatches(close_parts(im)[0]) == list(COLOURS)


@pytest.mark.parametrize("im", [Image.new("RGB", (600, 400), "white"), close_parts(graph())[2]])
def test_no_list_of_colours(im):
    assert swatches(im) == []


def test_a_page_of_black_text_has_no_colours():
    im = Image.new("RGB", (600, 400), "white")
    d = ImageDraw.Draw(im)
    for y in range(20, 380, 30):
        d.rectangle((20, y, 400, y + 10), fill="black")
    assert swatches(im) == []


def test_the_parts_are_put_together():
    merged = merge_copies([PANEL, MIDDLE, RIGHT], [list(COLOURS), [], []])
    assert merged.split("\n") == ["$x^2 + y^2 = 1$ (red)", "$3x^2 + 2xy + 3y^2 = 2$ (blue)", "$3x^2 + 2xy + 3y^2 = 4$ (green)", "$y = x$ (purple)",
                                  "$y = -x$ (black)", "$(0.7071, -0.7071)$"]  # no half formula, no axis numbers, no point twice


def test_formulas_the_model_invented_for_the_drawing_are_left_out():
    """The real model, asked to copy the part with only the curves, wrote two lines that aren't in the picture."""
    merged = merge_copies([PANEL, "$y = -x + 1$\n$y = 2x + 1$\n$(1, 2)$", "$y = 2x + 3$"], [list(COLOURS), [], []])
    assert merged.count("\n") == 4 and "+ 1" not in merged and "(1, 2)" not in merged
    assert "(1, 2)" in merge_copies([PANEL, "$(1, 2)$"], [list(COLOURS), []], "graph\n(1, 2) A")  # the text reader saw it too


def test_without_a_measured_list_the_formulas_stay():
    assert merge_copies(["$y = x$\n$y = 2x$", "$y = 3x$"], [[], []]).count("=") == 3


def test_shortened_numbers_are_completed_from_the_text_reader():
    read = "(-0.70711. -0.70711)\n3.14159 3.14162"
    assert whole_numbers("$(0.7071, -0.7071)$ and 3.141, 0.5", read) == "$(0.70711, -0.70711)$ and 3.141, 0.5"


def test_colours_are_only_used_when_they_fit():
    assert "(" not in merge_copies([PANEL], [["red", "blue"]])


def test_ordinary_text_keeps_its_lines():
    assert merge_copies(["Login\nEmail\nPassword 1", "Password 1\nSign in"], [[], []]) == "Login\nEmail\nPassword 1\nSign in"


def test_a_formula_without_an_equals_sign_counts():
    """The laptop: 11x^3 - 2x + 1.9 has none, so the colours were dropped and the axis numbers stayed."""
    lines = merge_copies([CUBIC, "6\n5\n4\n3"], [list(COLOURS), []]).split("\n")
    assert lines[1] == "$11x^3 - 2x + 1.9$ (blue)" and len(lines) == 5


def test_counting_is_left_out():
    """The model went on counting along the axis: 6, 5, 4, ... -179."""
    assert without_counting("$y = x$\n" + "\n".join(map(str, range(6, -180, -1)))) == "$y = x$"
    assert without_counting("Rice\n385\n296\n164\n112\n957") == "Rice\n385\n296\n164\n112\n957"


# ---------------------------------------------------------------- what is asked
@pytest.mark.parametrize("asked, language", [
    ("give me the c code for the above image to plot", "C"), ("write it in c", "C"), ("c++ code", "C++"), ("cpp program please", "C++"), ("C# code", "C#"),
    ("python code", "Python"), ("draw this with matplotlib", "Python"), ("html for this page", "HTML"), ("give me the javascript", "JavaScript"),
    ("java program", "Java"), ("give me the code", ""), ("convert this to c", ""), ("what is vitamin c", "")])
def test_which_language(asked, language):
    assert wanted_language(asked) == language


@pytest.mark.parametrize("asked, code", [
    ("give me the python code to draw this in the given image", True), ("write html for this login page", True), ("plot this in matplotlib", True),
    ("convert this to java", True), ("give me the c code for the above image to plot", True), ("write this in c", True), ("convert this to c", False), ("can you make a script that does this", True), ("python code", True), ("what does this code do?", False),
    ("what is the bar code number", False), ("what is the total?", False), ("explain this", False), ("what is the pin code of the shop?", False)])
def test_when_code_is_wanted(asked, code):
    assert asks_for_code(asked) is code


@pytest.mark.parametrize("text, no", [
    ("I cannot provide you with the Python code to draw the image. I can only answer questions about the content of the picture.", True),
    ("I'm unable to write a story based on this picture.", True), ("The picture doesn't show a price.", False), ("I can see a red car.", False),
    ("You cannot park here, says the sign.", False)])
def test_a_refusal_is_recognised(text, no):
    assert refuses(text) is no


# ---------------------------------------------------------------- the whole way
@pytest.fixture
def kit(tmp_path):
    SEEN.clear()

    def make(*answers, code=CODE, reader=None):
        k = Kit(tmp_path, Eyes(*answers), reader or Reader("ia.\ny | J", 64))
        k.teacher.responses = [code] * 5
        return k
    return make


def ask(k, text, im=None):
    from app.tools.pictures import picture_message
    message = picture_message(text, k.store.add(png(im))) if im is not None else HumanMessage(text)
    k.state = k.graph.invoke({"messages": [message]}, {"configurable": {"thread_id": "t"}})
    return k.state["messages"][-1].content


def test_the_laptop_request(kit):
    k, notes = kit(PANEL, MIDDLE, RIGHT), []
    k.stream.progress_listener = notes.append
    reply = ask(k, "give me the python code to draw this in the given image", graph())
    assert "```python" in reply and reply.count("ax.contour(") == 3 and 'colors="green"' in reply and "python3 graph.py" in reply
    assert len(k.eyes.seen) == 1 and not SEEN  # the list is complete: no look at the drawing, no second model
    assert notes[-1] == "Looking closely at the picture" and "hard to read" not in reply
    assert "$y = -x$ (black)" in text_of(k.state["messages"][-1])


CUBIC = "$x^2 + 2y^2 = 10$\n$11x^3 - 2x + 1.9$\n$x^2 + y^2 = 9$\n$y = x$\n$y = -x$"


@pytest.mark.parametrize("asked", ["give me the c code for the above image to plot", "write a C program for this graph", "code this in c", "c program bana do"])
def test_c_is_c(kit, asked):
    k = kit(CUBIC, *["6\n5\n4\n3\n2\n1\n0\n-1"] * 2)
    reply = ask(k, asked, graph(CUBIC_CURVES, 60))
    assert "```c\n#include" in reply and "gcc" in reply and "python" not in reply.lower() and not SEEN
    assert "11x³ - 2x + 1.9" in reply and "as y = 11x³ - 2x + 1.9" in reply  # says how it was read
    assert "$11x^3 - 2x + 1.9$ (blue)" in text_of(k.state["messages"][-1])


WRONG = CUBIC.replace("$x^2 + 2y^2 = 10$", "$\\sqrt{x^2 + 2y^2} = 10$")  # the real model, 30 Dec 2026


def test_a_misread_formula_is_read_again_and_the_drawing_decides(kit):
    k = kit(WRONG, CUBIC.replace("x^3", "x^5"))
    reply = ask(k, "give me the c code", graph(CUBIC_CURVES, 60))
    assert len(k.eyes.seen) == 2 and "x² + 2y² = 10" in reply and "11x³" in reply and "√" not in reply and "compare" not in reply


def test_what_the_drawing_does_not_confirm_is_said(kit):
    k = kit(WRONG, WRONG, WRONG)
    assert "Please compare the formulas" in ask(k, "give me the c code", graph(CUBIC_CURVES, 60)) and len(k.eyes.seen) == 3


def test_the_same_graph_in_another_language(kit):
    k = kit(PANEL)
    ask(k, "give me the python code to draw this", graph())
    assert "```c\n" in ask(k, "now in c") and "```java" in ask(k, "same thing in java") and "```cpp" in ask(k, "now in c++") and "```c\n" in ask(k, "I need the c code") and len(k.eyes.seen) == 1


def test_a_wish_goes_to_the_model_with_a_correct_program(kit):
    k = kit(PANEL)
    assert ask(k, "give me the python code to draw this with dashed lines and a title", graph()) == CODE
    prompt = SEEN[-1][-1].content
    assert "ax.contour(X, Y, 3*X**2 + 2*X*Y + 3*Y**2 - 4" in prompt and "dashed lines" in prompt.rsplit("Task:", 1)[1]


def test_other_languages_get_a_correct_program_to_translate(kit):
    k = kit(PANEL, code="```go\npackage main\n```")
    reply = ask(k, "give me the golang code to draw this", graph())
    assert reply.startswith("```go") and "I can't check a program in Go" in reply and "now in java" in reply  # the real model's didn't compile
    prompt = SEEN[-1][-1].content
    assert "public class Graph" in prompt and "3.0*x*x + 2.0*x*y + 3.0*y*y - 4.0" in prompt and prompt.endswith("Write the program in Go.")


@pytest.mark.parametrize("language", ["python", "c", "java", "html"])
def test_simple_changes_are_made_by_code(kit, language):
    k = kit(PANEL)
    ask(k, f"give me the {language} code to draw this", graph())
    thick = ask(k, "make the lines thicker and draw the axes from -4 to 4")
    assert look_of(thick) == Look(limit=4, width=4.5) and f"```{language}" in thick and not SEEN
    assert look_of(ask(k, "zoom out please")) == Look(limit=8, width=4.5)  # the thicker lines stay
    assert look_of(ask(k, "thinner lines")) == Look(limit=8, width=2.5) and len(k.eyes.seen) == 1


@pytest.mark.parametrize("asked, look", [
    ("draw this", Look()), ("make the lines a bit thicker", Look(width=4.5)), ("axes from -10 to 10", Look(limit=10)), ("x and y range -2.5 to 2.5", Look(limit=2.5)),
    ("with thin lines", Look(width=1.4)), ("axes from 0 to 10", None), ("with a title", None), ("dashed lines", None), ("add y = x^2", None), ("fix it", None)])
def test_what_code_can_change(asked, look):
    assert wished_look(asked, Look()) == look


def test_the_language_of_an_ordinary_program(kit):
    k = kit("A form with two fields.", reader=Reader("Login\nEmail\nPassword", 95), code="```html\n<form></form>\n```")
    ask(k, "write html for this login page", Image.new("RGB", (800, 700), "white"))
    assert SEEN[-1][-1].content.endswith("Write the program in HTML.")


def test_a_chat_with_a_badly_read_picture_is_read_again(kit):
    k = kit(CUBIC)
    from app.tools.pictures import picture_message
    old = picture_message("give me the c code", k.store.add(png(graph(CUBIC_CURVES, 60))), "$x^2 + 2y^2 = 10$\n" + "\n".join(map(str, range(6, -60, -1))), copied=True)
    k.graph.update_state({"configurable": {"thread_id": "t"}}, {"messages": [old, AIMessage("```python\n1\n```", additional_kwargs={"picture": picture_of(old)})]})
    reply = ask(k, "give me the c code")
    assert len(k.eyes.seen) == 1 and "11x³ - 2x + 1.9" in reply and 'blue' in reply


def test_formulas_without_a_measured_list_should_be_compared(kit):
    reply = ask(kit("$y = x$\n$y = 2x$", "$y = 3x$", ""), "give me the python code to draw this", Image.new("RGB", (1300, 600), "white"))
    assert "Please compare the formulas" in reply


def test_later_changes_to_the_code(kit):
    """The chat has the program and the text of the picture, and it can also answer when this was misjudged."""
    k = kit(PANEL, MIDDLE, RIGHT)
    ask(k, "give me the python code to draw this", graph())
    assert ask(k, "make the lines thicker and add a title") == "chat answer" and k.state["intent"] == "chat"
    assert len(k.eyes.seen) == 1 and "import numpy" in str(SEEN[-1]) and "$3x^2 + 2xy + 3y^2 = 4$ (green)" in str(SEEN[-1]).replace("\\\\", "\\")


@pytest.mark.parametrize("text, only", [("give me the pyhton code", True), ("draw this", True), ("how do i compile it", False), ("use of pointers in c", False),
                                        ("the java code for the printing fibonacci series", False), ("plot a sine wave", False)])
def test_what_is_only_the_drawing(text, only):
    assert only_the_drawing(text) is only


def test_code_with_a_mistake_is_not_passed_off_as_right(kit):
    reply = ask(kit(PANEL, MIDDLE, RIGHT, code="Here:\n\n```python\nprint('a'\n```"), "give me the python code to draw this with dashed lines and a title", graph())
    assert "mistake" in reply and "fix it" in reply


def test_a_formula_that_was_forgotten_is_named(kit):
    reply = ask(kit(PANEL, MIDDLE, RIGHT, code=CODE.replace("# 3x^2 + 2xy + 3y^2 = 4\n", "").replace("# 3x^2 + 2xy + 3y^2 = 2\n", "")),
                "give me the python code to draw this with dashed lines and a title", graph())
    assert "3x² + 2xy + 3y² = 2" in reply and "add" in reply


def test_what_the_notes_look_at():
    assert code_notes(CODE, PANEL) == [] == code_notes("```python\nZ = 3*X**2 + 2*X*Y + 3*Y**2\nplt.contour(X, Y, X**2 + Y**2, levels=[1])\ny = x; y = -x\n```", PANEL)
    assert code_notes("```html\n<p>\n```", "Login") == []


def test_when_the_picture_model_refuses_the_first_model_does_it(kit):
    k = kit("I cannot translate this text. I can only answer questions about the picture.", reader=Reader("Bonjour tout le monde", 95))
    k.teacher.responses = ["Hello everyone."]
    assert ask(k, "translate this", Image.new("RGB", (300, 200), "white")) == "Hello everyone."


def test_without_the_picture_model_code_is_written_from_the_text(kit):
    k = kit(reader=Reader("Login\nEmail\nPassword", 95))
    k.eyes.installed = False
    k.teacher.responses = ["```html\n<form></form>\n```"]
    reply = ask(k, "write html for this login page", graph())
    assert "<form>" in reply and "Email" in SEEN[-1][-1].content and "ollama pull" in reply


@pytest.mark.parametrize("text, last, language", [("now in c", "```python\nx\n```", "C"), ("now in c", "It is 74 F.", ""), ("what is 100 f in c", "```python\nx\n```", ""), ("in c++", "```c\nx\n```", "C++")])
def test_c_right_after_a_program(text, last, language):
    assert language_for(text, last) == language
