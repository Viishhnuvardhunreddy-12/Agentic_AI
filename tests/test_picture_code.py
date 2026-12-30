"""Code from a picture (30 Dec 2026). Laptop: "give me the python code to draw this" about a graph was refused; Gemma also read only one
of its five formulas and couldn't name the colours."""

from __future__ import annotations

import io

import pytest
from langchain_core.messages import HumanMessage
from PIL import Image, ImageDraw

from app.tools.picture_code import asks_for_code, code_notes, merge_copies, refuses, whole_numbers
from app.tools.picture_look import close_parts, colour_name, swatches
from app.tools.pictures import text_of
from tests.test_picture_agent import SEEN, Eyes, Kit, Reader

PANEL = "$x^2 + y^2 = 1$\n$3x^2 + 2xy + 3y^2 = 2$\n$3x^2 + 2xy + 3y^2 = 4$\n$y = x$\n$y = -x$"
MIDDLE = "$3x^2 + 2$\n$(0.7071, -0.7071)$\n$4$\n$3$"
RIGHT = "$(0.70711, -0.70711)$\n6"
COLOURS = ("red", "blue", "green", "purple", "black")
RGB = {"red": (220, 30, 30), "blue": (40, 90, 200), "green": (0, 150, 70), "purple": (120, 0, 200), "black": (0, 0, 0)}
CODE = "It draws the graph.\n\n```python\nimport numpy as np\n# x^2 + y^2 = 1\n# 3x^2 + 2xy + 3y^2 = 2\n# 3x^2 + 2xy + 3y^2 = 4\n# y = x\n# y = -x\n# (0.7071, -0.7071)\nprint(np.pi)\n```\n\nRun it with python."


def graph(width=1300, height=600) -> Image.Image:
    """Like a graph calculator: a list with a coloured sign for each formula, and the drawing."""
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    for i, colour in enumerate(COLOURS):
        y = 40 + i * 60
        d.ellipse((12, y - 11, 34, y + 11), fill=RGB[colour])
        for k in range(9):  # the text of the formula
            d.line((60 + k * 14, y - 6, 66 + k * 14, y + 6), fill="black", width=2)
    d.line((500, height, 1200, 0), fill=RGB["purple"], width=3)
    d.ellipse((750, 200, 950, 400), outline=RGB["red"], width=3)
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


# ---------------------------------------------------------------- what is asked
@pytest.mark.parametrize("asked, code", [
    ("give me the python code to draw this in the given image", True), ("write html for this login page", True), ("plot this in matplotlib", True),
    ("convert this to java", True), ("can you make a script that does this", True), ("python code", True), ("what does this code do?", False),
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
    assert reply == CODE and len(k.eyes.seen) == 3
    prompt = SEEN[-1][-1].content
    assert "$3x^2 + 2xy + 3y^2 = 4$ (green)" in prompt and "ia." not in prompt  # the useless text of the reader is gone
    assert "contour" in SEEN[-1][0].content and prompt.endswith("Task: give me the python code to draw this in the given image")
    assert notes[-2:] == ["Looking closely at 3 parts of the picture", "Writing the code"]
    assert "$y = -x$ (black)" in text_of(k.state["messages"][-1]) and "hard to read" not in reply


def test_formulas_without_a_measured_list_should_be_compared(kit):
    reply = ask(kit("$y = x$\n$y = 2x$", "$y = 3x$", ""), "give me the python code to draw this", Image.new("RGB", (1300, 600), "white"))
    assert "Please compare the formulas" in reply


def test_later_changes_to_the_code(kit):
    k = kit(PANEL, MIDDLE, RIGHT)
    ask(k, "give me the python code to draw this", graph())
    ask(k, "make the lines thicker")
    assert len(k.eyes.seen) == 3 and "import numpy" in str(SEEN[-1][1:-1]) and SEEN[-1][-1].content.endswith("Task: make the lines thicker")


def test_code_with_a_mistake_is_not_passed_off_as_right(kit):
    reply = ask(kit(PANEL, MIDDLE, RIGHT, code="Here:\n\n```python\nprint('a'\n```"), "give me the python code to draw this", graph())
    assert "mistake" in reply and "fix it" in reply


def test_a_formula_that_was_forgotten_is_named(kit):
    reply = ask(kit(PANEL, MIDDLE, RIGHT, code=CODE.replace("# 3x^2 + 2xy + 3y^2 = 4\n", "").replace("# 3x^2 + 2xy + 3y^2 = 2\n", "")),
                "give me the python code to draw this", graph())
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
