"""The drawing decides which reading of a formula is right (app/tools/graph_check.py). The wrong readings are the real model's, 30 Dec 2026."""

from __future__ import annotations

import math

import pytest
from PIL import Image, ImageDraw

from app.tools.graph_check import best_readings, find_axes

RGB = {"red": (200, 30, 30), "blue": (40, 80, 200), "green": (0, 140, 60), "purple": (130, 0, 190), "black": (0, 0, 0)}
RIGHT = [("$x^2 + 2y^2 = 10$", "red"), ("$11x^3 - 2x + 1.9$", "blue"), ("$x^2 + y^2 = 9$", "green")]


def drawing(curves, scale=23.0, size=(660, 330), origin=(420, 170), labels=(), left=175) -> Image.Image:
    """A graph calculator's picture: a white list at the left, grid, axes, curves (functions t -> x, y)."""
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    ox, oy = origin
    for k in range(-30, 31):
        for x in [ox + k * scale]:
            if x > left:
                d.line((x, 0, x, size[1]), fill=(225, 225, 225))
        d.line((left, oy + k * scale, size[0], oy + k * scale), fill=(225, 225, 225))
    d.line((left, oy, size[0], oy), fill=(110, 110, 110))
    d.line((ox, 0, ox, size[1]), fill=(110, 110, 110))
    for colour, curve, start, end in curves:
        points = [(ox + x * scale, oy - y * scale) for x, y in (curve(start + (end - start) * i / 900) for i in range(901))]
        d.line([p for p in points if -400 < p[1] < 800], fill=RGB[colour], width=2)
    for colour, x, y, text in labels:
        px, py = ox + x * scale, oy - y * scale
        d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=RGB[colour])
        d.text((px + 6, py - 5), text, fill=RGB[colour])
    for x in range(left):  # nothing of the curves over the list
        d.line((x, 0, x, size[1]), fill="white")
    return im


ELLIPSE = ("red", lambda t: (math.sqrt(10) * math.cos(t), math.sqrt(5) * math.sin(t)), 0, 2 * math.pi)
CUBIC = ("blue", lambda t: (t, 11 * t**3 - 2 * t + 1.9), -1.2, 1.2)
CIRCLE = ("green", lambda t: (3 * math.cos(t), 3 * math.sin(t)), 0, 2 * math.pi)


def test_the_axes_are_found():
    assert find_axes(drawing([ELLIPSE, CUBIC, CIRCLE]))[:2] == pytest.approx((420, 170), abs=0.3) and 170 <= find_axes(drawing([CIRCLE]))[2] <= 180
    assert find_axes(Image.new("RGB", (600, 300), "white")) is None


@pytest.mark.parametrize("scale", [23.0, 41.0])
def test_a_right_reading_is_confirmed(scale):
    chosen, sure = best_readings(drawing([ELLIPSE, CUBIC, CIRCLE], scale), [[(f, c)] for f, c in RIGHT])
    assert sure and chosen == [f for f, _ in RIGHT]


@pytest.mark.parametrize("row, wrong", [(0, "$\\sqrt{x^2 + 2y^2} = 10$"), (1, "$11x^5 - 2x + 1.9$"), (2, "$x^2 + y^2 = 8$"), (0, "$x^2 + 2y^2 = 16$"), (1, "$y''  = -x$"),
                                        (1, "$11x^3 - 2ax + 19$")])
def test_the_drawing_picks_the_right_one(row, wrong):
    im = drawing([ELLIPSE, CUBIC, CIRCLE])
    readings = [[(f, c)] for f, c in RIGHT]
    readings[row] = [(wrong, RIGHT[row][1])]
    assert best_readings(im, readings)[1] is False  # alone it isn't believed
    readings[row] = [(wrong, RIGHT[row][1]), RIGHT[row]]
    chosen, sure = best_readings(im, readings)
    assert sure and chosen == [f for f, _ in RIGHT]


def test_curves_points_and_labels_of_one_colour():
    half = math.sqrt(0.5)
    im = drawing([("blue", lambda t: (math.cos(t), math.sin(t)), 0, 2 * math.pi), ("purple", lambda t: (t, t), -8, 8), ("black", lambda t: (t, -t), -8, 8)], scale=70,
                 labels=[("blue", half, -half, "(0.70711, -0.70711)"), ("purple", -1.5, 1, "(-1.5, 1)")])
    rows = [[("$x^2 + y^2 = 1$", "blue")], [("$y = x$", "purple")], [("$y = -x$", "black")], [("$(0.70711, -0.70711)$", "blue")], [("$(-1.5, 1)$", "purple")]]
    assert best_readings(im, rows) == ([r[0][0] for r in rows], True)
    rows[4] = [("$(1.5, 1)$", "purple")]
    assert best_readings(im, rows)[1] is False


def test_a_picture_that_was_made_smaller():
    im = drawing([ELLIPSE, CUBIC, CIRCLE], 40, (1200, 600), (780, 311)).resize((640, 320), Image.LANCZOS)
    assert best_readings(im, [[(f, c)] for f, c in RIGHT])[1] and not best_readings(im, [[("$x^2 + 2y^2 = 14$", "red")], *([r] for r in RIGHT[1:])])[1]


def test_without_axes_nothing_is_confirmed():
    assert best_readings(Image.new("RGB", (600, 300), "white"), [[("$y = x$", "red")]]) == (["$y = x$"], False)
