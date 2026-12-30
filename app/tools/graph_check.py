"""Does a formula fit the curve that is drawn? (no model)

The picture model misreads a formula now and then, and differently for each cut of the picture (30 Dec 2026):
√(x² + 2y²) = 10 for x² + 2y² = 10, x⁵ for x³, y'' for y. No cut was always right, but the picture has the answer in it: the right
formula passes through the pixels of its colour, and all of them at the same scale.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

from PIL import Image

from app.tools.graph_program import Item, read_item
from app.tools.picture_look import colour_name

Reading = tuple[str, str]   # (the line, the measured colour)
BIG = 800                   # longest side that is looked at pixel by pixel
SAMPLE = 90                 # pixels looked at for each colour
FEW = 25                    # fewer pixels say nothing
FITS = 0.5                  # share of a colour's pixels that must lie on its curves
_SCALES = [4 * 1.035**i for i in range(136)]  # pixels for one unit, from 4 to 415


def _smaller(im: Image.Image) -> Image.Image:
    k = BIG / max(im.size)
    return im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS) if k < 1 else im


def _dark(rgb: tuple[int, int, int]) -> int:
    return 255 * 3 - sum(rgb) if max(rgb) - min(rgb) < 45 else 0


def find_axes(im: Image.Image) -> tuple[float, float, int] | None:
    """(x of the vertical axis, y of the horizontal one, where the drawing begins at the left); None when there are none. In a
    picture that was made smaller an axis is spread over two rows, each lighter than a grid line: so neighbours are added."""
    if max(im.size) > BIG:
        found, back = find_axes(_smaller(im)), max(im.size) / BIG
        return None if found is None else (found[0] * back, found[1] * back, round(found[2] * back))
    w, h = im.size
    p = im.load()
    if w < 60 or h < 60:
        return None
    dark = [[_dark(p[x, y]) for x in range(w)] for y in range(h)]
    down = [sum(dark[y][x] for y in range(4, h - 4)) / (h - 8) for x in range(w)]

    def stands_out(sums: list[float]) -> tuple[float, float]:
        """(how dark, where) the darkest line is, against what is four pixels beside it."""
        def line(i: int) -> list[float]:
            beside = max(sums[i - 4], sums[i + 4])
            return [max(0.0, sums[i + k] - beside) for k in (-1, 0, 1)]
        at = max(range(6, len(sums) - 6), key=lambda i: sum(line(i)))
        parts = line(at)
        return sum(parts), at + (parts[2] - parts[0]) / (sum(parts) or 1)

    strong_x, ox = stands_out(down)
    begin = max(4, round(ox) - w // 4)
    across = [sum(dark[y][x] for x in range(begin, w - 4)) / (w - 4 - begin) for y in range(h)]
    strong_y, oy = stands_out(across)
    if min(strong_x, strong_y) < 60:
        return None
    left, row = round(ox), round(oy)
    there = [max(dark[row + k][x] for k in (-1, 0, 1)) > max(dark[row - 4][x], dark[row + 4][x]) + 30 for x in range(w)]
    while left > 12 and sum(there[left - 12:left]) >= 5:
        left -= 6
    return ox, oy, left


def _pixels(im: Image.Image, axes: tuple[float, float, int], colour: str) -> list[tuple[float, float]]:
    """Pixels of a colour in the drawing, relative to the origin, y upwards; at most SAMPLE, spread evenly."""
    ox, oy, left = axes
    p, (w, h) = im.load(), im.size
    if colour == "black":  # thin black lines are grey in a small picture; so are the axes
        found = [(x - ox, oy - y) for x in range(left + 2, w - 2) for y in range(4, h - 2)
                 if abs(x - ox) > 2 and abs(y - oy) > 2 and _dark(p[x, y]) > 330]
    else:
        found = [(x - ox, oy - y) for x in range(left + 2, w - 2) for y in range(4, h - 2) if colour_name(p[x, y]) == colour]
    step = max(1.0, len(found) / SAMPLE)
    return [found[int(i * step)] for i in range(int(len(found) / step))] if len(found) >= FEW else []


def _explained(item: Item, pixels: Sequence[tuple[float, float]], scale: float, near: float) -> int:
    """Which pixels lie on the curve (a bit for each), not further away than `near` pixels."""
    bits = 0
    if item.kind == "point":
        x, y = (float(n) * scale for n in item.point)
        if any(math.hypot(a - x, b - y) <= near + 3 for a, b in pixels):
            for i, (a, b) in enumerate(pixels):  # the dot and its label
                bits |= (abs(a - x) < 110 and abs(b - y) < 14) << i
        return bits
    f = item.value if item.kind == "curve" else (lambda x, y: y - item.value(x))
    h = 0.5 / scale
    for i, (a, b) in enumerate(pixels):
        x, y = a / scale, b / scale
        here = f(x, y)
        slope = math.hypot(f(x + h, y) - f(x - h, y), f(x, y + h) - f(x, y - h)) / (2 * h)
        if slope > 0 and abs(here) / slope * scale <= near:
            bits |= 1 << i
    return bits


def best_readings(im: Image.Image, rows: Sequence[Sequence[Reading]]) -> tuple[list[str], bool]:
    """For each row of the list its readings; (the ones that fit the drawing best, True when all of them fit)."""
    first = [row[0][0] for row in rows]
    im = _smaller(im)
    axes = find_axes(im)
    if axes is None or not rows:
        return first, False
    items = [[(line, item) for line in dict.fromkeys(line for line, _ in row) if (item := read_item(line)) is not None] for row in rows]
    colours = [row[0][1] for row in rows]
    pixels = {c: _pixels(im, axes, c) for c in dict.fromkeys(colours)}
    groups = {c: [i for i, other in enumerate(colours) if other == c and items[i]] for c in pixels if pixels[c]}

    def fit(scale: float, near: float) -> tuple[float, dict[int, tuple[str, bool]]]:
        """(how well everything fits, for each row its best reading and whether it is confirmed)."""
        total, chosen = 0.0, {}
        for colour, members in groups.items():
            found = [[(line, _explained(item, pixels[colour], scale, near)) for line, item in items[i]] for i in members]
            best, share = (), -1.0
            for combination in itertools.islice(itertools.product(*found), 200):
                together = 0
                for _, bits in combination:
                    together |= bits
                part = together.bit_count() / len(pixels[colour]) + 0.001 * sum(bits != 0 for _, bits in combination)
                if part > share + 1e-9:
                    best, share = combination, part
            total += share
            for i, (line, bits) in zip(members, best):
                chosen[i] = (line, share >= FITS and bits.bit_count() >= 0.08 * len(pixels[colour]))
        return total, chosen

    coarse = sorted(((fit(s, 3.5)[0], s) for s in _SCALES), reverse=True)[:4]
    fine = max((fit(s * (1 + k * 0.004), 1.8) for _, s in coarse for k in range(-6, 7)), key=lambda r: r[0], default=(0.0, {}))[1]
    return [fine[i][0] if i in fine else line for i, line in enumerate(first)], all(i in fine and fine[i][1] for i in range(len(rows)))
