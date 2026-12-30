"""Looking closely at a picture: enlarged parts, and colours measured by code.

Seen with a screenshot of a graph calculator (30 Dec 2026): from the whole picture Gemma read one of five formulas, from an
enlarged third of it all five. And it named every colour wrongly (black, or red for all), so code measures them.
"""

from __future__ import annotations

import base64
import colorsys
import io
from collections import Counter
from pathlib import Path

from PIL import Image

from app.tools.pictures import CLEAR_SIZE

WIDE = 1.6           # a picture this much longer than high (or higher than long) is looked at in three parts
BIG = 1600           # a big square one in four
OVERLAP = 0.04       # of the long side, so that a line at the edge is whole in one part
MIN_ROWS = 3         # signs below each other that make a list


def open_picture(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def close_parts(im: Image.Image) -> list[Image.Image]:
    """The parts to look at one by one, from left to right or top to bottom; [] when once is enough."""
    w, h = im.size
    if max(w, h) >= WIDE * min(w, h):
        n, long = 3, max(w, h)
        cuts = [(max(0, round(long * (i / n - OVERLAP))), min(long, round(long * ((i + 1) / n + OVERLAP)))) for i in range(n)]
        return [im.crop((a, 0, b, h) if w > h else (0, a, w, b)) for a, b in cuts]
    if max(w, h) > BIG:
        x, y, dx, dy = w // 2, h // 2, round(w * OVERLAP), round(h * OVERLAP)
        return [im.crop(box) for box in ((0, 0, x + dx, y + dy), (x - dx, 0, w, y + dy), (0, y - dy, x + dx, h), (x - dx, y - dy, w, h))]
    return []


def part_for_model(part: Image.Image) -> str:
    """Enlarged to a size the model reads well (at most 5 times), as a data URL."""
    scale = min(5.0, CLEAR_SIZE / max(part.size))
    part = part.resize((max(1, round(part.width * scale)), max(1, round(part.height * scale))), Image.LANCZOS)
    out = io.BytesIO()
    part.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


# ---------------------------------------------------------------- colours
_HUES = ((15, "red"), (45, "orange"), (70, "yellow"), (170, "green"), (200, "cyan"), (255, "blue"), (320, "purple"), (345, "pink"), (361, "red"))


def colour_name(rgb: tuple[int, int, int]) -> str:
    """The name of a clear colour or black; "" for white, grey and pale ones."""
    hue, light, strength = colorsys.rgb_to_hls(*(v / 255 for v in rgb))
    if light < 0.18:
        return "black"
    if strength < 0.3 or light > 0.85:
        return ""
    return next(name for limit, name in _HUES if hue * 360 < limit)


def _runs(there: list[bool], gap: int) -> list[tuple[int, int]]:
    """Stretches of True (start, end), joined over at most `gap` False."""
    runs: list[tuple[int, int]] = []
    for i, yes in enumerate(there):
        if yes and runs and i - runs[-1][1] <= gap:
            runs[-1] = (runs[-1][0], i + 1)
        elif yes:
            runs.append((i, i + 1))
    return runs


def swatches(im: Image.Image, least: int = MIN_ROWS) -> list[str]:
    """The colours of the signs at the left of a list (a graph calculator, a legend), from top to bottom; [] when there
    is no such list. `least`: how many signs make a list; one or two are only believed when they fit the formulas."""
    return _signs(im, least)[0]


def list_crops(im: Image.Image, width: int) -> list[Image.Image]:
    """The list cut out more tightly, with and without its signs: the model reads each cut a little differently."""
    colours, right, blobs = _signs(im, 1)
    if not colours:
        return []
    row = max(b - a for a, b in blobs)
    bottom, width = min(im.height, blobs[-1][1] + row), min(im.width, max(width, right + 20))
    return [im.crop((0, 0, width, bottom)), im.crop((right + max(2, (right - 1) // 6), 0, width, bottom))]


def _signs(im: Image.Image, least: int) -> tuple[list[str], int, list[tuple[int, int]]]:
    """(the colours, where the column of signs ends, top and bottom of each)."""
    nothing: tuple[list[str], int, list[tuple[int, int]]] = ([], 0, [])
    side = im.crop((0, 0, max(1, im.width // 4), im.height))
    w, h = side.size
    pixels = side.load()
    names = [[colour_name(pixels[x, y]) for x in range(w)] for y in range(h)]
    colourful = [sum(1 for y in range(h) if names[y][x] not in ("", "black")) >= max(6, h // 40) for x in range(w)]
    columns = _runs(colourful, gap=2)
    if not columns:
        return nothing
    left, right = columns[0]  # the first column of signs; tick boxes further right don't count
    width = right - left
    filled = [sum(1 for x in range(left, right) if names[y][x]) >= 0.25 * width for y in range(h)]
    blobs = [(a, b) for a, b in _runs(filled, gap=max(2, width // 3)) if b - a >= max(4, width // 3)]
    if len(blobs) < least or max(b - a for a, b in blobs) > h / 4:
        return nothing
    usual = sorted(b - a for a, b in blobs)[len(blobs) // 2]
    found = []
    for top, bottom in blobs:
        a, b = top, bottom
        bar = ""
        if b - a > 1.6 * usual:  # the selected row has a coloured bar around its sign
            bar = _count(names, a, a + 2, left, right).most_common(1)[0][0]
            a, b = a + (b - a) // 3, b - (b - a) // 3
        seen = _count(names, a, b, left, right)
        total = sum(seen.values())
        clear = [c for c, n in seen.most_common() if c not in ("black", bar) and n >= (0.2 if bar else 0.3) * total]
        found.append(clear[0] if clear else bar or "black")
    return (found, right, blobs) if len(set(found)) > 1 or least < MIN_ROWS else nothing


def _count(names: list[list[str]], top: int, bottom: int, left: int, right: int) -> Counter:
    return Counter(names[y][x] for y in range(top, bottom) for x in range(left, right) if names[y][x])
