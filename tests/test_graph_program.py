"""Programs for a graph, written by code (app/tools/graph_program.py). Laptop, 30 Dec 2026: "give me the c code for the above image to plot"
gave Python with a formula missing, two colours swapped and the cubic drawn as vertical lines. The 4B model can't do it even with
perfect input, so the programs are compiled and run here and what they draw is compared with the formulas."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import types

import pytest

from app.tools.graph_program import Look, graph_program, look_of, read_graph, read_item, view

LAPTOP = "$x^2 + 2y^2 = 10$ (red)\n$11x^3 - 2x + 1.9$ (blue)\n$x^2 + y^2 = 9$ (green)"
FIRST = ("$x^2 + y^2 = 1$ (red)\n$3x^2 + 2xy + 3y^2 = 2$ (blue)\n$3x^2 + 2xy + 3y^2 = 4$ (green)\n$y = x$ (purple)\n$y = -x$ (black)\n"
         "$(0.70711, -0.70711)$ (blue)\n$(-0.70711, 0.70711)$ (purple)")


# ---------------------------------------------------------------- reading a formula
@pytest.mark.parametrize("line, kind, at, value", [
    ("$11x^3 - 2x + 1.9$", "function", (1, 0), 10.9), ("$y = 11x^3 - 2x + 1.9$ (blue)", "function", (1, 0), 10.9),
    ("f(x) = 2x + 1", "function", (3, 0), 7), ("$x^2 + 2y^2 = 10$", "curve", (2, 1), -4), ("x = 3", "curve", (5, 9), 2),
    (r"$y = \frac{1}{2}x^{2}$", "function", (4, 0), 8), (r"$y = \sin(2x) + \cos x$", "function", (0, 0), 1), (r"y = \sin^2 x", "function", (math.pi / 2, 0), 1),
    (r"$y = \sqrt{x} \cdot 3$", "function", (4, 0), 6), ("y = -x^2", "function", (3, 0), -9), ("y = 2^{-x}", "function", (1, 0), 0.5),
    (r"y = e^{x}", "function", (0, 0), 1), (r"y = \ln(x)", "function", (1, 0), 0), ("y = |x - 2|", "function", (0, 0), 2), ("y = x²", "function", (3, 0), 9),
    (r"\frac{x^2}{4} + \frac{y^2}{9} = 1", "curve", (2, 3), 1), ("y = 2(x+1)(x-1)", "function", (2, 0), 6), ("y = 1/2x", "function", (4, 0), 2),
    ("y = 3", "function", (7, 0), 3), (r"y = \pi x", "function", (1, 0), math.pi), (r"y=\left(x-1\right)^{2}", "function", (3, 0), 4)])
def test_formulas_are_understood(line, kind, at, value):
    item = read_item(line)
    assert item.kind == kind and item.value(*at) == pytest.approx(value)


@pytest.mark.parametrize("line", ["6", "-179", "x", "y", "Label", "$x^2 + y^2$", "y < 2x", "$y = ax + b$", "y =", "Total 5", "max", "", "$3x^2 +$", "y = x {0 < x < 2}",
                                  "y = (x", "9" * 400, "y = " + "(" * 90 + "x"])
def test_what_is_no_formula(line):
    assert read_item(line) is None


def test_points_and_colours():
    p = read_item("$(-0.70711, 0.70711)$ (purple)")
    assert (p.kind, p.point, p.colour) == ("point", ("-0.70711", "0.70711"), "purple")
    assert read_item("y = x").colour == "" and read_item(LAPTOP.split("\n")[1]).assumed and not read_item("y = x").assumed


def test_a_graph_needs_every_line():
    assert [i.colour for i in read_graph(LAPTOP)] == ["red", "blue", "green"]
    assert read_graph("$y = x$\n6\n5\n4") and len(read_graph("$y = x$\n6\n5\n4")) == 1  # axis numbers
    assert read_graph("$y = x$\n$y < 3$") == [] == read_graph("Login\nEmail")  # not all understood: the model has to do it


@pytest.mark.parametrize("text, limit", [(LAPTOP, 4), (FIRST, 2), ("y = \\sin(x)", 10), ("x^2 + y^2 = 400", 25), ("y = x^2 + 30", 50), ("(3, 40)", 50), ("xy = 1", 10)])
def test_the_view_shows_everything(text, limit):
    assert view(read_graph(text)) == limit


# ---------------------------------------------------------------- C and C++
def drawn(tmp_path, text, language="C"):
    compiler = {"C": "gcc", "C++": "g++"}[language]
    if not shutil.which(compiler):
        pytest.skip(f"no {compiler}")
    source = tmp_path / ("graph.c" if language == "C" else "graph.cpp")
    source.write_text(graph_program(read_graph(text), language), encoding="utf-8")
    subprocess.run([compiler, "-Wall", "-Wextra", "-Werror", str(source), "-o", str(tmp_path / "graph"), "-lm"], check=True, capture_output=True)
    subprocess.run([str(tmp_path / "graph")], check=True, cwd=tmp_path, timeout=20, capture_output=True)
    svg = (tmp_path / "graph.svg").read_text(encoding="utf-8")
    import xml.dom.minidom
    xml.dom.minidom.parseString(svg)
    limit, size = view(read_graph(text)), 800
    paths = {}
    for colour, d in re.findall(r'<path[^>]*stroke="(\w+)"[^>]* d="([^"]*)"', svg):
        points = [(float(a) / size * 2 * limit - limit, limit - float(b) / size * 2 * limit) for a, b in re.findall(r"(-?[\d.]+) (-?[\d.]+)", d)]
        paths.setdefault(colour, []).extend(points)
    return svg, paths, limit


@pytest.mark.parametrize("language", ["C", "C++"])
def test_the_c_program_draws_the_laptop_graph(tmp_path, language):
    svg, paths, limit = drawn(tmp_path, LAPTOP, language)
    assert set(paths) == {"red", "blue", "green"}
    assert all(abs(x * x + 2 * y * y - 10) < 0.1 for x, y in paths["red"]) and all(abs(x * x + y * y - 9) < 0.1 for x, y in paths["green"])
    for colour in ("red", "green"):  # all the way round
        assert {(x > 0, y > 0) for x, y in paths[colour]} == {(a, b) for a in (True, False) for b in (True, False)}
    inside = [(x, y) for x, y in paths["blue"] if abs(y) < limit]
    assert len(inside) > 50 and all(abs(11 * x**3 - 2 * x + 1.9 - y) < 0.05 for x, y in inside)
    assert "x² + 2y² = 10" in svg and "11x³ - 2x + 1.9" in svg


def test_points_are_drawn_with_their_colours(tmp_path):
    svg, paths, _ = drawn(tmp_path, FIRST)
    assert set(paths) == {"red", "blue", "green", "purple", "black"} and svg.count("<circle") == 2 and ">(0.70711, -0.70711)<" in svg


def test_a_gap_is_not_bridged(tmp_path):
    _, paths, limit = drawn(tmp_path, "$y = \\frac{1}{x}$ (red)")
    assert all(abs(x * y - 1) < 0.1 for x, y in paths["red"] if abs(y) < limit)


# ---------------------------------------------------------------- Java and the browser
CURVES = {"red": lambda x, y: x * x + 2 * y * y - 10, "green": lambda x, y: x * x + y * y - 9, "blue": lambda x, y: y - (11 * x**3 - 2 * x + 1.9)}


def on_the_curves(pixels, limit=4, size=800):
    """Each coloured pixel is next to a place where its formula is 0."""
    near = 3 * 2 * limit / size
    for colour, places in pixels.items():
        f = CURVES[colour]
        assert len(places) > 300, colour
        for i, j in places[::7]:
            x, y = -limit + i * 2 * limit / size, limit - j * 2 * limit / size
            around = [f(x + a * near, y + b * near) for a in (-1, 0, 1) for b in (-1, 0, 1)]
            assert min(around) <= 0 <= max(around), (colour, x, y)
    for colour in ("red", "green"):  # all the way round
        assert {(i > size / 2, j > size / 2) for i, j in pixels[colour]} == {(a, b) for a in (True, False) for b in (True, False)}


def test_the_java_program_draws_the_laptop_graph(tmp_path):
    if not shutil.which("javac"):
        pytest.skip("no java")
    (tmp_path / "Graph.java").write_text(graph_program(read_graph(LAPTOP + "\n(1, 1) (purple)\n$y = \\sin(x)$"), "Java"), encoding="utf-8")
    subprocess.run(["javac", "-encoding", "utf-8", "Graph.java"], check=True, cwd=tmp_path, capture_output=True)
    subprocess.run(["java", "-Djava.awt.headless=true", "Graph"], check=True, cwd=tmp_path, capture_output=True, timeout=60)
    from PIL import Image
    im = Image.open(tmp_path / "graph.png").convert("RGB")
    want = {(255, 0, 0): "red", (0, 128, 0): "green"}
    pixels = {"red": [], "green": []}
    for j in range(100, 800):  # below the names of the formulas
        for i in range(800):
            if (name := want.get(im.getpixel((i, j)))):
                pixels[name].append((i, j))
    on_the_curves(pixels)


def test_the_browser_program_draws_the_laptop_graph(tmp_path):
    if not shutil.which("node"):
        pytest.skip("no node")
    import json
    page = graph_program(read_graph(LAPTOP + "\n(1, 1) (purple)"), "JavaScript")
    script = re.search(r"<script>(.*)</script>", page, re.S)[1]
    fake = """const seen = {}; const ctx = new Proxy({}, {get: (t, k) => k in t ? t[k] : k === "fillRect" ? (x, y) => (seen[t.fillStyle] ??= []).push([x, y]) : () => {},
      set: (t, k, v) => (t[k] = v, true)}); const document = {getElementById: () => ({width: 800, height: 800, getContext: () => ctx})};"""
    out = subprocess.run(["node", "-e", fake + script + "; console.log(JSON.stringify(seen))"], check=True, capture_output=True, text=True, timeout=30)
    seen = json.loads(out.stdout)
    on_the_curves({c: [(x + 1.25, y + 1.25) for x, y in seen[c]] for c in ("red", "green", "blue")})
    assert len(seen["purple"]) == 1


# ---------------------------------------------------------------- Python
class Axes:
    def __init__(self):
        self.contours, self.plots = [], []

    def contour(self, x, y, f, levels, colors, **_):
        self.contours.append((x, y, f, levels, colors))

    def plot(self, x, y, *a, **k):
        self.plots.append((x, y, a, k))

    def __getattr__(self, _name):
        return lambda *a, **k: None


def test_the_python_program_draws_the_laptop_graph(monkeypatch):
    np = pytest.importorskip("numpy")
    axes = Axes()
    plt = types.ModuleType("matplotlib.pyplot")
    plt.subplots, plt.show = lambda *a, **k: (None, axes), lambda: None
    package = types.ModuleType("matplotlib")
    package.pyplot = plt
    monkeypatch.setitem(sys.modules, "matplotlib", package)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", plt)
    program = graph_program(read_graph(LAPTOP), "Python")
    exec(compile(program, "graph.py", "exec"), {})
    (x, y, f, levels, red), (_, _, g, _, green) = axes.contours
    assert np.allclose(f, x**2 + 2 * y**2 - 10) and np.allclose(g, x**2 + y**2 - 9) and (red, green, levels) == ("red", "green", [0])
    x, y, _, how = next(p for p in axes.plots if p[3].get("color") == "blue" and len(p[0]))
    there = ~np.isnan(y)
    assert np.allclose(y[there], 11 * x[there]**3 - 2 * x[there] + 1.9) and there.sum() > 50


def test_nothing_from_the_picture_can_break_out_of_the_program():
    for language in ("Python", "C"):
        program = graph_program(read_graph('$y = x$ (red)\n$y = \\sin(x)$'), language)
        assert "\\sin" not in program
    assert read_item('y = x"); system("ls') is None and read_item("y = x */ int") is None


@pytest.mark.parametrize("language", ["Python", "C", "C++", "Java", "HTML"])
def test_the_look_can_be_changed_and_is_found_again(language):
    items = read_graph(LAPTOP)
    plain, changed = graph_program(items, language), graph_program(items, language, Look(limit=7.5, width=4.0))
    assert look_of(plain) == Look(limit=4, width=2.5) and look_of(changed) == Look(limit=7.5, width=4.0) and plain != changed
    assert graph_program(items, language, look_of(plain)) == plain  # so a change starts from the last program
    assert look_of("print(1)") is None


def test_a_changed_c_program_still_compiles(tmp_path):
    if not shutil.which("gcc"):
        pytest.skip("no gcc")
    (tmp_path / "graph.c").write_text(graph_program(read_graph(FIRST), "C", Look(limit=0.5, width=1)), encoding="utf-8")
    subprocess.run(["gcc", "-Wall", "-Wextra", "-Werror", "graph.c", "-o", "graph", "-lm"], check=True, cwd=tmp_path, capture_output=True)


def test_only_languages_it_knows():
    assert graph_program(read_graph(LAPTOP), "COBOL") == ""
