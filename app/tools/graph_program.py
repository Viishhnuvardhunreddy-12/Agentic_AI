"""A program that draws a graph, written by code from the formulas read in a picture (no model).

Seen on the laptop (30 Dec 2026): the 4B model gave Python for "the c code", forgot a formula and drew 11x³ - 2x + 1.9 as vertical
lines; with perfect input its C program still drew a quarter of the circle, upside down. So each formula is read here
into a small tree, and the program is written from the tree. Only what is understood completely is used: text from a
picture never gets into a program as it is.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.tools.plain_math import plain_math

Node = tuple  # ("num", "1.9"), ("var", "x"), ("const", "pi"), ("neg", a), ("+", a, b), ("fn", "sin", a)

MAX_FORMULA = 200
MAX_ITEMS = 30
_FUNCTIONS = ("arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sin", "cos", "tan", "sec", "csc", "cot", "sqrt", "exp", "log", "abs", "ln")
_PLAIN = {r"\cdot": "*", r"\times": "*", r"\div": "/", "×": "*", "·": "*", "÷": "/", "−": "-", "–": "-", "²": "^2", "³": "^3", "π": r"\pi ",
          r"\left": "", r"\right": "", r"\,": " ", r"\;": " ", r"\!": "", r"\ ": " ", r"\dfrac": r"\frac", r"\tfrac": r"\frac"}
_TOKEN = re.compile(r"\s*(?:(?P<num>\d+(?:\.\d+)?|\.\d+)|\\?(?P<fn>" + "|".join(_FUNCTIONS) + r")(?![A-Za-z]*\{)|\\(?P<cmd>[A-Za-z]+)|(?P<letter>[A-Za-z])|(?P<sign>[-+*/^(){}\[\]|]))")


class NotUnderstood(ValueError):
    """Something in the formula isn't known here."""


class _Reader:
    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str]] = []
        at = 0
        while at < len(text.rstrip()):
            m = _TOKEN.match(text, at)
            if m is None:
                raise NotUnderstood(text[at:at + 5])
            self.tokens.append((m.lastgroup or "", m[m.lastgroup or 0].strip()))
            at = m.end()
        self.at = self.bars = 0

    def peek(self) -> tuple[str, str]:
        return self.tokens[self.at] if self.at < len(self.tokens) else ("", "")

    def take(self, sign: str = "") -> tuple[str, str]:
        token = self.peek()
        if not token[0] or sign and token[1] != sign:
            raise NotUnderstood(f"expected {sign or 'more'}")
        self.at += 1
        return token

    def whole(self) -> Node:
        node = self.sum()
        if self.peek()[0]:
            raise NotUnderstood(self.peek()[1])
        return node

    def sum(self) -> Node:
        node = self.product()
        while self.peek()[1] in ("+", "-"):
            node = (self.take()[1], node, self.product())
        return node

    def product(self) -> Node:
        node = self.signed()
        while True:
            kind, text = self.peek()
            if text in ("*", "/"):
                self.take()
                node = (text, node, self.signed())
            elif self.starts_a_factor(kind, text):  # 2xy
                node = ("*", node, self.power())
            else:
                return node

    def starts_a_factor(self, kind: str, text: str) -> bool:
        return kind in ("num", "fn", "cmd", "letter") or text == "(" or text == "|" and not self.bars

    def signed(self) -> Node:
        if self.peek()[1] == "-":
            self.take()
            return ("neg", self.signed())
        if self.peek()[1] == "+":
            self.take()
        return self.power()

    def power(self) -> Node:
        base = self.atom()
        if self.peek()[1] == "^":
            self.take()
            return _power(base, self.exponent())
        return base

    def exponent(self) -> Node:
        return self.group("{", "}") if self.peek()[1] == "{" else ("neg", self.atom()) if self.peek()[1] == "-" and self.take() else self.power()

    def group(self, opening: str, closing: str) -> Node:
        self.take(opening)
        bars, self.bars = self.bars, 0
        node = self.sum()
        self.bars = bars
        self.take(closing)
        return node

    def atom(self) -> Node:
        kind, text = self.peek()
        if text == "(":
            return self.group("(", ")")
        if text == "|":
            self.take()
            self.bars += 1
            node = self.sum()
            self.bars -= 1
            self.take("|")
            return ("fn", "abs", node)
        self.take()
        if kind == "num":
            return ("num", text)
        if kind == "letter" and text in "xy":
            return ("var", text)
        if kind == "letter" and text == "e" and self.peek()[1] == "^":
            return ("const", "e")
        if kind == "cmd" and text == "pi":
            return ("const", "pi")
        if kind == "cmd" and text == "frac":
            return ("/", self.group("{", "}"), self.group("{", "}"))
        if kind == "cmd" and text == "sqrt" or kind == "fn" and text == "sqrt":
            return self.root()
        if kind == "fn":
            return self.function(text)
        raise NotUnderstood(text)

    def root(self) -> Node:
        degree: Node = ("num", "2")
        if self.peek()[1] == "[":
            degree = self.group("[", "]")
        inside = self.group("{", "}") if self.peek()[1] == "{" else self.group("(", ")")
        return ("fn", "sqrt", inside) if degree == ("num", "2") else _power(inside, ("/", ("num", "1"), degree))

    def function(self, name: str) -> Node:
        power = None
        if self.peek()[1] == "^":  # sin^2 x
            self.take()
            power = self.exponent()
            if power == ("neg", ("num", "1")):
                raise NotUnderstood("inverse")
        if self.peek()[1] in "({" and self.peek()[1]:
            inside = self.group("(", ")") if self.peek()[1] == "(" else self.group("{", "}")
        else:  # sin 2x
            inside = self.power()
            while self.starts_a_factor(*self.peek()) and self.peek()[0] != "fn":
                inside = ("*", inside, self.power())
        node: Node = ("fn", name, inside)
        if name in ("sec", "csc", "cot"):
            node = ("/", ("num", "1"), ("fn", {"sec": "cos", "csc": "sin", "cot": "tan"}[name], inside))
        return node if power is None else _power(node, power)


def _power(base: Node, exponent: Node) -> Node:
    return ("fn", "cbrt", base) if exponent == ("/", ("num", "1"), ("num", "3")) else ("^", base, exponent)


# ---------------------------------------------------------------- values
_VALUE: dict[str, Callable[[float], float]] = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "arcsin": math.asin, "arccos": math.acos, "arctan": math.atan, "sinh": math.sinh, "cosh": math.cosh,
    "tanh": math.tanh, "sqrt": math.sqrt, "exp": math.exp, "log": math.log10, "ln": math.log, "abs": abs, "cbrt": math.cbrt}


def _value(node: Node, x: float, y: float) -> float:
    kind = node[0]
    if kind == "num":
        return float(node[1])
    if kind == "var":
        return x if node[1] == "x" else y
    if kind == "const":
        return math.pi if node[1] == "pi" else math.e
    if kind == "neg":
        return -_value(node[1], x, y)
    if kind == "fn":
        return _VALUE[node[1]](_value(node[2], x, y))
    a, b = _value(node[1], x, y), _value(node[2], x, y)
    if kind == "^":
        return math.pow(a, b)
    return a + b if kind == "+" else a - b if kind == "-" else a * b if kind == "*" else a / b


def _uses(node: Node, name: str) -> bool:
    return node == ("var", name) or any(isinstance(part, tuple) and _uses(part, name) for part in node[1:])


# ---------------------------------------------------------------- one line of the list
@dataclass(frozen=True)
class Item:
    kind: str                       # "function": y = tree; "curve": tree = 0; "point"
    shown: str                      # as people write it: x² + 2y² = 10
    colour: str = ""
    tree: Node = ()
    point: tuple[str, str] = ("", "")
    assumed: bool = False           # "y =" wasn't there

    def value(self, x: float, y: float = 0.0) -> float:
        """y of a function, or the left side minus the right side of a curve; nan where there is none."""
        try:
            return _value(self.tree, x, y)
        except (ValueError, OverflowError, ZeroDivisionError):
            return math.nan


_NUMBER = r"\s*([-−+]?\s*\d+(?:\.\d+)?)\s*"
_POINT = re.compile(rf"\({_NUMBER},{_NUMBER}\)")
_COLOUR = re.compile(r"\s*\(([a-z]+)\)\s*$")


def _tidy(line: str) -> str:
    line = line.replace("$", " ").strip().removeprefix("\\(").removesuffix("\\)")
    for sign, plain in _PLAIN.items():
        line = line.replace(sign, plain) if not sign.isascii() or not sign[-1].isalpha() else re.sub(re.escape(sign) + r"(?![A-Za-z])", lambda _: plain, line)
    return re.sub(r"\\(?:operatorname|mathrm)\s*\{(\w+)\}", r"\\\1 ", line).strip()


def read_item(line: str) -> Item | None:
    """A formula or point from a list, with its colour in brackets at the end; None when it isn't understood completely."""
    colour = ""
    if (m := _COLOUR.search(line)) and m[1] not in ("x", "y"):
        colour, line = m[1], line[:m.start()]
    if not line.strip() or len(line) > MAX_FORMULA:
        return None
    text, shown = _tidy(line), re.sub(r"\s+", " ", plain_math(line).replace("$", "")).strip()
    if m := _POINT.fullmatch(text):
        point = tuple(re.sub(r"\s", "", n).replace("−", "-").removeprefix("+") for n in m.groups())
        return Item("point", f"({point[0]}, {point[1]})", colour, point=point)
    text = re.sub(r"^\s*[a-hA-H]\s*\(\s*x\s*\)\s*=", "y =", text)
    left, equals, right = text.partition("=")
    try:
        if not equals:
            tree = _Reader(left).whole()
            if tree[0] == "var" or not _uses(tree, "x") or _uses(tree, "y"):
                return None
            return Item("function", shown, colour, tree, assumed=True)
        a, b = _Reader(left).whole(), _Reader(right).whole()
    except (NotUnderstood, RecursionError):
        return None
    for one, other in ((a, b), (b, a)):
        if one == ("var", "y") and not _uses(other, "y"):
            return Item("function", shown, colour, other)
    if not any(_uses(side, v) for side in (a, b) for v in "xy"):
        return None
    return Item("curve", shown, colour, a if b == ("num", "0") else ("-", a, b))


def read_graph(text: str) -> list[Item]:
    """The formulas and points of a graph. [] when a line isn't understood: then a program from here would lack something."""
    items = []
    for line in filter(str.strip, text.splitlines()):
        item = read_item(line)
        if item is not None:
            items.append(item)
        elif not re.fullmatch(r"[\s$]*[-−]?\d+(?:\.\d+)?[\s$]*", line):  # a number at an axis
            return []
    return items if len(items) <= MAX_ITEMS else []


# ---------------------------------------------------------------- how much of it to show
_LIMITS = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000)


def _reach(item: Item) -> tuple[float, bool]:
    """(how far from the middle it reaches, True) for a closed curve; (how near it comes, False) for one without an end."""
    nearest = math.inf
    for r in (2.5, 10, 40, 160, 640):
        step, found = r / 30, []
        grid = [[item.value(i * step, j * step) for j in range(-30, 31)] for i in range(-30, 31)]
        for i in range(61):
            for j in range(61):
                for di, dj in ((1, 0), (0, 1)):
                    if i + di > 60 or j + dj > 60:
                        continue
                    a, b = grid[i][j], grid[i + di][j + dj]
                    if (a < 0) != (b < 0) and math.isfinite(a) and math.isfinite(b):
                        t = a / (a - b)
                        found.append(max(abs(i - 30 + di * t), abs(j - 30 + dj * t)) * step)
        if found:
            if max(found) < 0.9 * r:
                return max(found), True
            nearest = min(nearest, min(found))
    return (0.0 if nearest == math.inf else nearest), False


def view(items: Sequence[Item]) -> int:
    """The axes go from -view to view: all closed curves and points are whole, and every other curve can be seen."""
    closed, near = [], [0.0]
    for item in items:
        if item.kind == "point":
            closed.append(max(abs(float(n)) for n in item.point))
        elif item.kind == "function":
            there = [max(abs(x / 10), abs(y)) for x in range(-100, 101) if math.isfinite(y := item.value(x / 10))]
            near.append(min(there, default=0.0))
        else:
            reach, is_closed = _reach(item)
            (closed if is_closed else near).append(reach)
    need = max([1.25 * r for r in closed] + [1.5 * r for r in near] + ([] if any(closed) else [10]))
    return next((n for n in _LIMITS if n >= need), _LIMITS[-1])


def _grid_step(limit: float) -> float:
    return next((s for s in (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if limit / s <= 5), limit / 5)


# ---------------------------------------------------------------- the formula in a programming language
def _python(node: Node, names: dict[str, str]) -> tuple[str, int]:
    """(text, how strongly it binds): 1 sum, 2 product, 4 power, 5 name or number."""
    kind = node[0]
    if kind == "num":
        return node[1], 5
    if kind == "var":
        return names[node[1]], 5
    if kind == "const":
        return f"np.{node[1]}", 5
    if kind == "neg":
        return "-" + _in(_python(node[1], names), 2), 1
    if kind == "fn":
        name = {"ln": "log", "log": "log10"}.get(node[1], node[1])
        return f"np.{name}({_python(node[2], names)[0]})", 5
    a, b = _python(node[1], names), _python(node[2], names)
    if kind == "^":
        return f"{_in(a, 5)}**{_in(b, 4)}", 4
    return _binary(kind, a, b)


def _c(node: Node, names: dict[str, str], maths: str = "") -> tuple[str, int]:
    """C; with `maths` = "Math." also Java and JavaScript."""
    kind = node[0]
    if kind == "num":
        return node[1] if "." in node[1] else f"{node[1]}.0", 5  # 1/2 would be 0 in C
    if kind == "var":
        return names[node[1]], 5
    if kind == "const":
        return ("3.14159265358979" if node[1] == "pi" else "2.71828182845905"), 5
    if kind == "neg":
        return "-" + _in(_c(node[1], names, maths), 2), 1
    if kind == "fn":
        name = maths + {"ln": "log", "log": "log10", "abs": "abs" if maths else "fabs", "arcsin": "asin", "arccos": "acos", "arctan": "atan"}.get(node[1], node[1])
        return f"{name}({_c(node[2], names, maths)[0]})", 5
    a, b = _c(node[1], names, maths), _c(node[2], names, maths)
    if kind == "^":
        if node[1][0] == "var" and node[2] in (("num", "2"), ("num", "3")):
            return "*".join([a[0]] * int(node[2][1])), 2
        return f"{maths}pow({a[0]}, {b[0]})", 5
    return _binary(kind, a, b)


def _in(part: tuple[str, int], strength: int) -> str:
    return part[0] if part[1] >= strength else f"({part[0]})"


def _binary(sign: str, a: tuple[str, int], b: tuple[str, int]) -> tuple[str, int]:
    if sign in "+-":
        return f"{_in(a, 1)} {sign} {_in(b, 2 if sign == '-' or b[0].startswith('-') else 1)}", 1
    return f"{_in(a, 2)}{sign}{_in(b, 3 if sign == '/' else 2)}", 2


# ---------------------------------------------------------------- the programs
_SPARE = ("blue", "red", "green", "purple", "orange", "black")


LANGUAGES = ("Python", "C", "C++", "Java", "JavaScript", "HTML")


@dataclass(frozen=True)
class Look:
    limit: float | None = None      # the axes go from -limit to limit; None: so that everything can be seen
    width: float = 2.5              # of the curves


def look_of(program: str) -> Look | None:
    """The look of a program from here, None for another program."""
    limit, width = (re.search(rf"^(?:#define |\s*(?:static final double|const) )?{name}(?: =)? ([\d.]+)", program, re.M) for name in ("LIMIT", "WIDTH"))
    return Look(float(limit[1]), float(width[1])) if limit and width else None


def graph_program(items: Sequence[Item], language: str, look: Look = Look()) -> str:
    """A complete program that draws the items in one of LANGUAGES; "" for another language."""
    if not items or language not in LANGUAGES:
        return ""
    coloured = [(item, item.colour or _SPARE[i % len(_SPARE)]) for i, item in enumerate(items)]
    limit, width = f"{look.limit or view(items):g}", f"{look.width:g}"
    build = {"Python": _python_program, "Java": _java_program, "JavaScript": _html_program, "HTML": _html_program}.get(language, _c_program)
    return build(coloured, limit, width)


def _python_program(items: Sequence[tuple[Item, str]], limit: str, width: str) -> str:
    curves, functions = (any(item.kind == kind for item, _ in items) for kind in ("curve", "function"))
    lines = ["import matplotlib.pyplot as plt", *(["import numpy as np"] if curves or functions else []), "",
             f"LIMIT = {limit}  # the axes go from -{limit} to {limit}", f"WIDTH = {width}  # thickness of the curves", ""]
    if curves or functions:
        lines += ["np.seterr(all=\"ignore\")  # a formula may have no value at some places", "x = np.linspace(-LIMIT, LIMIT, 2001)"]
    if curves:
        lines += ["X, Y = np.meshgrid(np.linspace(-LIMIT, LIMIT, 801), np.linspace(-LIMIT, LIMIT, 801))"]
    lines += ["fig, ax = plt.subplots(figsize=(8, 8))", ""]
    for item, colour in items:
        name = json.dumps(item.shown, ensure_ascii=False)
        lines.append(f"# {item.shown}")
        if item.kind == "point":
            a, b = item.point
            lines += [f'ax.plot({a}, {b}, "o", color="{colour}")',
                      f'ax.annotate({name}, ({a}, {b}), xytext=(7, 7), textcoords="offset points", color="{colour}")', ""]
        elif item.kind == "curve":
            lines += [f'ax.contour(X, Y, {_python(item.tree, {"x": "X", "y": "Y"})[0]}, levels=[0], colors="{colour}", linewidths=WIDTH)',
                      f'ax.plot([], [], color="{colour}", linewidth=WIDTH, label={name})', ""]
        else:
            formula = _python(item.tree, {"x": "x", "y": "y"})[0]
            lines += [f"y = {formula}" if _uses(item.tree, "x") else f"y = np.full_like(x, {formula})",
                      "y[abs(y) > 5 * LIMIT] = np.nan  # far outside the picture",
                      f'ax.plot(x, y, color="{colour}", linewidth=WIDTH, label={name})', ""]
    lines += ['ax.axhline(0, color="black", linewidth=1)', 'ax.axvline(0, color="black", linewidth=1)', "ax.grid(True, alpha=0.4)",
              "ax.set_xlim(-LIMIT, LIMIT)", "ax.set_ylim(-LIMIT, LIMIT)", 'ax.set_aspect("equal")',
              *(["ax.legend(loc=\"upper left\")"] if curves or functions else []), "plt.show()"]
    return "\n".join(lines) + "\n"


_C_START = """#include <math.h>
#include <stdio.h>

#define LIMIT %s   /* the axes go from -%s to %s */
#define GRID %s    /* distance of the grid lines */
#define SIZE 800.0  /* width and height of the drawing */
#define WIDTH %s   /* thickness of the curves */

"""
_C_PLACE = """/* from the graph to the drawing */
static double px(double x) { return (x + LIMIT) / (2 * LIMIT) * SIZE; }
static double py(double y) { return (LIMIT - y) / (2 * LIMIT) * SIZE; }

"""
_C_CURVE = """/* looks at many small squares and draws a line where f changes its sign */
static void draw_curve(FILE *out, double (*f)(double, double), const char *colour)
{
    const int steps = 400;
    const double h = 2 * LIMIT / steps;
    fprintf(out, "<path fill=\\"none\\" stroke=\\"%s\\" stroke-width=\\"%g\\" d=\\"", colour, WIDTH);
    for (int i = 0; i < steps; i++) {
        for (int j = 0; j < steps; j++) {
            const double x = -LIMIT + i * h, y = -LIMIT + j * h;
            const double cx[5] = {x, x + h, x + h, x, x}, cy[5] = {y, y, y + h, y + h, y};
            int found = 0;
            for (int k = 0; k < 4; k++) {
                const double a = f(cx[k], cy[k]), b = f(cx[k + 1], cy[k + 1]);
                if (isfinite(a) && isfinite(b) && (a < 0) != (b < 0)) {
                    const double t = a / (a - b);
                    fprintf(out, "%c%.2f %.2f", found++ % 2 ? 'L' : 'M',
                            px(cx[k] + t * (cx[k + 1] - cx[k])), py(cy[k] + t * (cy[k + 1] - cy[k])));
                }
            }
        }
    }
    fprintf(out, "\\"/>\\n");
}

"""
_C_FUNCTION = """/* draws y = f(x) from left to right */
static void draw_function(FILE *out, double (*f)(double), const char *colour)
{
    const int steps = 4000;
    double before = 0;
    int pen = 0;
    fprintf(out, "<path fill=\\"none\\" stroke=\\"%s\\" stroke-width=\\"%g\\" d=\\"", colour, WIDTH);
    for (int i = 0; i <= steps; i++) {
        const double x = -LIMIT + 2 * LIMIT * i / steps, y = f(x);
        const int inside = isfinite(y) && fabs(y) < 5 * LIMIT;
        if (inside)
            fprintf(out, "%c%.2f %.2f", pen && fabs(y - before) < LIMIT ? 'L' : 'M', px(x), py(y));
        pen = inside;
        before = y;
    }
    fprintf(out, "\\"/>\\n");
}

"""
_C_POINT = """static void draw_point(FILE *out, double x, double y, const char *name, const char *colour)
{
    fprintf(out, "<circle cx=\\"%.2f\\" cy=\\"%.2f\\" r=\\"5\\" fill=\\"%s\\"/>\\n", px(x), py(y), colour);
    fprintf(out, "<text x=\\"%.2f\\" y=\\"%.2f\\" fill=\\"%s\\">%s</text>\\n", px(x) + 9, py(y) - 9, colour, name);
}

"""
_C_MAIN = """int main(void)
{
    FILE *out = fopen("graph.svg", "w");
    if (out == NULL) {
        perror("graph.svg");
        return 1;
    }
    fprintf(out, "<svg xmlns=\\"http://www.w3.org/2000/svg\\" width=\\"%g\\" height=\\"%g\\" font-family=\\"sans-serif\\" font-size=\\"14\\">\\n", SIZE, SIZE);
    fprintf(out, "<rect width=\\"100%%\\" height=\\"100%%\\" fill=\\"white\\"/>\\n");

    /* grid, axes and their numbers */
    const int lines = (int)(LIMIT / GRID);
    for (int i = -lines; i <= lines; i++) {
        const double at = i * GRID;
        const char *colour = i == 0 ? "black" : "lightgray";
        fprintf(out, "<line x1=\\"%.2f\\" y1=\\"0\\" x2=\\"%.2f\\" y2=\\"%g\\" stroke=\\"%s\\"/>\\n", px(at), px(at), SIZE, colour);
        fprintf(out, "<line x1=\\"0\\" y1=\\"%.2f\\" x2=\\"%g\\" y2=\\"%.2f\\" stroke=\\"%s\\"/>\\n", py(at), SIZE, py(at), colour);
        if (i != 0) {
            fprintf(out, "<text x=\\"%.2f\\" y=\\"%.2f\\" fill=\\"gray\\">%g</text>\\n", px(at) + 4, py(0) + 16, at);
            fprintf(out, "<text x=\\"%.2f\\" y=\\"%.2f\\" fill=\\"gray\\">%g</text>\\n", px(0) + 4, py(at) - 4, at);
        }
    }

"""
_C_END = """
    fprintf(out, "</svg>\\n");
    fclose(out);
    printf("The drawing is in graph.svg\\n");
    return 0;
}
"""


def _c_number(text: str) -> str:
    return text if "." in text else f"{text}.0"


def _c_program(items: Sequence[tuple[Item, str]], limit: str, width: str) -> str:
    formulas, draw, legend = [], [], []
    for item, colour in items:
        name = json.dumps(item.shown, ensure_ascii=False)
        if item.kind == "point":
            draw.append(f'    draw_point(out, {item.point[0]}, {item.point[1]}, {name}, "{colour}");')
            continue
        f, formula = f"f{len(formulas) + 1}", _c(item.tree, {"x": "x", "y": "y"})[0]
        used = [v for v in ("x", "y") if _uses(item.tree, v)]
        values = "xy" if item.kind == "curve" else "x"
        unused = "".join(f"(void){v}; " for v in values if v not in used)
        what = f"/* {item.shown} */" if item.kind == "function" else f"/* {item.shown}: this is 0 on the curve */"
        formulas.append(f"{what}\nstatic double {f}({', '.join(f'double {v}' for v in values)}) {{ {unused}return {formula}; }}\n")
        draw.append(f'    draw_{item.kind}(out, {f}, "{colour}");')
        legend.append(f'    fprintf(out, "<text x=\\"14\\" y=\\"{8 + 20 * (len(legend) + 1)}\\" fill=\\"{colour}\\">%s</text>\\n", {name});')
    kinds = {item.kind for item, _ in items}
    return (_C_START % (_c_number(limit), limit, limit, f"{_grid_step(float(limit)):.2f}", _c_number(width)) + "\n".join(formulas) + ("\n" if formulas else "") + _C_PLACE
            + (_C_CURVE if "curve" in kinds else "") + (_C_FUNCTION if "function" in kinds else "") + (_C_POINT if "point" in kinds else "")
            + _C_MAIN + "\n".join([*draw, *(["", "    /* the formulas */", *legend] if legend else [])]) + "\n" + _C_END)


# ---------------------------------------------------------------- short programs: a pixel is coloured where a formula changes its sign
_JAVA = """import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.File;
import java.util.function.DoubleBinaryOperator;
import javax.imageio.ImageIO;

public class Graph {
    static final int SIZE = 800;         // width and height of the picture
    static final double LIMIT = @LIMIT@;  // the axes go from -@LIMIT@ to @LIMIT@
    static final double WIDTH = @WIDTH@;  // thickness of the curves
    static final double GRID = @GRID@;    // distance of the grid lines

    static int px(double x) { return (int) Math.round((x + LIMIT) / (2 * LIMIT) * SIZE); }
    static int py(double y) { return (int) Math.round((LIMIT - y) / (2 * LIMIT) * SIZE); }

    /** Draws the curve where f(x, y) is 0: f has another sign on each side of it. */
    static void draw(Graphics2D g, DoubleBinaryOperator f, Color colour) {
        g.setColor(colour);
        double step = 2 * LIMIT / SIZE;
        int size = Math.max(1, (int) Math.round(WIDTH));
        for (int i = 0; i < SIZE; i++) {
            for (int j = 0; j < SIZE; j++) {
                double x = -LIMIT + i * step, y = LIMIT - j * step;
                double here = f.applyAsDouble(x, y), right = f.applyAsDouble(x + step, y), below = f.applyAsDouble(x, y - step);
                if (changes(here, right) || changes(here, below)) {
                    g.fillOval(i - size / 2, j - size / 2, size, size);
                }
            }
        }
    }

    static boolean changes(double a, double b) {
        return (a < 0) != (b < 0) && Math.abs(a - b) < 20 * LIMIT * LIMIT;  // a big jump is a gap in the curve
    }

    public static void main(String[] args) throws Exception {
        BufferedImage image = new BufferedImage(SIZE, SIZE, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, SIZE, SIZE);
        for (int i = (int) (-LIMIT / GRID); i <= LIMIT / GRID; i++) {
            g.setColor(i == 0 ? Color.BLACK : Color.LIGHT_GRAY);
            g.drawLine(px(i * GRID), 0, px(i * GRID), SIZE);
            g.drawLine(0, py(i * GRID), SIZE, py(i * GRID));
            g.drawString(String.valueOf(i * GRID), px(i * GRID) + 4, py(0) + 15);
            g.drawString(String.valueOf(i * GRID), px(0) + 4, py(i * GRID) - 4);
        }

@DRAW@
        ImageIO.write(image, "png", new File("graph.png"));
        System.out.println("The drawing is in graph.png");
    }
}
"""
_HTML = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<title>Graph</title>
<canvas id="graph" width="800" height="800"></canvas>
<script>
const LIMIT = @LIMIT@;  // the axes go from -@LIMIT@ to @LIMIT@
const WIDTH = @WIDTH@;  // thickness of the curves
const GRID = @GRID@;    // distance of the grid lines
const canvas = document.getElementById("graph");
const SIZE = canvas.width;
const g = canvas.getContext("2d");
const px = x => (x + LIMIT) / (2 * LIMIT) * SIZE;
const py = y => (LIMIT - y) / (2 * LIMIT) * SIZE;

// draws the curve where f(x, y) is 0: f has another sign on each side of it
function draw(f, colour) {
  const step = 2 * LIMIT / SIZE;
  const changes = (a, b) => (a < 0) !== (b < 0) && Math.abs(a - b) < 20 * LIMIT * LIMIT;  // a big jump is a gap in the curve
  g.fillStyle = colour;
  for (let i = 0; i < SIZE; i++) {
    for (let j = 0; j < SIZE; j++) {
      const x = -LIMIT + i * step, y = LIMIT - j * step, here = f(x, y);
      if (changes(here, f(x + step, y)) || changes(here, f(x, y - step))) {
        g.fillRect(i - WIDTH / 2, j - WIDTH / 2, WIDTH, WIDTH);
      }
    }
  }
}

g.font = "14px sans-serif";
for (let i = Math.ceil(-LIMIT / GRID); i <= LIMIT / GRID; i++) {
  g.fillStyle = g.strokeStyle = i === 0 ? "black" : "lightgray";
  g.beginPath();
  g.moveTo(px(i * GRID), 0);
  g.lineTo(px(i * GRID), SIZE);
  g.moveTo(0, py(i * GRID));
  g.lineTo(SIZE, py(i * GRID));
  g.stroke();
  g.fillStyle = "gray";
  g.fillText(i * GRID, px(i * GRID) + 4, py(0) + 16);
  g.fillText(i * GRID, px(0) + 4, py(i * GRID) - 4);
}

@DRAW@
</script>
</html>
"""


def _filled(template: str, limit: str, width: str, draw: Sequence[str]) -> str:
    grid = f"{_grid_step(float(limit)):g}"
    return template.replace("@LIMIT@", limit).replace("@WIDTH@", width).replace("@GRID@", grid).replace("@DRAW@", "\n".join(draw))


def _zero(item: Item) -> str:
    """The formula as something that is 0 on the curve."""
    tree = item.tree if item.kind == "curve" else ("-", ("var", "y"), item.tree)
    return _c(tree, {"x": "x", "y": "y"}, "Math.")[0]


def _java_program(items: Sequence[tuple[Item, str]], limit: str, width: str) -> str:
    known = {"red", "blue", "green", "orange", "pink", "yellow", "cyan", "black"}
    draw, row = [], 0
    for item, colour in items:
        name = json.dumps(item.shown, ensure_ascii=False)
        paint = f"Color.{colour.upper()}" if colour in known else "new Color(128, 0, 128)"
        if colour == "green":
            paint = "new Color(0, 128, 0)"
        if item.kind == "point":
            x, y = item.point
            draw += [f"        g.setColor({paint});", f"        g.fillOval(px({x}) - 5, py({y}) - 5, 10, 10);", f"        g.drawString({name}, px({x}) + 9, py({y}) - 9);"]
        else:
            row += 1
            draw += [f"        draw(g, (x, y) -> {_zero(item)}, {paint});  // {item.shown}", f"        g.drawString({name}, 14, {8 + 20 * row});"]
    return _filled(_JAVA, limit, width, [*draw, ""])


def _html_program(items: Sequence[tuple[Item, str]], limit: str, width: str) -> str:
    draw, row = [], 0
    for item, colour in items:
        name = json.dumps(item.shown, ensure_ascii=False)
        if item.kind == "point":
            x, y = item.point
            draw += [f'g.fillStyle = "{colour}";', f"g.fillRect(px({x}) - 5, py({y}) - 5, 10, 10);", f"g.fillText({name}, px({x}) + 9, py({y}) - 9);"]
        else:
            row += 1
            draw += [f'draw((x, y) => {_zero(item)}, "{colour}");  // {item.shown}', f"g.fillText({name}, 14, {8 + 20 * row});"]
    return _filled(_HTML, limit, width, draw)
