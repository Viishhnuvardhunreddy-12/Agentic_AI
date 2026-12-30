"""LaTeX code in an answer becomes signs people can read (app/tools/plain_math.py)."""

from __future__ import annotations

import pytest

from app.tools.plain_math import PlainMath, contradicts, looks_like_maths, plain_math


@pytest.mark.parametrize("latex, plain", [
    (r"gives $\lambda=4$ and $\lambda=-2$.", "gives λ=4 and λ=-2."),
    (r"the condition $(3-\lambda)^2-1=0$", "the condition (3-λ)²-1=0"),
    (r"$6x+2y=2\lambda x$", "6x+2y=2λx"),
    (r"\(x^{10}\) and \[y_1 + y_{12}\]", "x¹⁰ and y₁ + y₁₂"),
    (r"$\frac{1}{2}$ or $\frac{a+b}{c}$", "1/2 or (a+b)/c"),
    (r"$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$", "x = (-b ± √(b² - 4ac))/(2a)"),
    (r"$\sqrt{2}$, $\sqrt[3]{x}$", "√2, ∛x"),
    (r"$\begin{pmatrix} 3 & 1 \\ 1 & 3 \end{pmatrix}\begin{pmatrix} x \\ y \end{pmatrix}$", "[3, 1; 1, 3][x; y]"),
    (r"$a \times b \leq c \neq \infty$", "a × b ≤ c ≠ ∞"),
    (r"$e^{-x}$ and $A^T$ and $x^{n+1}$", "e⁻ˣ and Aᵀ and xⁿ⁺¹"),
    (r"$2^{\alpha/2}$", "2^(α/2)"),
    (r"$90^\circ$, $\text{speed} = 5\,\mathrm{km}$", "90°, speed = 5 km"),
    (r"$\left(\frac{x}{2}\right)$", "(x/2)"),
    (r"$\sin\theta + \log x$", "sin θ + log x"),
    (r"so \lambda = 4 without dollar signs", "so λ = 4 without dollar signs"),
    ("$$\nx^2 = 4\n$$", "x² = 4"),
    ("$$\n\\begin{bmatrix}\n1 & 2 \\\\\n3 & 4\n\\end{bmatrix}\n\\begin{bmatrix}\nx \\\\ y\n\\end{bmatrix}\n=\n0\n$$", "[1, 2; 3, 4] [x; y] = 0"),
    ("$$\n6 - 2x = 2\nx = 2\n$$", "6 - 2x = 2\nx = 2"),
    ("2^10 is 1024", "2¹⁰ is 1024"),
    (r"$\mathbb{R}^n$, $x_{max}$", "ℝⁿ, xₘₐₓ"),
])
def test_latex_becomes_readable(latex, plain):
    assert plain_math(latex) == plain


@pytest.mark.parametrize("text", [
    "It costs $5 and the other $10.", "between $5-$10", "US$ 20 and $30", "bill_sheet.xlsx is in my_folder", r"C:\new\times\beta",
    "Use `$\\lambda$` here.", "a ^ b", "", "Dear Ravi,\n\nThe price is $20.\n", "नमस्ते, कुल ₹957 है।"])
def test_other_text_stays_as_it_is(text):
    assert plain_math(text) == text


def test_code_stays_code_also_piece_by_piece():
    fix = PlainMath("write it in python")
    pieces = ["Here it is:\n", "```\n", "x = r'\\lambda^2'\n", "```\n", "So $\\lambda^2$ grows."]
    assert "".join(map(fix, pieces)) == "Here it is:\n```\nx = r'\\lambda^2'\n```\nSo λ² grows."


def test_latex_that_was_asked_for_stays():
    assert PlainMath("give me the LaTeX code of this")(r"$\lambda=4$") == r"$\lambda=4$"


# ---------------------------------------------------------------- a page of maths
PAGE = "6x + 2y = 2λx, 2x + 6y = 2λy\nneeds (3-λ)² - 1 = 0.\nλ = 4: y = x, λ = 2: y = -x\nSo the maximum is 4 and the minimum is 2."


@pytest.mark.parametrize("text, asked, maths", [
    ("6x+2y =2Ax,\nThis is an eigenvalue problem\nneeds (3 - A)? - 1=0.\nA=4:y=x,\tAz=2:y=-x", "explain me about this", True),
    (PAGE, "why is y minus x?", True), ("x + y = 10\nx - y = 2", "what is x?", True), ("12 + 5 x 3", "solve this", True),
    ("Rice 5 kg\t1\t385.00\nTOTAL\tRs 957.00", "explain this", False), ("GST = 18\nTotal = 957", "what is the total?", False),
    ("def f(x):\n    y = 5\n    return y == 3\nz = f(2)", "explain this code", False),
    ("OLLAMA_HOST=127.0.0.1\nOLLAMA_PORT=11434", "what is this?", False), ("Dear Ravi,\nCome on Sunday.", "explain this", False),
    ("", "solve this", False)])
def test_a_page_of_maths_is_recognised(text, asked, maths):
    assert looks_like_maths(text, asked) is maths


@pytest.mark.parametrize("sentence, wrong", [
    ("This gives λ = 4 and λ = -2.", True), ("So λ = −2.", True), ("So λ = 4 or λ = 2.", False), ("Then 3 - λ = -1, so λ = 4.", False),
    ("If x = 1 then y = 1.", False), ("The minimum is 2.", False), ("y = -x", False)])
def test_a_result_with_the_wrong_sign(sentence, wrong):
    """Seen on the laptop: the picture said λ = 2, the answer λ = -2."""
    assert contradicts(sentence, PAGE) is wrong
