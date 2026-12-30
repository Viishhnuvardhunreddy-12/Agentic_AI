"""Exact arithmetic for the chat. The real model got the formula for an EMI right and the result wrong: 16,054.50 for 15,899.87 (30 Dec 2026)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.workflow import build_graph
from app.tools.calculator import as_written, calculate, comes_from, is_only_a_number, known_calculation, shown_in, with_plain_numbers
from tests.test_picture_agent import SEEN, Recording

EMI = "500000 * (0.09/12) * (1 + 0.09/12)^36 / ((1 + 0.09/12)^36 - 1)"


@pytest.mark.parametrize("expression, value", [
    (EMI, 15899.87), ("(5*30.48)+(8*2.54)", 172.72), ("5,00,000 * 9%", 45000), ("sqrt(144)", 12), ("2**10", 1024), ("(4 + 8 + 9) / 3", 7), ("3.14159 * 7^2", 153.94), ("-3 + 5", 2)])
def test_values(expression, value):
    assert calculate(expression) == pytest.approx(value, abs=0.005)


@pytest.mark.parametrize("expression", ["", "import os", "__import__('os')", "x + 2", "9^9^9^9", "1/0", "(" * 200 + "1", "1 +", "sqrt(0-4)", "hello", "1e999"])
def test_what_has_no_value(expression):
    assert calculate(expression) is None


def test_numbers_as_people_write_them():
    assert with_plain_numbers("emi for 40 lakh, 1.5 crore, 50k and 5 likes") == "emi for 4000000, 15000000, 50000 and 5 likes"
    assert [as_written(v) for v in (15899.8662, 172.72, 12.0, 0.000123, 0.1 + 0.2, 1048576)] == ["15899.87", "172.72", "12", "0.000123", "0.3", "1048576"]
    assert shown_in(15899.866, "about ₹15,899.87 a month") and shown_in(172.72, "173 cm") and shown_in(26.6667, "26.7") and not shown_in(15899.87, "₹16,054.50")
    assert is_only_a_number("42") and not is_only_a_number("6 * 7")


@pytest.mark.parametrize("text, value", [
    ("emi for 5 lakh loan at 9% for 3 years", 15899.87), ("home loan emi 40 lakh 8.5% 20 years", 34712.93), ("loan 12 lakh 11% 7 years emi", 20546.92), ("emi of 60000 at 14 percent for 18 months", 3714.91),
    ("30 degree celsius to fahrenheit", 86), ("38 c to f", 100.4), ("101 f in c", 38.33), ("-5 c to f", 23), ("convert 74 fahrenheit to celcius", 23.33)])
def test_what_code_knows_itself(text, value):
    assert calculate(known_calculation(with_plain_numbers(text))) == pytest.approx(value, abs=0.01)


@pytest.mark.parametrize("text", ["what is an emi", "15% tip on 840", "emi 500 or 600 at 9% for 3 years", "write a c to f converter", "5 feet 8 inches in cm"])
def test_what_code_leaves_to_the_model(text):
    assert known_calculation(text) == ""


@pytest.mark.parametrize("expression, text, fits", [
    ("1200000 * (0.11/12) * (1 + 0.11/12)^72", "loan 1200000 at 11% for 7 years", False), ("65000 * (1 - 0.12) - 200", "salary 65000 after 12% pf and 200 tax", True),
    ("(5*30.48)+(8*2.54)", "5 feet 8 inches in cm", True), ("840 * 0.15", "15% tip on 840", True), ("999 / 3", "split 900 by 3", False)])
def test_numbers_must_come_from_the_message(expression, text, fits):
    assert comes_from(expression, text) is fits


# ---------------------------------------------------------------- in the chat
def chat(answer, expression):
    SEEN.clear()
    asked = []
    graph = build_graph(Recording(responses=[answer] * 3), lambda m: None, InMemorySaver(), work_out=lambda q: asked.append(q) or expression)

    def ask(text, *before):
        return graph.nodes["chat"].invoke({"messages": [*before, HumanMessage(text)]})["messages"][-1].content
    return ask, asked


def test_the_model_gets_the_exact_result():
    ask, asked = chat("The EMI is ₹15,899.87 per month.", "")
    assert ask("emi for 5 lakh loan at 9% for 3 years") == "The EMI is ₹15,899.87 per month."
    assert "= 15899.87" in SEEN[-1][-1].content and asked == []  # code knows this one


def test_a_result_that_is_left_out_is_added():
    ask, asked = chat("A tip of 15% is about 120.", "840 * 0.15")
    assert ask("15% tip on 840").endswith("**Exact result:** 126") and asked == ["NEW message: 15% tip on 840"]


def test_a_follow_up_knows_the_question_before():
    ask, asked = chat("x", "")
    ask("and for 5 years?", HumanMessage("simple interest on 50000 at 7% for 4 years"), AIMessage("14000"))
    assert asked == ["Earlier message: simple interest on 50000 at 7% for 4 years\nNEW message: and for 5 years?"]


@pytest.mark.parametrize("text", ["write a program to add 2 numbers", "write a leave email for 2 days", "how are you", "java code for 5 numbers"])
def test_when_no_calculation_is_asked_for(text):
    ask, asked = chat("ok", "1 + 1")
    ask(text)
    assert asked == [] and "calculated" not in SEEN[-1][-1].content
