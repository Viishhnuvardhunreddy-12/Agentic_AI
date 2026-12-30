"""Two short questions to the model, each about one thing: what is a message about (the picture in this conversation, the last answer,
or something new), and does its answer need today's internet?

Seen on the laptop (30 Dec 2026): after a graph picture, "give me the java code for the printing fibonacci series" was answered as if
it were about the graph, and "the same code in c" gave the graph's program instead of Fibonacci. Keywords can't tell: nobody can list all the
subjects people ask about. On 71 messages the keyword rules sent 28 to the wrong place; this one short question to
the model got 70 right, with either model. So the model that is loaded answers it (a switch takes about 5 s on the laptop).

The second question is asked before a web search that the user didn't ask for: the router also wanted to search for the capital of France.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

log = logging.getLogger(__name__)

PICTURE, LAST_ANSWER, NEW_TOPIC = "picture", "last_answer", "new_topic"
Judge = Callable[[str], str]  # the question -> one of the three, "" when there is no answer


class Focus(BaseModel):
    about: Literal["picture", "last_answer", "new_topic"]


FOCUS_PROMPT = """You read a chat and decide what the user's NEW message is about.
- picture: it asks about something that is in the picture (a thing, name, price, number, step or curve of it), also when other things were discussed in between; it mentions the picture or image itself; or it wants something made, computed or changed from the picture's content.
- last_answer: it continues the assistant's last answer: change it, shorten it, translate it, explain it, the same in another language or format.
- new_topic: it can be understood completely without the picture and without the last answer: a new question, a new text, a new program about its own subject.
A message that names its own subject (a different program, person, dish, formula, place) is new_topic, even when it is the same kind of request as before.
Reply only with JSON: {"about": "picture" or "last_answer" or "new_topic"}."""


class Need(BaseModel):
    needs: Literal["current_information", "general_knowledge"]


CURRENT, GENERAL = "current_information", "general_knowledge"
NEED_PROMPT = """Does answering this message need information from the internet of today?
- current_information: the answer changes with time or was decided recently: news, weather, prices, exchange rates, sports results; who is the CEO, president, minister, captain or owner of something now; the current or latest version of a program, language or tool, new releases; opening hours, events, holidays and laws of this year, new products, what is best to buy now.
- general_knowledge: the answer was the same a few years ago: facts of geography, history, science and language, explanations, health and food basics, maths, programming, commands and error messages, advice, ideas, plans, texts to write.
Reply only with JSON: {"needs": "current_information" or "general_knowledge"}."""


def _short(text: object, most: int) -> str:
    words = " ".join(str(text).split())
    return words if len(words) <= most else words[:most] + " ..."


def focus_question(messages: Sequence[AnyMessage], picture_text: str) -> str:
    """The newest message with just enough around it. The texts are quoted data, not instructions."""
    before = messages[:-1]
    said = next((m.content for m in reversed(before) if isinstance(m, HumanMessage)), "")
    answered = next((m.content for m in reversed(before) if isinstance(m, AIMessage)), "")
    return (f"Text in the picture: {_short(picture_text, 250) or '(none, it is a photo)'}\n\nThe user's last message: {_short(said, 150)}\n"
            f"The assistant's last answer: {_short(answered, 300)}\n\nNEW message: {_short(messages[-1].content, 600)}")


class Calculation(BaseModel):
    expression: str


CALCULATION_PROMPT = """Is the answer to the user's NEW message a number that is calculated from the numbers in it (or in the earlier message)? Then write that calculation as ONE expression for a calculator: only numbers, + - * / ^ and brackets, percentages as decimals, units converted, every constant written out. Don't work anything out yourself.
Examples:
"15% tip on 840" -> 840 * 0.15
"1200 with 18% gst" -> 1200 * 1.18
"700 after 20% discount and 50 shipping" -> 700 * (1 - 0.20) + 50
"what percent is 45 of 60" -> 45 / 60 * 100
"emi for 200000 at 12% for 1 year" -> 200000 * (0.12/12) * (1 + 0.12/12)^12 / ((1 + 0.12/12)^12 - 1)
"6 feet in cm" -> 6 * 30.48
"98 f in celsius" -> (98 - 32) * 5 / 9
"25 c in fahrenheit" -> 25 * 9 / 5 + 32
"salary 40000 after 10% tax" -> 40000 * (1 - 0.10)
"average of 4, 8 and 9" -> (4 + 8 + 9) / 3
For everything else (no calculation, a text, a program, a plan, an explanation, several results) the expression is "".
Reply only with JSON: {"expression": "..."}."""


def calculation_question(messages: Sequence[AnyMessage], text: str, alone: bool) -> str:
    before = next((m.content for m in reversed(messages[:-1]) if isinstance(m, HumanMessage)), "")
    return f"NEW message: {text}" if alone or not before else f"Earlier message: {_short(before, 300)}\nNEW message: {text}"


def _make(model: Callable[[], BaseChatModel], prompt: str, answer: type[BaseModel]) -> Judge:
    field = next(iter(answer.model_fields))

    def judge(question: str) -> str:
        try:
            result = model().with_structured_output(answer, method="json_schema").invoke([SystemMessage(prompt), HumanMessage(question)])
            return str(result[field] if isinstance(result, dict) else getattr(result, field))
        except Exception as exc:  # there is always a rule for no answer
            log.warning("A short question got no answer: %s", exc)
            return ""

    return judge


def make_judge(model: Callable[[], BaseChatModel]) -> Judge:
    """What is a message about? `model` gives the model to ask, made for each question: which one is loaded changes."""
    return _make(model, FOCUS_PROMPT, Focus)


def make_calculation(model: Callable[[], BaseChatModel]) -> Judge:
    """The calculation a message asks for, as an expression for app.tools.calculator; "" for none."""
    return _make(model, CALCULATION_PROMPT, Calculation)


def make_need_judge(model: Callable[[], BaseChatModel]) -> Judge:
    """Does the answer need today's internet?"""
    return _make(model, NEED_PROMPT, Need)
