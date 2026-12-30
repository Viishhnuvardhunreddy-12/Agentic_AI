#!/usr/bin/env python3
"""Does every kind of request reach the right part of the app? Real requests in 12 situations (after a graph picture, a bill, an
email, a saved PDF ...), decided by the app's own supervisor step with the real model.

Why: on 30 Dec 2026 "give me the java code for the printing fibonacci series" was answered as if it were about the graph
picture above it. Single sentences are easy to fix one by one; this set shows whether a fix breaks something else.

Usage (from the project root, venv active, Ollama running):
    python -m benchmarks.real_world            # all, about 2 to 4 minutes on the laptop
    python -m benchmarks.real_world bill       # one situation

The cases are in real_world_cases.json: "set" is "own" (written with the rules in mind) or "hidden" (written by someone
who hadn't seen them). "ok" lists every part that can answer well.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.config import get_settings
from app.llm import OllamaUnavailable, check_ollama
from app.main import build_assistant
from app.tools.graph_program import graph_program, read_graph
from app.tools.picture_code import program_reply
from app.tools.pictures import picture_message

CASES = Path(__file__).with_name("real_world_cases.json")
NAME = "0" * 32 + ".png"  # the picture itself isn't needed to decide who answers
GRAPH = "$x^2 + 2y^2 = 10$ (red)\n$11x^3 - 2x + 1.9$ (blue)\n$x^2 + y^2 = 9$ (green)"
BILL = "SRI SAI STORES\n27/12/26 18:42\nRice 5 kg\t1\t385.00\nToor dal 1 kg\t2\t296.00\nSunflower oil 1 L\t1\t164.00\nMilk 500 ml\t4\t112.00\nTOTAL\tRs 957.00"
MATHS = "Example 1. Find the eigenvalues and eigenvectors of the matrix\n$A = \\begin{bmatrix} 6 & 2 \\\\ 2 & 6 \\end{bmatrix}$\n$6x + 2y = \\lambda x$\n$2x + 6y = \\lambda y$\n$\\det(A - \\lambda I) = (6 - \\lambda)^2 - 4 = 0$\n$\\lambda = 8, \\lambda = 4$"


def about(question: str, name: str, text: str, answer: str, copied: bool = False) -> list[AnyMessage]:
    extra = {"picture": name} | ({"picture_text": text} if text else {})
    return [picture_message(question, name, text, copied=copied), AIMessage(answer, additional_kwargs=extra)]


def situations() -> dict[str, list[AnyMessage]]:
    items = read_graph(GRAPH)
    program = program_reply(graph_program(items, "C"), "C", items)
    graph = about("give me the c code for the above image to plot", NAME, GRAPH, program, True)
    return {
        "none": [],
        "graph_code": graph,
        "graph_other_code": graph + [HumanMessage("write a python program to check if a number is prime"),
            AIMessage("This program checks whether a number is prime.\n\n```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n**0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nprint(is_prime(29))\n```\n\nRun it with `python3 prime.py`.")],
        "bill": about("what is the total", NAME, BILL, "The total is Rs 957.00."),
        "bill_other_code": about("what is the total", NAME, BILL, "The total is Rs 957.00.") + [
            HumanMessage("write a python program to calculate the total of a list with gst"),
            AIMessage("This program adds the prices and the GST.\n\n```python\nprices = [100, 250, 40]\nrate = 18\ntotal = sum(prices) * (1 + rate / 100)\n"
                      "print(f\"Total with GST: {total:.2f}\")\n```\n\nRun it with `python3 total.py`.")],
        "maths_page": about("explain this", NAME, MATHS, "This page finds the eigenvalues and eigenvectors of a 2x2 matrix.\n\n## Step 1: Write the characteristic equation\n\n$$\\det(A - \\lambda I) = (6 - \\lambda)^2 - 4 = 0$$\n\n## Step 2: Solve it\n\n$6 - \\lambda = \\pm 2$, so $\\lambda = 4$ or $\\lambda = 8$.\n\n## Step 3: Find the eigenvectors\n\nFor $\\lambda = 8$ we get $x = y$, for $\\lambda = 4$ we get $x = -y$.\n\n**Answer:** the eigenvalues are 8 and 4, with eigenvectors (1, 1) and (1, -1).", True),
        "photo": about("what is in this picture", NAME, "", "A brown dog is standing on green grass next to a red ball."),
        "email": [HumanMessage("write a leave email to my manager for 2 days fever"),
            AIMessage("Subject: Leave request for two days\n\nDear [Manager's Name],\n\nI have a fever and need to rest, so I would like to take leave for two days, from [start date] to [end date]. I will finish urgent work before that and can be reached by phone if needed.\n\nThank you for your understanding.\n\nBest regards,\n[Your Name]")],
        "saved_pdf": [HumanMessage("write a report about solar energy as a pdf"),
            AIMessage("Saved ~/assistant_workspace/generated_documents/pdfs/solar_energy.pdf (PDF, 41 KB).")],
        "research": [HumanMessage("who is the ceo of nvidia"),
            AIMessage("Jensen Huang is the CEO of NVIDIA [1]. He co-founded the company in 1993 [2].\n\nSources:\n[1] NVIDIA leadership: https://nvidianews.nvidia.com/bios\n[2] Wikipedia: https://en.wikipedia.org/wiki/Jensen_Huang")],
        "chat_code": [HumanMessage("python function to reverse a string"),
            AIMessage("Here is a function that reverses a string:\n\n```python\ndef reverse(text):\n    return text[::-1]\n\nprint(reverse(\"hello\"))  # olleh\n```\n\nThe slice `[::-1]` walks through the string backwards.")],
        "chat_fact": [HumanMessage("what is photosynthesis"),
            AIMessage("Photosynthesis is how green plants make their own food. They use sunlight, water and carbon dioxide to make glucose, and release oxygen.\n\n- **Where:** in the chloroplasts of the leaves\n- **Equation:** 6CO2 + 6H2O + light -> C6H12O6 + 6O2")],
    }


def main() -> int:
    settings = get_settings()
    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(exc)
        return 1
    settings.ensure_dirs()
    only = sys.argv[1:]
    cases = [c for c in json.loads(CASES.read_text(encoding="utf-8")) if not only or c["context"] in only]
    before = situations()
    supervisor = build_assistant(settings).graph(InMemorySaver()).nodes["supervisor"]
    right: Counter = Counter()
    total: Counter = Counter()
    started = time.perf_counter()
    for number, case in enumerate(cases, start=1):
        if number % 25 == 0:
            print(f"... {number} of {len(cases)}", flush=True)
        got = supervisor.invoke({"messages": [*before[case["context"]], HumanMessage(case["message"])]})["intent"]
        good = got in case["ok"]
        for key in (case["context"], case["set"]):
            total[key] += 1
            right[key] += good
        if not good:
            print(f"  {case['context']:17} {case['message'][:70]!r}: {got}, expected {' or '.join(case['ok'])}")
    print(f"\n{len(cases)} requests in {time.perf_counter() - started:.0f} s")
    for key in total:
        print(f"  {key:17} {right[key]}/{total[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
