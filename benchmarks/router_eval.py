#!/usr/bin/env python3
"""Stage 3 check: run the app's real supervisor router on 23 prompts against Ollama.

Usage (from the project root, venv active):
    python -m benchmarks.router_eval
"""

from __future__ import annotations

import sys
import time

from langchain_core.messages import AIMessage, HumanMessage

from app.config import get_settings
from app.graph.nodes import make_llm_router
from app.llm import OllamaUnavailable, check_ollama, make_chat_model

CASES: list[tuple[str, str]] = [
    ("Hi, how's it going?", "chat"),
    ("Tell me a fun fact about octopuses", "chat"),
    ("What does HTTP stand for?", "chat"),
    ("Thanks, that was helpful!", "chat"),
    ("Organize my Downloads folder by file type", "files"),
    ("Create a Python project folder with src and tests", "files"),
    ("Find all PDF files in Documents", "files"),
    ("Are there duplicate photos in my Pictures folder?", "files"),
    ("Rename notes.txt to meeting-notes.txt", "files"),
    ("What's the weather in Hyderabad today?", "research"),
    ("Latest news about NVIDIA GPUs", "research"),
    ("What is the current price of Bitcoin?", "research"),
    ("What's new in the latest LangGraph release?", "research"),
    ("Summarize the file Documents/contract.pdf", "document"),
    ("Turn this text into a DOCX: Meeting moved to Friday.", "document"),
    ("Read report.md and give me the key points", "document"),
    ("Make an Excel sheet with columns name, email, phone", "document"),
    ("Research the best budget laptops of 2026 and write a PDF report", "multi_step"),
    ("Search for Python 3.14 features and save a markdown summary in my projects folder", "multi_step"),
    ("Find all PDFs in Downloads, summarize each, and put the summaries in one DOCX", "multi_step"),
]

FILE_DONE = "Done: Organize ~/Downloads by file type. 12 of 12 operation(s) completed."

# Context cases: (conversation, expected intent, label).
CONTEXT_CASES = [
    # follow-up that only makes sense with history
    ([HumanMessage("Research the top 3 open-source vector databases"),
      AIMessage("Here are the top 3: Qdrant, Milvus and Weaviate."),
      HumanMessage("Great, now put that into a PDF")],
     "document", "follow-up: put that into a PDF"),
    # regression: unclear/misspelled message must not inherit the previous intent
    ([HumanMessage("Hi, my name is Vishnu, then Organize my Downloads folder"),
      AIMessage(FILE_DONE),
      HumanMessage("what is mu neam")],
     "chat", "regression: typo after a file task"),
    ([HumanMessage("Organize my Downloads folder"),
      AIMessage(FILE_DONE),
      HumanMessage("tell me a joke")],
     "chat", "regression: topic change after a file task"),
]


def main() -> int:
    settings = get_settings()
    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(f"❌ {exc}")
        return 1

    route = make_llm_router(make_chat_model(settings, temperature=settings.router_temperature))
    print(f"Router eval · model {settings.model}\n")
    correct, times = 0, []
    cases = [([HumanMessage(p)], exp, p) for p, exp in CASES]
    cases += [(msgs, exp, f"({label})") for msgs, exp, label in CONTEXT_CASES]

    for msgs, expected, label in cases:
        t = time.time()
        try:
            got = route(msgs).intent
        except Exception as exc:
            got = f"ERROR {exc}"
        times.append(time.time() - t)
        ok = got == expected
        correct += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {expected:<10} got={got:<10} {label[:60]}")

    n = len(cases)
    print(f"\nScore: {correct}/{n} ({100 * correct // n}%) · avg {sum(times) / n:.2f}s per route")
    return 0 if correct >= n - 2 else 2  # allow up to 2 misses


if __name__ == "__main__":
    sys.exit(main())
