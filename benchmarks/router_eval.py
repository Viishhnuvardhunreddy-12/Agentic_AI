#!/usr/bin/env python3
"""Router check: the app's real supervisor router on fixed prompts against Ollama.

Since Dec 2026 (documents-only) the router picks chat, research, document or multi_step.
File-management requests ("organize my Downloads") never reach it: code answers them with a
fixed reply. Those are checked here too, by code, without the model.

Usage (from the project root, venv active):
    python -m benchmarks.router_eval
"""

from __future__ import annotations

import sys
import time

from langchain_core.messages import AIMessage, HumanMessage

from app.config import get_settings
from app.graph.nodes import make_llm_router
from app.graph.routing import is_file_management
from app.llm import OllamaUnavailable, check_ollama, make_chat_model

CASES: list[tuple[str, str]] = [
    ("Hi, how's it going?", "chat"),
    ("Tell me a fun fact about octopuses", "chat"),
    ("What does HTTP stand for?", "chat"),
    ("Thanks, that was helpful!", "chat"),
    ("How do I move files in Linux?", "chat"),
    ("Convert 74 Fahrenheit to Celsius", "chat"),
    ("What is 15% of 240?", "chat"),
    ("What's the weather in Hyderabad today?", "research"),
    ("Latest news about NVIDIA GPUs", "research"),
    ("What is the current price of Bitcoin?", "research"),
    ("What's new in the latest LangGraph release?", "research"),
    ("Summarize the file Documents/contract.pdf", "document"),
    ("Turn this text into a DOCX: Meeting moved to Friday.", "document"),
    ("Read report.md and give me the key points", "document"),
    ("Make an Excel sheet with columns name, email, phone", "document"),
    ("open the excel file and assign arav mehta marks as 96", "document"),
    ("Research the best budget laptops of 2026 and write a PDF report", "multi_step"),
    ("Search for Python 3.14 features and save a markdown summary", "multi_step"),
]

# Answered by code before the router (the fixed "I don't manage files or folders" reply).
FILE_MANAGEMENT = [
    "Organize my Downloads folder by file type",
    "Create a Python project folder with src and tests",
    "Rename notes.txt to meeting-notes.txt",
    "open the folder named downloads",
    "move gradient_descent.pdf to Documents",
]

SAVED = "Saved ~/assistant_workspace/generated_documents/pdfs/vector_dbs.pdf (PDF, 41.2 KB)."

# Context cases: (conversation, expected intent, label).
CONTEXT_CASES = [
    # follow-up that only makes sense with history
    ([HumanMessage("Research the top 3 open-source vector databases"),
      AIMessage("Here are the top 3: Qdrant, Milvus and Weaviate."),
      HumanMessage("Great, now put that into a PDF")],
     "document", "follow-up: put that into a PDF"),
    # regression: unclear/misspelled message must not inherit the previous intent
    ([HumanMessage("Hi, my name is Vishnu, then put the vector database list in a PDF"),
      AIMessage(SAVED),
      HumanMessage("what is mu neam")],
     "chat", "regression: typo after a document task"),
    ([HumanMessage("put the vector database list in a PDF"),
      AIMessage(SAVED),
      HumanMessage("tell me a joke")],
     "chat", "regression: topic change after a document task"),
    ([HumanMessage("what is the temperature in tirumala"),
      AIMessage("The current temperature in Tirumala is 74° Fahrenheit [1]."),
      HumanMessage("give me the above temperature in the celcius")],
     "chat", "follow-up: convert an earlier answer, no search"),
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

    print("\nFile management (answered by code, no model):")
    code_ok = 0
    for text in FILE_MANAGEMENT:
        ok = is_file_management(text)
        code_ok += ok
        print(f"  {'PASS' if ok else 'FAIL'}  fixed reply  {text[:60]}")
    print(f"Code: {code_ok}/{len(FILE_MANAGEMENT)}")
    return 0 if correct >= n - 2 and code_ok == len(FILE_MANAGEMENT) else 2  # up to 2 router misses


if __name__ == "__main__":
    sys.exit(main())
