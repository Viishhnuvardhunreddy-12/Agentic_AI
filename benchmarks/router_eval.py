#!/usr/bin/env python3
"""Router check: the app's real supervisor router on fixed prompts against Ollama.

Since Dec 2026 (documents-only) the router picks chat, research, document or multi_step.
Some messages never reach it: code gives file-management requests ("organize my Downloads") a
fixed reply, sends a plain "search ..." / "look up ..." to research, and a unit conversion or a
sum to chat (no web search). Those are checked here too, by code, without the model.

Usage (from the project root, venv active):
    python -m benchmarks.router_eval
"""

from __future__ import annotations

import sys
import time

from langchain_core.messages import AIMessage, HumanMessage

from app.config import get_settings
from app.graph.nodes import make_llm_router
from app.graph.routing import code_route
from app.llm import OllamaUnavailable, check_ollama, make_chat_model
from app.memory.memory_requests import parse_memory_request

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
    ("How many seconds are in a day?", "chat"),            # no web search for simple things
    ("Explain how a rainbow forms", "chat"),
    ("Who wrote Romeo and Juliet?", "chat"),
    ("Translate 'good morning' into Hindi", "chat"),
    ("Write a leave application to my manager for 3 days", "chat"),   # text shown in the chat
    ("Write a leave letter and save it as a Word document", "document"),
    ("Who is the current CEO of NVIDIA?", "research"),     # may have changed: search
    ("Research the best budget laptops of 2026 and write a PDF report", "multi_step"),
    ("Search for Python 3.14 features and save a markdown summary", "multi_step"),
]

# Decided by code before the router: (message, intent code gives it; None = the router decides).
CODE_CASES: list[tuple[str, str | None]] = [
    ("Organize my Downloads folder by file type", "unsupported"),   # the fixed reply
    ("Create a Python project folder with src and tests", "unsupported"),
    ("Rename notes.txt to meeting-notes.txt", "unsupported"),
    ("open the folder named downloads", "unsupported"),
    ("move gradient_descent.pdf to Documents", "unsupported"),
    ("convert 74 fahrenheit to celsius", "chat"),                 # no web search
    ("give me the above temperature in the celcius", "chat"),     # after an earlier answer
    ("convert 74 F to C and put it in a PDF", None),               # a document: router
    ("what is 15% of 2400", "chat"),
    ("please look up the boiling point of water", "research"),    # asked to search: search
    ("can you google who wrote Hamlet", "research"),
    ("what is the temperature in tirumala in celsius", None),      # the weather now: router
    ("convert 100 dollars to rupees", None),                       # exchange rate: router
    ("email likho", "chat"),                                       # writing: in the chat
    ("mera ko uttar likho main ne ceo ko holiday leneke liye 3 din bhukar", "chat"),
    ("write a report on solar panels", None),                      # a report is a file: router
    ("remember that my manager is Ravi", "memory"),               # saved facts and old chats
    ("please keep my name as viishhnu and my manager/vice president name is sujeeth", "memory"),
    ("what do you remember about me?", "memory"),
    ("forget my manager's name", "memory"),
    ("what did we discuss about Nipah virus?", "memory"),
    ("do you remember how photosynthesis works?", None),           # a question: router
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
    # seen on the laptop: a conversion of the earlier research answer was searched again
    ([HumanMessage("what is the temperature in tirumala"),
      AIMessage("The current temperature in Tirumala is 74° Fahrenheit [1]."),
      HumanMessage("give me the above temperature in the celcius")],
     "chat", "follow-up: convert the earlier answer"),
    ([HumanMessage("Research the top 3 open-source vector databases"),
      AIMessage("Here are the top 3: Qdrant, Milvus and Weaviate. Qdrant is written in Rust..."),
      HumanMessage("make it shorter")],
     "chat", "follow-up: shorten the earlier answer"),
    # seen on the laptop: Hinglish "write it in Hindi" after an email written in the chat
    ([HumanMessage("email likho"),
      AIMessage("Subject: Request for 3-Day Leave\n\nDear [CEO's Name],\n\nI would like to request "
                "a 3-day leave from [start date] to [end date].\n\nBest regards,\n[Your Name]"),
      HumanMessage("hindi me likho")],
     "chat", "follow-up: the email again in Hindi"),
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

    print("\nDecided by code, no model (file management, search requests, conversions, sums, memory):")
    code_ok = 0
    for text, expected in CODE_CASES:
        # in the app's order: the memory agent first; then code_route, as after a reply
        got = ("memory" if parse_memory_request(text)
               else (code_route(text, has_earlier_answer=True) or {}).get("intent"))
        ok = got == expected
        code_ok += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {expected or 'router':<11} got={got or 'router':<11} {text[:60]}")
    print(f"Code: {code_ok}/{len(CODE_CASES)}")
    return 0 if correct >= n - 2 and code_ok == len(CODE_CASES) else 2  # up to 2 router misses


if __name__ == "__main__":
    sys.exit(main())
