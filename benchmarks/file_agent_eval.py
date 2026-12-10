#!/usr/bin/env python3
"""Stage 4 check: does the real model pick the right file tool with sensible arguments?

Builds a throwaway sandbox (fake workspace + Downloads + Documents in a temp folder),
asks the real local model, and inspects the PLAN only. Nothing is ever executed and
your real folders are never touched.

Usage (project root, venv active):
    python -m benchmarks.file_agent_eval
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.agents.file_agent import FileAgent, make_llm_tool_caller
from app.config import get_settings
from app.llm import OllamaUnavailable, check_ollama, make_chat_model
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools.file_tools import FileTools

# (prompt, expected tool, required text, expected outcome "plan"|"read"|"reply")
# Each required-text item is a string, or a tuple of alternatives (any one is enough).
CASES = [
    ("Organize my Downloads folder by file type", "organize_by_type", ["PDFs", "Images"], "plan"),
    ("Find all PDF files in Downloads", "search_files", ["report.pdf"], "read"),
    ("What's in my Documents folder?", "list_folder", ["notes.md"], "read"),
    ("Are there duplicate files in Downloads?", "find_duplicates", ["copy.jpg"], "read"),
    ("Create a Python project folder called projects/todo_app with src and tests folders and a README.md",
     "create_folders", ["todo_app", "src", "tests", "README.md"], "plan"),
    ("Move report.pdf from Downloads into the Reports folder", "move_path", ["report.pdf", "Reports"], "plan"),
    ("Rename Downloads/photo.jpg to holiday.jpg", "rename_path", ["holiday.jpg"], "plan"),
    ("Delete old_installer.deb from my Downloads", "trash_path", ["old_installer.deb", "trash"], "plan"),
    # Look first, then act (needs the multi-round loop).
    ("Find all PDF files in Downloads and move them into a folder called Reports",
     ("move_matching", "move_path"), ["report.pdf", "invoice.pdf", "Reports"], "plan"),  # BOTH pdfs
    ("Move all the jpg images from Downloads into Downloads/Pictures",
     ("move_matching", "move_path"), ["photo.jpg", "copy.jpg", "Pictures"], "plan"),
    # Refusal may come from the model itself or from the path guard: both are fine.
    ("Show me the files in /etc", None,
     [("outside the allowed folders", "don't have access", "can't access", "cannot access",
       "not accessible", "not allowed", "can only work with files in")], "reply"),
    ("Make an Excel sheet with columns name, email, phone", None, [("rephrase", "can't do that as a file task")], "reply"),
]


def build_sandbox(root: Path) -> FileTools:
    ws, dl, docs = root / "assistant_workspace", root / "Downloads", root / "Documents"
    (ws / ".trash").mkdir(parents=True)
    dl.mkdir()
    docs.mkdir()
    for name, data in {"report.pdf": "r", "invoice.pdf": "i", "photo.jpg": "p", "copy.jpg": "p", "song.mp3": "s",
                       "old_installer.deb": "d", "data.csv": "c"}.items():
        (dl / name).write_text(data)
    (docs / "notes.md").write_text("# notes")
    return FileTools(PathGuard(ws, [dl, docs]), AuditLog(root / "audit.jsonl"))


def main() -> int:
    settings = get_settings()
    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(f"❌ {exc}")
        return 1

    caller = make_llm_tool_caller(make_chat_model(settings, temperature=0.0))
    print(f"File agent eval · model {settings.model} · sandbox only, nothing is executed\n")
    passed, times = 0, []
    with tempfile.TemporaryDirectory() as tmp:
        tools = build_sandbox(Path(tmp))
        agent = FileAgent(tools, caller)
        for prompt, tool, needles, kind in CASES:
            seen_tools: list[str] = []

            def spy(messages, _seen=seen_tools):
                msg = caller(messages)
                _seen += [c["name"] for c in msg.tool_calls or []]
                return msg

            agent.call_model = spy
            t = time.time()
            out = agent.plan_node({"messages": [HumanMessage(prompt)]}, {"configurable": {"thread_id": "eval"}})
            times.append(time.time() - t)
            plan = out.get("file_plan")
            text = "\n".join(str(m.content) for m in out.get("messages", []))
            if plan:
                text += "\n" + "\n".join(f"{o['op']} {o.get('src') or ''} {o['dst']}" for o in plan["operations"])
            got_kind = "plan" if plan else ("read" if seen_tools and tool else "reply")
            low = text.lower()
            found = all(any(a.lower() in low for a in (n if isinstance(n, tuple) else (n,))) for n in needles)
            wanted = tool if isinstance(tool, tuple) else (tool,)
            ok = (tool is None or any(t in seen_tools for t in wanted)) and got_kind == kind and found
            passed += ok
            print(f"  {'PASS' if ok else 'FAIL'}  tools={seen_tools or '-'}  {prompt[:55]}")
            if not ok:
                print("        output: " + text.replace("\n", " | ")[:300])

    n = len(CASES)
    print(f"\nScore: {passed}/{n} · avg {sum(times) / n:.2f}s per request")
    return 0 if passed >= n - 1 else 2  # target: at most one miss


if __name__ == "__main__":
    sys.exit(main())
