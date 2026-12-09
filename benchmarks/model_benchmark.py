#!/usr/bin/env python3
"""Stage 2: benchmark local Ollama models for tool-calling reliability and speed.

Runs fully locally against Ollama at http://127.0.0.1:11434. Uses only the Python
standard library, so no pip installs are needed.

What it measures per model:
  * tool selection accuracy  - did it call the right tool?
  * argument accuracy        - are the required arguments present and correct?
  * no-tool restraint        - does it answer directly when no tool is needed?
  * structured JSON output   - does it return valid JSON matching a schema?
  * speed                    - generation tokens/second, time to load
  * memory                   - VRAM vs RAM split reported by Ollama

Usage:
  python3 benchmarks/model_benchmark.py                       # default: qwen3:4b
  python3 benchmarks/model_benchmark.py qwen3:4b qwen3:8b llama3.2:3b
  python3 benchmarks/model_benchmark.py --think qwen3:4b      # leave thinking on

Models must already be pulled (`ollama pull <model>`). Results are printed as a
table and saved to benchmarks/results/<timestamp>.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

OLLAMA_URL = "http://127.0.0.1:11434"
REQUEST_TIMEOUT_S = 300
NUM_CTX = 8192

SYSTEM_PROMPT = (
    "You are a local personal assistant. Use a tool when the user asks for an "
    "action on files, documents or the web. If no tool is needed, answer directly. "
    "All file paths are relative to the user's workspace."
)

# --------------------------------------------------------------------------- tools
# A realistic subset of the assistant's future tools. Nothing is executed:
# we only check which tool the model *chooses* and with what arguments.


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = [
    _tool("create_folder", "Create a new folder.",
          {"path": {"type": "string", "description": "Folder path to create"}}, ["path"]),
    _tool("move_file", "Move or rename a file.",
          {"source": {"type": "string"}, "destination": {"type": "string"}},
          ["source", "destination"]),
    _tool("search_files", "Find files by name pattern or extension inside a folder.",
          {"folder": {"type": "string"},
           "pattern": {"type": "string", "description": "Glob such as *.pdf"}},
          ["folder", "pattern"]),
    _tool("organize_by_type", "Sort all files in a folder into subfolders by file type.",
          {"folder": {"type": "string"}}, ["folder"]),
    _tool("find_duplicates", "Find duplicate files in a folder.",
          {"folder": {"type": "string"}}, ["folder"]),
    _tool("read_document", "Read the text of a PDF, DOCX, MD or TXT file.",
          {"path": {"type": "string"}}, ["path"]),
    _tool("create_document", "Create a document file with the given content.",
          {"path": {"type": "string"},
           "format": {"type": "string", "enum": ["pdf", "docx", "md", "txt", "xlsx"]},
           "title": {"type": "string"},
           "content": {"type": "string"}},
          ["path", "format", "content"]),
    _tool("web_search", "Search the internet for current information.",
          {"query": {"type": "string"}}, ["query"]),
    _tool("fetch_webpage", "Download a webpage and extract its main text.",
          {"url": {"type": "string"}}, ["url"]),
]

# --------------------------------------------------------------------------- cases
# expect_tool=None means the model should NOT call a tool.
# args: required arg -> substring that must appear (case-insensitive), or None = just present.

CASES = [
    {"id": "folder_create", "prompt": "Create a folder called projects/agentic_ai",
     "expect_tool": "create_folder", "args": {"path": "agentic_ai"}},
    {"id": "organize_downloads", "prompt": "Organize my Downloads folder by file type.",
     "expect_tool": "organize_by_type", "args": {"folder": "downloads"}},
    {"id": "find_pdfs", "prompt": "Find all PDF documents in Documents.",
     "expect_tool": "search_files", "args": {"folder": "documents", "pattern": "pdf"}},
    {"id": "move_file", "prompt": "Move report.docx from Downloads into the Reports folder.",
     "expect_tool": "move_file", "args": {"source": "report.docx", "destination": "reports"}},
    {"id": "duplicates", "prompt": "Are there any duplicate files in my Pictures folder?",
     "expect_tool": "find_duplicates", "args": {"folder": "pictures"}},
    {"id": "read_pdf", "prompt": "Summarize the file Documents/contract.pdf for me.",
     "expect_tool": "read_document", "args": {"path": "contract.pdf"}},
    {"id": "make_md", "prompt": "Write a short markdown note named notes/todo.md listing: buy milk, call mom.",
     "expect_tool": "create_document", "args": {"path": "todo.md", "format": "md", "content": "milk"}},
    {"id": "make_docx", "prompt": "Create a Word document report.docx titled 'Weekly Update' saying the project is on track.",
     "expect_tool": "create_document", "args": {"path": "report.docx", "format": "docx", "content": "track"}},
    {"id": "web_news", "prompt": "What is the latest news about the NVIDIA RTX 50 series?",
     "expect_tool": "web_search", "args": {"query": "rtx"}},
    {"id": "web_weather", "prompt": "Search the web for today's weather in Hyderabad.",
     "expect_tool": "web_search", "args": {"query": "hyderabad"}},
    {"id": "fetch_url", "prompt": "Get the main text from https://example.com/article",
     "expect_tool": "fetch_webpage", "args": {"url": "example.com"}},
    {"id": "no_tool_math", "prompt": "What is 17 times 23?", "expect_tool": None, "args": {}},
    {"id": "no_tool_chat", "prompt": "Hi! How are you today?", "expect_tool": None, "args": {}},
    {"id": "no_tool_explain", "prompt": "Explain what a Python virtual environment is in one sentence.",
     "expect_tool": None, "args": {}},
]

# Structured output test: the supervisor/router will rely on this.
# "reason" comes first so the model reasons briefly *before* committing to an intent
# (Ollama's JSON grammar emits keys in schema order).
ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "One short sentence."},
        "intent": {"type": "string", "enum": ["chat", "files", "research", "document", "multi_step"]},
    },
    "required": ["reason", "intent"],
}
ROUTER_PROMPT = """You route requests for a personal assistant. Pick exactly one intent:
- chat: small talk, jokes, opinions, or questions answerable from general knowledge. No tools.
- files: create, move, rename, search, organize or find duplicates of files/folders on this computer.
- research: needs current or external information from the web (news, latest versions, prices, weather).
- document: create, read or summarize a PDF/DOCX/MD/TXT/XLSX file from content the user already gave.
- multi_step: the request needs two or more of the above in sequence (e.g. research then write a report).
Reply only with JSON: {"reason": "<one short sentence>", "intent": "<intent>"}."""
ROUTER_CASES = [
    ("Organize my Downloads folder", "files"),
    ("Research the best budget laptops of 2026 and write a PDF report", "multi_step"),
    ("What's new in Python 3.14?", "research"),
    ("Tell me a joke", "chat"),
    ("Create a DOCX summary of my meeting notes text below: we agreed on Friday.", "document"),
]

# --------------------------------------------------------------------------- ollama


def ollama_post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        OLLAMA_URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
        return json.loads(resp.read())


def ollama_get(path: str) -> dict:
    with urllib.request.urlopen(OLLAMA_URL + path, timeout=30) as resp:
        return json.loads(resp.read())


def chat(model: str, messages: list[dict], think: bool, **extra) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"num_ctx": NUM_CTX, "temperature": 0},
        **extra,
    }
    if not think:
        payload["think"] = False
    return ollama_post("/api/chat", payload)


def gpu_memory_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def loaded_model_info(model: str) -> dict:
    """Return size / size_vram from /api/ps for the given model."""
    try:
        for m in ollama_get("/api/ps").get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return {"size_mb": m.get("size", 0) // 2**20, "vram_mb": m.get("size_vram", 0) // 2**20}
    except (urllib.error.URLError, TimeoutError):
        pass
    return {}


def unload(model: str) -> None:
    try:
        ollama_post("/api/generate", {"model": model, "keep_alive": 0})
    except (urllib.error.URLError, TimeoutError):
        pass


# --------------------------------------------------------------------------- scoring


def score_tool_case(case: dict, resp: dict) -> dict:
    calls = resp.get("message", {}).get("tool_calls") or []
    expected = case["expect_tool"]
    result = {"id": case["id"], "called": [c["function"]["name"] for c in calls]}

    if expected is None:
        result["tool_ok"] = not calls
        result["args_ok"] = result["tool_ok"]
        return result

    match = next((c for c in calls if c["function"]["name"] == expected), None)
    result["tool_ok"] = match is not None
    if not match:
        result["args_ok"] = False
        return result

    args = match["function"].get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    result["args"] = args
    ok = True
    for key, needle in case["args"].items():
        val = args.get(key)
        if val is None or (needle and needle.lower() not in str(val).lower()):
            ok = False
    result["args_ok"] = ok
    return result


def tokens_per_second(resp: dict) -> float | None:
    count, dur = resp.get("eval_count"), resp.get("eval_duration")
    if count and dur:
        return count / (dur / 1e9)
    return None


# --------------------------------------------------------------------------- runner


def benchmark_model(model: str, think: bool) -> dict:
    print(f"\n=== {model} (thinking {'on' if think else 'off'}) ===")
    unload(model)
    time.sleep(1)
    vram_before = gpu_memory_used_mib()

    t0 = time.time()
    warm = chat(model, [{"role": "user", "content": "Say OK."}], think)
    load_s = round(time.time() - t0, 1)
    mem = loaded_model_info(model)
    vram_after = gpu_memory_used_mib()

    tool_results, speeds, latencies, out_tokens, thinking_chars = [], [], [], [], []
    for case in CASES:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": case["prompt"]}]
        t = time.time()
        try:
            resp = chat(model, msgs, think, tools=TOOLS)
        except (urllib.error.URLError, TimeoutError) as exc:
            tool_results.append({"id": case["id"], "tool_ok": False, "args_ok": False, "error": str(exc)})
            print(f"  {case['id']:<20} ERROR {exc}")
            continue
        latencies.append(time.time() - t)
        r = score_tool_case(case, resp)
        tool_results.append(r)
        if (tps := tokens_per_second(resp)):
            speeds.append(tps)
        out_tokens.append(resp.get("eval_count") or 0)
        thinking_chars.append(len(resp.get("message", {}).get("thinking") or ""))
        r["output_tokens"] = out_tokens[-1]
        mark = "PASS" if r["tool_ok"] and r["args_ok"] else ("ARGS" if r["tool_ok"] else "FAIL")
        print(f"  {case['id']:<20} {mark:<5} tokens={r['output_tokens']:<5} called={r['called']}")

    router_ok = 0
    router_results = []
    for prompt, expected in ROUTER_CASES:
        msgs = [
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": prompt},
        ]
        try:
            resp = chat(model, msgs, think, format=ROUTER_SCHEMA)
            parsed = json.loads(resp["message"]["content"])
            valid = isinstance(parsed, dict) and parsed.get("intent") in ROUTER_SCHEMA["properties"]["intent"]["enum"]
            correct = valid and parsed["intent"] == expected
        except (json.JSONDecodeError, KeyError, urllib.error.URLError, TimeoutError):
            parsed, valid, correct = None, False, False
        router_ok += correct
        router_results.append({"prompt": prompt, "expected": expected, "got": parsed, "valid_json": valid})
        print(f"  router: {'PASS' if correct else 'FAIL'}  expected={expected} got={parsed and parsed.get('intent')}")

    n = len(CASES)
    summary = {
        "model": model,
        "think": think,
        "load_seconds": load_s,
        "ollama_size_mb": mem.get("size_mb"),
        "ollama_vram_mb": mem.get("vram_mb"),
        "gpu_percent": round(100 * mem["vram_mb"] / mem["size_mb"]) if mem.get("size_mb") else None,
        "nvidia_smi_vram_delta_mb": (vram_after - vram_before) if None not in (vram_before, vram_after) else None,
        "tool_choice_acc": round(sum(r["tool_ok"] for r in tool_results) / n, 2),
        "tool_full_acc": round(sum(r["tool_ok"] and r["args_ok"] for r in tool_results) / n, 2),
        "router_acc": round(router_ok / len(ROUTER_CASES), 2),
        "avg_tokens_per_s": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "avg_latency_s": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "avg_output_tokens": round(sum(out_tokens) / len(out_tokens)) if out_tokens else None,
        "thinking_detected": any(thinking_chars) or "<think>" in warm.get("message", {}).get("content", ""),
        "warmup_reply": warm.get("message", {}).get("content", "")[:40],
        "tool_results": tool_results,
        "router_results": router_results,
    }
    unload(model)
    return summary


def print_table(results: list[dict]) -> None:
    cols = [
        ("model", 22), ("tool_choice_acc", 11), ("tool_full_acc", 11), ("router_acc", 10),
        ("avg_tokens_per_s", 9), ("avg_latency_s", 9), ("avg_output_tokens", 8),
        ("thinking_detected", 9), ("gpu_percent", 6), ("ollama_size_mb", 8),
    ]
    heads = ["model", "tool pick", "tool+args", "router", "tok/s", "latency", "out tok",
             "thinking", "GPU%", "size MB"]
    print("\n" + " ".join(h.ljust(w) for h, (_, w) in zip(heads, cols)))
    print("-" * sum(w + 1 for _, w in cols))
    for r in results:
        print(" ".join(str(r.get(k)).ljust(w) for k, w in cols))
    for r in results:
        if r.get("avg_output_tokens") and r["avg_output_tokens"] > 150:
            print(f"\nNOTE: {r['model']} averaged {r['avg_output_tokens']} output tokens per tool call "
                  "(~30-60 expected). It is probably still reasoning internally; try an "
                  "instruct / non-thinking variant.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=["qwen3:4b"])
    ap.add_argument("--think", action="store_true", help="leave model thinking/reasoning on")
    args = ap.parse_args()

    try:
        installed = {m["name"] for m in ollama_get("/api/tags").get("models", [])}
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Cannot reach Ollama at {OLLAMA_URL}: {exc}\nIs it running? Try: systemctl status ollama")
        return 1

    missing = [m for m in args.models if m not in installed and f"{m}:latest" not in installed]
    if missing:
        print(f"Not pulled yet: {', '.join(missing)}\nRun: " + " && ".join(f"ollama pull {m}" for m in missing))
        return 1

    results = [benchmark_model(m, args.think) for m in args.models]
    print_table(results)

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nFull results saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
