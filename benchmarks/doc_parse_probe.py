#!/usr/bin/env python3
"""Diagnose the document agent's first model call (the request JSON).

Streams the model's RAW output live, token by token, once with the old schema (optional
fields) and once with the strict schema the app now uses (every field required). Each
run stops after 300 tokens or 90 seconds, so this can never hang.

Usage (project root, venv active):
    python -m benchmarks.doc_parse_probe
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request

from langchain_core.messages import HumanMessage

from app.agents.document_agent import PARSE_PROMPT, DocRequest, format_for_parser, strict_schema
from app.config import get_settings

REQUEST = "Write a short report about solar panels as a PDF"


def probe(label: str, schema: dict, settings) -> None:
    body = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": PARSE_PROMPT},
            {"role": "user", "content": format_for_parser([HumanMessage(REQUEST)])},
        ],
        "format": schema,
        "stream": True,
        "think": False,
        "keep_alive": settings.keep_alive,
        "options": {"temperature": 0.0, "num_ctx": settings.num_ctx, "num_predict": 300},
    }
    req = urllib.request.Request(settings.ollama_base_url.rstrip("/") + "/api/chat",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    print(f"\n=== {label} ===")
    start, first, out, n, done = time.time(), None, [], 0, {}
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            for line in resp:
                if time.time() - start > 90:
                    print("\n[stopped: 90 s limit]")
                    break
                chunk = json.loads(line)
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    first = first or time.time()
                    n += 1
                    out.append(piece)
                    sys.stdout.write(piece if piece.strip() else repr(piece))  # make blanks visible
                    sys.stdout.flush()
                if chunk.get("done"):
                    done = chunk
                    break
    except Exception as exc:
        print(f"\n[error: {exc}]")
    text = "".join(out)
    print(f"\n--- {n} chunks, first after {((first or time.time()) - start):.1f}s, "
          f"total {time.time() - start:.1f}s, done_reason={done.get('done_reason')}, "
          f"eval_count={done.get('eval_count')}")
    try:
        print("valid DocRequest:", DocRequest.model_validate_json(text).model_dump())
    except Exception as exc:
        print(f"NOT valid JSON for DocRequest: {str(exc)[:200]}")


def main() -> int:
    settings = get_settings()
    print(f"model {settings.model} · request: {REQUEST!r}")
    probe("old schema (optional fields)", DocRequest.model_json_schema(), settings)
    probe("strict schema (all fields required, as the app now uses)", strict_schema(DocRequest), settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
