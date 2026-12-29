"""Does the Telugu model work well on this laptop?

    python -m benchmarks.telugu_check

Loads the second model (ASSISTANT_TELUGU_MODEL), writes three short Telugu texts to read, and shows
how much of it is on the graphics card, its speed and what switching between the two models costs.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import Settings, get_settings
from app.graph.loops import WentInCircles, mostly_telugu, stream_text
from app.graph.nodes import CHAT_SYSTEM_PROMPT
from app.graph.telugu import in_telugu
from app.llm import OllamaUnavailable, check_ollama, installed_models, make_chat_model
from app.tools.weekdays import WeekdayFixer

REQUESTS = (
    "write a letter to my friend Rahul in Telugu, inviting his family for dinner on Sunday",
    "write a short leave request to my manager in Telugu for two days",
    "explain in Telugu in two sentences why the sky is blue",
)


def running(settings: Settings, name: str) -> tuple[float, int]:
    """(size in GB, percent on the graphics card) of a loaded model."""
    with urllib.request.urlopen(settings.ollama_base_url.rstrip("/") + "/api/ps", timeout=5) as resp:
        for m in json.loads(resp.read()).get("models", []):
            if m["name"].removesuffix(":latest") == name.removesuffix(":latest"):
                return m["size"] / 1e9, round(100 * m.get("size_vram", 0) / max(m["size"], 1))
    return 0.0, 0


def answer(settings: Settings, name: str, text: str, max_tokens: int = 400) -> tuple[str, float, float, float]:
    """(the text, seconds in all, seconds to load the model, tokens per second)."""
    model, out, meta, started = make_chat_model(settings, model=name, max_tokens=max_tokens), "", {}, time.monotonic()
    prompt = [SystemMessage(CHAT_SYSTEM_PROMPT), HumanMessage(text)]
    for chunk in stream_text(model, in_telugu(prompt) if name == settings.telugu_model else prompt):
        out += str(chunk.content)
        meta = chunk.response_metadata if chunk.response_metadata.get("eval_count") else meta
    out = WeekdayFixer(text, date.today())(out)  # as in the app
    speed = meta.get("eval_count", 0) / max(meta.get("eval_duration", 0) / 1e9, 1e-6)
    return out.strip(), time.monotonic() - started, meta.get("load_duration", 0) / 1e9, speed


def main() -> int:
    settings = get_settings()
    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(f"❌ {exc}")
        return 1
    name = settings.telugu_model
    if not name:
        print("The second model is switched off (ASSISTANT_TELUGU_MODEL is empty).")
        return 1
    if not {name, f"{name}:latest"} & installed_models(settings):
        print(f"❌ {name} isn't installed. Run: ollama pull {name}")
        return 1

    print(f"Telugu model {name} · first model {settings.model}\n")
    ok = 0
    for text in REQUESTS:
        try:
            out, took, load, speed = answer(settings, name, text)
        except WentInCircles:
            print(f"FAIL  {text}\n      it kept repeating itself\n")
            continue
        good = mostly_telugu(out)
        ok += good
        print(f"{'PASS' if good else 'FAIL'}  {text}\n      {took:.1f} s (loading {load:.1f} s, {speed:.0f} tokens/s)\n\n{out}\n")
    size, on_gpu = running(settings, name)
    print(f"Memory: {size:.1f} GB, {on_gpu}% on the graphics card")
    _, back, load, _ = answer(settings, settings.model, "Say hello.", 10)
    print(f"Back to the first model: {back:.1f} s (loading {load:.1f} s)")
    print(f"\nTelugu texts: {ok}/{len(REQUESTS)}. Please read them: only you can judge how natural they are.")
    return 0 if ok == len(REQUESTS) else 2


if __name__ == "__main__":
    sys.exit(main())
