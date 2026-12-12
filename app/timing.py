"""Where the time goes: each graph step and each model call is measured and logged.

Seen on the laptop: one Telugu chat reply took 8 minutes (no length cap; it ran until the
context was full) and nothing showed where the time went. Now logs/assistant.log has lines like

    step research took 12.4 s
    model call: 1.2 s load, 812 prompt tokens, 233 tokens in 7.9 s (29.5/s), stopped: stop

and `--debug` prints the steps of each turn ("[time: supervisor 1.0 s, research 12.4 s]").
"""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger(__name__)

_steps: list[tuple[str, float]] = []  # one user at a time (CLI), so a module list is enough


def timed(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a graph node so its duration is logged. functools.wraps keeps the signature,
    which LangGraph reads to decide whether to pass `config`."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:  # also when the node pauses for approval (interrupt raises)
            seconds = time.monotonic() - started
            _steps.append((name, seconds))
            log.info("step %s took %.1f s", name, seconds)
    return wrapper


def take_steps() -> list[tuple[str, float]]:
    """The steps measured since the last call (and forget them)."""
    out = list(_steps)
    _steps.clear()
    return out


def describe_steps(steps: list[tuple[str, float]]) -> str:
    return ", ".join(f"{name} {seconds:.1f} s" for name, seconds in steps)


class ModelCallLogger(BaseCallbackHandler):
    """Logs Ollama's own numbers for every model call: load time, prompt size, tokens written,
    speed and why it stopped ("length" = it hit the output cap)."""

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            meta = response.generations[0][0].message.response_metadata
        except (AttributeError, IndexError):
            return
        ns = 1e9
        written = meta.get("eval_count") or 0
        writing = (meta.get("eval_duration") or 0) / ns
        speed = f" ({written / writing:.1f}/s)" if writing else ""
        log.info("model call: %.1f s load, %s prompt tokens, %s tokens in %.1f s%s, stopped: %s",
                 (meta.get("load_duration") or 0) / ns, meta.get("prompt_eval_count", "?"),
                 written, writing, speed, meta.get("done_reason", "?"))


def was_cut_off(message: Any) -> bool:
    """True when the model stopped because it reached the output cap."""
    meta = getattr(message, "response_metadata", None) or {}
    return meta.get("done_reason") == "length"
