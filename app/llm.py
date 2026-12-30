"""Local model access through Ollama. No cloud providers are used anywhere."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from langchain_ollama import ChatOllama

from app.config import Settings
from app.timing import ModelCallLogger


class OllamaUnavailable(RuntimeError):
    pass


def installed_models(settings: Settings) -> set[str]:
    """The names of the models Ollama has on this laptop."""
    url = settings.ollama_base_url.rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=5) as resp:
        return {m["name"] for m in json.loads(resp.read()).get("models", [])}


def loaded_models(settings: Settings) -> set[str]:
    """The names of the models that are in memory now."""
    url = settings.ollama_base_url.rstrip("/") + "/api/ps"
    with urllib.request.urlopen(url, timeout=2) as resp:
        return {m["name"] for m in json.loads(resp.read()).get("models", [])}


def check_ollama(settings: Settings) -> None:
    """Fail early with a helpful message if Ollama is down or the model isn't pulled."""
    try:
        models = installed_models(settings)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OllamaUnavailable(
            f"Cannot reach Ollama at {settings.ollama_base_url} ({exc}).\n"
            "Start it with: sudo systemctl start ollama"
        ) from exc
    if settings.model not in models and f"{settings.model}:latest" not in models:
        raise OllamaUnavailable(
            f"Model '{settings.model}' is not pulled.\nRun: ollama pull {settings.model}"
        )


def make_chat_model(settings: Settings, *, temperature: float | None = None,
                    max_tokens: int | None = None, model: str | None = None) -> ChatOllama:
    """`model`: another model than the default one (the Telugu model)."""
    return ChatOllama(
        model=model or settings.model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature if temperature is None else temperature,
        num_ctx=settings.num_ctx,
        # every call should have a cap: without one a Telugu chat reply ran for 8 minutes
        # (until the context was full) and kept the GPU busy after Ctrl+C
        num_predict=max_tokens,
        keep_alive=settings.keep_alive,
        reasoning=False,  # never use hidden "thinking" in the tool/route loop
        client_kwargs={"timeout": settings.request_timeout_s},
        callbacks=[ModelCallLogger()],
    )
