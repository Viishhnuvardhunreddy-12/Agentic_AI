from __future__ import annotations

from app.config import Settings


def test_defaults_are_local_only():
    s = Settings(_env_file=None)
    assert s.ollama_base_url.startswith("http://127.0.0.1")
    assert s.model == "qwen3:4b-instruct-2507-q4_K_M"


def test_env_override(monkeypatch):
    monkeypatch.setenv("ASSISTANT_MODEL", "qwen3:8b")
    monkeypatch.setenv("ASSISTANT_NUM_CTX", "4096")
    s = Settings(_env_file=None)
    assert s.model == "qwen3:8b"
    assert s.num_ctx == 4096
