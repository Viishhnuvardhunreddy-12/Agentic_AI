from __future__ import annotations

from app.config import Settings


def test_defaults_are_local_only():
    s = Settings(_env_file=None)
    assert s.ollama_base_url.startswith("http://127.0.0.1")
    assert s.model == "qwen3:4b-instruct-2507-q4_K_M"


def test_settings_from_before_dec_2026_are_ignored(tmp_path):
    """A .env from before the documents-only change may still set the open tool's app list or the
    file agent's limits: they are ignored, and the app starts."""
    env = tmp_path / ".env"
    env.write_text('ASSISTANT_OPEN_APPS=\'{"firefox": ["firefox"]}\'\nASSISTANT_MAX_PLAN_OPERATIONS=5\n'
                   "ASSISTANT_TOOL_MAX_TOKENS=256\nASSISTANT_MODEL=qwen3:8b\n")
    s = Settings(_env_file=env)
    assert s.model == "qwen3:8b" and not hasattr(s, "open_apps") and not hasattr(s, "max_plan_operations")


def test_env_override(monkeypatch):
    monkeypatch.setenv("ASSISTANT_MODEL", "qwen3:8b")
    monkeypatch.setenv("ASSISTANT_NUM_CTX", "4096")
    s = Settings(_env_file=None)
    assert s.model == "qwen3:8b"
    assert s.num_ctx == 4096
