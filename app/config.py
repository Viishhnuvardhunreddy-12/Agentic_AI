"""Application settings.

Every tunable value lives here and can be overridden in a `.env` file or with an
environment variable prefixed with ASSISTANT_, e.g. ASSISTANT_MODEL=qwen3:8b.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ASSISTANT_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (local Ollama only) ---
    model: str = "qwen3:4b-instruct-2507-q4_K_M"
    ollama_base_url: str = "http://127.0.0.1:11434"
    num_ctx: int = Field(8192, ge=1024, le=32768)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    router_temperature: float = Field(0.0, ge=0.0, le=2.0)
    keep_alive: str = "5m"
    request_timeout_s: float = Field(120.0, gt=0)

    # --- Conversation ---
    max_history_messages: int = Field(20, ge=2, description="messages sent to the chat model")
    router_context_messages: int = Field(4, ge=1, description="recent messages the router sees")

    # --- Paths (runtime data, git-ignored) ---
    data_dir: Path = PROJECT_ROOT / "data"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # --- Logging ---
    log_level: str = "INFO"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
