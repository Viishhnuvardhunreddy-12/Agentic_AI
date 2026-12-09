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

    # --- Filesystem access (Stage 4) ---
    # The assistant's own folder. Relative paths from the model resolve here.
    workspace_dir: Path = Path.home() / "assistant_workspace"
    # Extra folders the assistant may read and (with approval) change.
    # In .env use JSON: ASSISTANT_EXTRA_ROOTS='["~/Downloads", "~/Documents"]'
    extra_roots: list[Path] = [Path.home() / "Downloads", Path.home() / "Documents"]
    max_plan_operations: int = Field(500, ge=1, description="refuse plans that touch more files")
    max_listing_entries: int = Field(200, ge=10, description="cap on items shown by read tools")
    max_hash_bytes: int = Field(500 * 2**20, ge=1, description="skip larger files when hashing")

    # --- Logging ---
    log_level: str = "INFO"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def audit_log(self) -> Path:
        return self.logs_dir / "audit.jsonl"

    @property
    def trash_dir(self) -> Path:
        return self.workspace_dir.expanduser() / ".trash"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_dir.expanduser().mkdir(parents=True, exist_ok=True)
        self.trash_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
