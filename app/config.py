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
        extra="ignore",  # e.g. ASSISTANT_OPEN_APPS from before Dec 2026 is simply ignored
    )

    # --- LLM (local Ollama only) ---
    model: str = "qwen3:4b-instruct-2507-q4_K_M"
    # Writes Telugu, which the model above can't (app/graph/telugu.py). Optional: until it is pulled
    # the first model answers. "" switches it off. Not the plain "gemma4:e2b": that is 7.2 GB.
    telugu_model: str = "gemma4:e2b-it-qat"
    # Looks at pictures the user attaches (app/agents/picture_agent.py). Must be a model with "vision";
    # the same one as above, so there is nothing more to download. "" = answer from the text only.
    picture_model: str = "gemma4:e2b-it-qat"
    ollama_base_url: str = "http://127.0.0.1:11434"
    num_ctx: int = Field(8192, ge=1024, le=32768)
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    router_temperature: float = Field(0.0, ge=0.0, le=2.0)
    # how long Ollama keeps the model loaded after a call; after "5m" the first question of a
    # break waited several seconds for a reload
    keep_alive: str = "30m"
    request_timeout_s: float = Field(120.0, gt=0)

    # --- Conversation ---
    max_history_messages: int = Field(20, ge=2, description="messages sent to the chat model")
    router_context_messages: int = Field(4, ge=1, description="recent messages the router sees")

    # facts the user asked to be remembered ("remember that my manager is Ravi"); they are sent
    # with every chat message, so their total length is limited
    memory_max_chars: int = Field(2000, ge=200, le=6000, description="total length of the saved facts")

    # --- Paths (runtime data, git-ignored) ---
    data_dir: Path = PROJECT_ROOT / "data"
    logs_dir: Path = PROJECT_ROOT / "logs"

    # --- Folders ---
    # The assistant's own folder: new documents (generated_documents/), the trash for replaced
    # versions (.trash/). Relative paths from the model resolve here.
    workspace_dir: Path = Path.home() / "assistant_workspace"
    # Extra folders the assistant may READ documents from ("summarise the PDF in Downloads").
    # It never changes, moves or deletes anything there. [] = only its own folder.
    # In .env use JSON: ASSISTANT_EXTRA_ROOTS='["~/Downloads", "~/Documents"]'
    extra_roots: list[Path] = [Path.home() / "Downloads", Path.home() / "Documents"]

    # --- Documents (Stage 5) ---
    # New documents are saved here, one subfolder per type: pdfs, docs, spreadsheets, mds, texts.
    documents_subdir: str = "generated_documents"
    doc_max_read_chars: int = Field(12_000, ge=1000, description="text from one file sent to the model")
    doc_max_pdf_pages: int = Field(30, ge=1)
    doc_max_file_mb: int = Field(50, ge=1, description="refuse to open larger documents")
    doc_max_table_rows: int = Field(500, ge=10, description="rows read from / written to a spreadsheet")
    doc_max_output_tokens: int = Field(1500, ge=200, description="length cap for a written document")
    doc_parse_max_tokens: int = Field(300, ge=100, description="length cap for the request-JSON call")
    # a worked example in maths needs about 600 to 1000 (it ended in the middle at 512); a model that
    # repeats itself is stopped earlier (app/graph/loops.py)
    chat_max_tokens: int = Field(1200, ge=64, description="length cap for a chat reply")
    # an email, letter or application the user asked for, or one rewritten in Hindi/Telugu
    # (Qwen needs several times more tokens per word in those scripts)
    chat_writing_max_tokens: int = Field(1600, ge=64, description="length cap for a written text in chat")
    picture_max_tokens: int = Field(800, ge=64, description="length cap for an answer about a picture, or a copied page")
    router_max_tokens: int = Field(120, ge=32, description="length cap for the route decision")

    # --- Web research (Stage 6) ---
    searxng_url: str = "http://127.0.0.1:8888"
    research_max_sources: int = Field(4, ge=1, le=8, description="pages read per question")
    research_chars_per_source: int = Field(2500, ge=500, description="text per page sent to the model")
    research_fetch_timeout_s: float = Field(8.0, gt=0)
    research_max_page_mb: int = Field(2, ge=1)
    research_respect_robots: bool = True

    # --- Voice (Stage 7): runs on the CPU, models downloaded once into data/voice_models ---
    # Whisper size: tiny, base, small (default), medium. Bigger = more accurate and slower.
    voice_stt_model: str = "small"  # also picks the language (good at it, and fast)
    # Languages written by a bigger model (laptop: "small" failed on Telugu, turbo worked).
    # Remove an entry to use voice_stt_model for that language too.
    voice_stt_models: dict[str, str] = {"te": "large-v3-turbo", "hi": "large-v3-turbo"}
    voice_stt_threads: int = Field(6, ge=1, le=16, description="CPU threads for speech-to-text")
    voice_stt_retry: bool = False  # Whisper's slow retries at higher temperatures (off: see STT)
    voice_languages: list[str] = ["en", "te", "hi"]  # first one is the fallback
    voice_language: str = "auto"  # or a fixed language, e.g. "te"
    # Piper voice per language (names from: python -m app.voice.download --list)
    voice_tts_voices: dict[str, str] = {
        "en": "en_US-lessac-medium", "te": "te_IN-padmavathi-medium", "hi": "hi_IN-priyamvada-medium"}
    voice_input_device: str = ""   # "" = system default; or a device number/name
    voice_output_device: str = ""
    voice_max_record_s: int = Field(60, ge=5, le=300)
    # speech detection (Silero VAD, bundled with faster-whisper): recording stops by itself
    # after a pause; /handsfree listens again after every answer
    voice_auto_stop: bool = True
    voice_end_silence_s: float = Field(1.0, ge=0.3, le=5.0, description="pause that ends a recording")
    voice_vad_threshold: float = Field(0.5, gt=0.0, lt=1.0, description="speech probability that counts as speech")
    voice_handsfree_wait_s: int = Field(30, ge=5, le=600, description="hands-free stops after this long without speech")
    # about 30 s of speech; the full reply stays on screen
    voice_max_spoken_chars: int = Field(450, ge=100, description="longer replies are cut when spoken")

    # --- Web UI (Stage 8): http://127.0.0.1:<port>, this laptop only ---
    web_port: int = Field(8765, ge=1024, le=65535)

    # --- Logging ---
    log_level: str = "INFO"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def memory_db(self) -> Path:
        return self.data_dir / "memory.sqlite"

    @property
    def pictures_dir(self) -> Path:
        return self.data_dir / "pictures"  # deleted together with their conversation

    @property
    def audit_log(self) -> Path:
        return self.logs_dir / "audit.jsonl"

    @property
    def trash_dir(self) -> Path:
        return self.workspace_dir.expanduser() / ".trash"

    @property
    def documents_dir(self) -> Path:
        return self.workspace_dir.expanduser() / self.documents_subdir

    @property
    def voice_models_dir(self) -> Path:
        return self.data_dir / "voice_models"

    @property
    def piper_voices_dir(self) -> Path:
        return self.voice_models_dir / "piper"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_dir.expanduser().mkdir(parents=True, exist_ok=True)
        self.trash_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
