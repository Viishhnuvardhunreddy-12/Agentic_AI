"""Speech to text with faster-whisper (a fast Whisper implementation on CTranslate2).

Runs on the CPU in int8, so the GPU stays free for the chat model. The model is read from
data/voice_models/ only (`local_files_only`): it is downloaded once with
`python -m app.voice.download`, and using voice never touches the internet afterwards.

Language: the user speaks English, Telugu or Hindi. Whisper knows about 100 languages and
small models often mistake Hindi for Urdu or Marathi, and Telugu for Tamil or Kannada.
Code therefore asks Whisper for its language scores and picks the best ALLOWED language,
then transcribes with that language fixed.
"""

from __future__ import annotations

import logging
import time
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.voice import VoiceError

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000  # Whisper works on 16 kHz mono audio
MIN_SECONDS = 0.4
SILENCE_RMS = 0.003   # below this the recording is treated as silence

LANGUAGE_NAMES = {"en": "English", "te": "Telugu", "hi": "Hindi"}


@dataclass
class Transcript:
    text: str
    language: str = ""
    language_prob: float = 0.0
    audio_s: float = 0.0
    took_s: float = 0.0
    scores: list[tuple[str, float]] = field(default_factory=list)  # allowed languages only
    unclear: bool = False  # sound was there, but no words came out
    model: str = ""        # the Whisper size that wrote the text


def is_repetitive(text: str) -> bool:
    """A stuck decoder repeats itself ("లులులులు..." from "small" on Telugu). Whisper's own test:
    text that compresses more than 2.4 times is a repetition loop, not speech."""
    data = text.encode("utf-8")
    return len(data) > 60 and len(data) / len(zlib.compress(data)) > 2.4


def has_words(text: str) -> bool:
    """Whisper sometimes returns only punctuation (",-." for Telugu on the laptop)."""
    return sum(ch.isalpha() for ch in text) >= 2


def whisper_model_dir(models_dir: Path, size: str) -> Path:
    return Path(models_dir) / f"whisper-{size}"


def _load_whisper(path: Path, threads: int) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(str(path), device="cpu", compute_type="int8",
                        cpu_threads=threads, local_files_only=True)


class SpeechToText:
    """Two Whisper sizes working together (measured on the laptop):

    * the default model ("small") picks the language: it scored Telugu 0.92, Hindi 0.94 and
      English 0.7, while large-v3-turbo scored a Telugu sentence 0.00 (it said "English") and
      took about 4 s longer for the detection alone;
    * each language is then transcribed by its own model: English by "small" (correct and
      about 2 s), Telugu and Hindi by "large-v3-turbo" ("small" wrote Telugu as ",-." or
      "లులులు..."; turbo wrote recognisable Telugu in about 5 s).
    A language model that isn't downloaded falls back to the default one. Bigger models are
    loaded on first use only, so English-only use never pays their memory (about 1 GB more).
    """

    def __init__(self, models_dir: Path, *, default: str = "small",
                 per_language: Mapping[str, str] | None = None,
                 languages: Sequence[str] = ("en", "te", "hi"),
                 language: str = "auto", threads: int = 6, beam_size: int = 5,
                 retry_temperatures: bool = False,
                 loader: Callable[[Path, int], Any] = _load_whisper) -> None:
        self.models_dir = Path(models_dir)
        self.default = default
        self.per_language = dict(per_language or {})
        self.languages = tuple(languages)
        self.language = language
        self.threads = threads
        self.beam_size = beam_size
        # Whisper normally retries a bad result at higher temperatures (more random). On the
        # laptop a Telugu sentence took 23.5 s that way and still came out as ",-.": one pass
        # at temperature 0 keeps answers quick; a failure is reported instead.
        self.temperature = [0.0, 0.2, 0.4] if retry_temperatures else 0.0
        self._loader = loader
        self._models: dict[str, Any] = {}

    def set_language(self, language: str) -> None:
        if language != "auto" and language not in self.languages:
            raise VoiceError(f"Choose auto or one of: {', '.join(self.languages)}.")
        self.language = language

    def size_for(self, language: str) -> str:
        """The Whisper size that writes this language (default if its model isn't downloaded)."""
        size = self.per_language.get(language, self.default)
        if size != self.default and not (whisper_model_dir(self.models_dir, size) / "model.bin").is_file():
            log.warning("Whisper %s (for %s) isn't downloaded; using %s. Run: python -m app.voice.download",
                        size, language, self.default)
            return self.default
        return size

    def model(self, size: str | None = None) -> Any:
        size = size or self.default
        if size not in self._models:
            path = whisper_model_dir(self.models_dir, size)
            if not (path / "model.bin").is_file():
                raise VoiceError(f"The speech-to-text model isn't downloaded yet ({path}). "
                                 "Run: python -m app.voice.download")
            started = time.perf_counter()
            self._models[size] = self._loader(path, self.threads)
            log.info("Whisper model %s loaded in %.1f s", size, time.perf_counter() - started)
        return self._models[size]

    def pick_language(self, audio: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        if self.language != "auto":
            return self.language, 1.0, []
        try:
            _, _, scores = self.model().detect_language(audio, vad_filter=True)
        except Exception as exc:  # e.g. no speech found by the VAD
            log.warning("Language detection failed (%s); using %s", exc, self.languages[0])
            return self.languages[0], 0.0, []
        allowed = [(lang, float(p)) for lang, p in scores if lang in self.languages]
        if not allowed:
            return self.languages[0], 0.0, []
        allowed.sort(key=lambda lp: lp[1], reverse=True)
        return allowed[0][0], allowed[0][1], allowed

    def transcribe(self, audio: np.ndarray) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        seconds = len(audio) / SAMPLE_RATE
        if seconds < MIN_SECONDS or float(np.sqrt(np.mean(audio**2))) < SILENCE_RMS:
            return Transcript("", audio_s=seconds)
        started = time.perf_counter()
        language, prob, scores = self.pick_language(audio)
        size = self.size_for(language)
        segments, _info = self.model(size).transcribe(
            audio, language=language, beam_size=self.beam_size, vad_filter=True,
            condition_on_previous_text=False, temperature=self.temperature)
        text = " ".join(s.text.strip() for s in segments).strip()
        took = time.perf_counter() - started
        if not has_words(text) or is_repetitive(text):
            log.info("No usable words (%s, %s, %.1f s of audio): %r", language, size, seconds, text[:40])
            return Transcript("", language, prob, seconds, took, scores, unclear=True, model=size)
        return Transcript(text, language, prob, seconds, took, scores, model=size)
