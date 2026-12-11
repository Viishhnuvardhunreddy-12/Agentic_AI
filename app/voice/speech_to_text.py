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
from collections.abc import Callable, Sequence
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
    def __init__(self, model_dir: Path, *, languages: Sequence[str] = ("en", "te", "hi"),
                 language: str = "auto", threads: int = 6, beam_size: int = 5,
                 retry_temperatures: bool = False,
                 loader: Callable[[Path, int], Any] = _load_whisper) -> None:
        self.model_dir = Path(model_dir)
        self.languages = tuple(languages)
        self.language = language
        self.threads = threads
        self.beam_size = beam_size
        # Whisper normally retries a bad result at higher temperatures (more random). On the
        # laptop a Telugu sentence took 23.5 s that way and still came out as ",-.": one pass
        # at temperature 0 keeps every answer at about 2-3 s; a failure is reported instead.
        self.temperature = [0.0, 0.2, 0.4] if retry_temperatures else 0.0
        self._loader = loader
        self._model: Any = None

    def set_language(self, language: str) -> None:
        if language != "auto" and language not in self.languages:
            raise VoiceError(f"Choose auto or one of: {', '.join(self.languages)}.")
        self.language = language

    def model(self) -> Any:
        if self._model is None:
            if not (self.model_dir / "model.bin").is_file():
                raise VoiceError(f"The speech-to-text model isn't downloaded yet ({self.model_dir}). "
                                 "Run: python -m app.voice.download")
            started = time.perf_counter()
            self._model = self._loader(self.model_dir, self.threads)
            log.info("Whisper model %s loaded in %.1f s", self.model_dir.name, time.perf_counter() - started)
        return self._model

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
        segments, _info = self.model().transcribe(
            audio, language=language, beam_size=self.beam_size, vad_filter=True,
            condition_on_previous_text=False, temperature=self.temperature)
        text = " ".join(s.text.strip() for s in segments).strip()
        took = time.perf_counter() - started
        if not has_words(text):
            log.info("No words recognised (%s, %.1f s of audio): %r", language, seconds, text[:40])
            return Transcript("", language, prob, seconds, took, scores, unclear=True)
        return Transcript(text, language, prob, seconds, took, scores)
