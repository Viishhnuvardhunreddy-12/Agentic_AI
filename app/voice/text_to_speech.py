"""Text to speech with Piper (small neural voices, ONNX on the CPU).

One voice per language (English, Telugu, Hindi), chosen by the script the reply is written
in: Telugu letters -> Telugu voice, Devanagari -> Hindi voice, otherwise English. Voices are
read from data/voice_models/piper/ only; `python -m app.voice.download` fetches them once.

Only the spoken part changes: the source list, links, citation numbers and Markdown symbols
are left out, and long replies are cut at a sentence ("the rest is on screen").
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from app.tools.plain_math import plain_math
from app.voice import VoiceError

log = logging.getLogger(__name__)

_TELUGU = re.compile(r"[ఀ-౿]")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
REST_ON_SCREEN = {"en": " The rest is on the screen.", "hi": " बाकी स्क्रीन पर है।",
                  "te": " మిగతాది స్క్రీన్‌పై ఉంది."}


def script_language(text: str) -> str:
    """te / hi / en, by which script most of the letters are in."""
    te, hi = len(_TELUGU.findall(text)), len(_DEVANAGARI.findall(text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if te and te >= hi and te >= latin / 3:
        return "te"
    if hi and hi >= latin / 3:
        return "hi"
    return "en"


def speakable(text: str, max_chars: int = 700, language: str = "en") -> str:
    """The part of a reply worth hearing."""
    text = re.split(r"\n\s*Sources:\s*\n", text, maxsplit=1)[0]   # research source list
    text = re.sub(r"\(Note:[^)]*\)", "", text)
    text = re.sub(r"```.*?(?:```|\Z)", "", text, flags=re.S)       # code and tables are for the eye
    text = plain_math(re.sub(r"(?m)^\s*\|.*$", "", text))
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"^/open \S+$", "", text, flags=re.M)            # how to open a found conversation
    text = re.sub(r"\[\d{1,2}\]", "", text)                        # citations
    text = re.sub(r"(?m)^\s*#+\s*(.*?)[.:]?\s*$", r"\1.", text)     # a heading is a sentence of its own
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.M)            # bullets
    text = re.sub(r"[*_`|]+", " ", text)
    text = re.sub("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", text)  # emojis
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "), cut.rfind("। "))
    cut = cut[: end + 1] if end > max_chars // 3 else cut.rsplit(" ", 1)[0]
    return cut + REST_ON_SCREEN.get(language, REST_ON_SCREEN["en"])


def _load_piper(path: Path) -> Any:
    from piper_tts import PiperVoice

    return PiperVoice.load(path)


def _synthesize(voice: Any, text: str) -> tuple[np.ndarray, int]:
    chunks = list(voice.synthesize(text))
    if not chunks:
        return np.zeros(0, dtype=np.int16), 22050
    return np.concatenate([c.audio_int16_array for c in chunks]), chunks[0].sample_rate


class TextToSpeech:
    def __init__(self, voices: Mapping[str, str], voices_dir: Path, *, max_chars: int = 700,
                 loader: Callable[[Path], Any] = _load_piper,
                 synth: Callable[[Any, str], tuple[np.ndarray, int]] = _synthesize) -> None:
        self.voices = dict(voices)
        self.voices_dir = Path(voices_dir)
        self.max_chars = max_chars
        self._loader = loader
        self._synth = synth
        self._loaded: dict[str, Any] = {}

    def voice_path(self, language: str) -> Path:
        return self.voices_dir / f"{self.voices.get(language, '')}.onnx"

    def has_voice(self, language: str) -> bool:
        """True when this language's own voice is downloaded (no English stand-in needed)."""
        return language in self._loaded or (bool(self.voices.get(language))
                                            and self.voice_path(language).is_file())

    def _voice(self, language: str) -> tuple[str, Any]:
        """The voice for a language; English if that language's voice isn't downloaded."""
        for lang in dict.fromkeys([language, "en"]):
            if lang in self._loaded:
                return lang, self._loaded[lang]
            path = self.voice_path(lang)
            if self.voices.get(lang) and path.is_file():
                self._loaded[lang] = self._loader(path)
                return lang, self._loaded[lang]
            if self.voices.get(lang):  # configured but not downloaded
                log.warning("The %s voice isn't downloaded (%s). Run: python -m app.voice.download",
                            lang, path.name)
        raise VoiceError("No Piper voice is downloaded yet. Run: python -m app.voice.download")

    def synthesize(self, text: str) -> tuple[np.ndarray, int, str]:
        """(int16 audio, sample rate, language used). Empty audio when nothing is worth saying."""
        language = script_language(text)
        spoken = speakable(text, self.max_chars, language)
        if not spoken:
            return np.zeros(0, dtype=np.int16), 22050, language
        used, voice = self._voice(language)
        if used != language:
            # an English voice can't read Telugu or Devanagari letters: say so instead
            spoken = "I can't read this answer aloud in that language yet. Please read it on the screen."
        audio, rate = self._synth(voice, spoken)
        return audio, rate, used
