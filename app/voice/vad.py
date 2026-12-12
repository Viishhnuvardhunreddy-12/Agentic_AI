"""Voice activity detection: notice when the user starts and stops speaking.

Uses the Silero VAD model that faster-whisper already ships (assets/silero_vad_v6.onnx, run
with onnxruntime on the CPU), so no new package is needed (the `silero-vad` pip package would
pull in PyTorch, about 2 GB).

Two uses:
- auto-stop: press Enter to talk; recording ends by itself after a short silence;
- hands-free (/handsfree): after each answer the microphone listens again by itself, until
  nobody has spoken for a while.

Audio before the speech starts is kept only for a short "pre-roll" (so the first syllable isn't
cut) and is otherwise thrown away. Nothing is written to disk.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from app.voice import VoiceError
from app.voice.speech_to_text import SAMPLE_RATE

FRAME = 512  # samples per Silero frame at 16 kHz (32 ms)
_CONTEXT_FRAMES = 16  # the model starts fresh on each call: give it 0.5 s of what came before

ProbFn = Callable[[np.ndarray], np.ndarray]


def silero_probabilities() -> ProbFn:
    """Speech probability (0..1) per 512-sample frame, from faster-whisper's bundled model."""
    try:
        from faster_whisper.vad import get_vad_model

        model = get_vad_model()
    except Exception as exc:  # onnxruntime missing or the model file not found
        raise VoiceError(f"Speech detection isn't available ({exc}); press Enter to stop instead.") from exc

    def probabilities(audio: np.ndarray) -> np.ndarray:
        return np.asarray(model(audio.astype(np.float32))).reshape(-1)

    return probabilities


class SpeechDetector:
    """Feed it 16 kHz mono audio as it is recorded; it says when speech started and ended."""

    def __init__(self, prob: ProbFn, *, threshold: float = 0.5, start_s: float = 0.2,
                 end_silence_s: float = 1.0, preroll_s: float = 0.3) -> None:
        self.prob = prob
        self.threshold = threshold
        self.start_frames = max(1, round(start_s * SAMPLE_RATE / FRAME))
        self.end_frames = max(1, round(end_silence_s * SAMPLE_RATE / FRAME))
        self.keep_before = max(1, round(preroll_s * SAMPLE_RATE / FRAME)) + self.start_frames
        self.started = False
        self.ended = False
        self._pending = np.zeros(0, dtype=np.float32)
        self._frames: list[np.ndarray] = []  # pre-roll before the start, everything after it
        self._speech_run = 0
        self._silence_run = 0

    def feed(self, audio: np.ndarray) -> None:
        if self.ended:
            return
        self._pending = np.concatenate([self._pending, audio.astype(np.float32)])
        n = len(self._pending) // FRAME
        if n == 0:
            return
        new = self._pending[: n * FRAME].reshape(n, FRAME)
        self._pending = self._pending[n * FRAME:]
        context = self._frames[-_CONTEXT_FRAMES:]
        window = np.concatenate([*context, *new]) if context else new.reshape(-1)
        probs = self.prob(window)[-n:]
        for frame, p in zip(new, probs):
            self._frames.append(frame)
            self._step(float(p) >= self.threshold)
            if self.ended:
                break
        if not self.started:  # throw away what came before the pre-roll
            self._frames = self._frames[-max(self.keep_before, _CONTEXT_FRAMES):]

    def _step(self, speech: bool) -> None:
        if not self.started:
            self._speech_run = self._speech_run + 1 if speech else 0
            if self._speech_run >= self.start_frames:
                self.started = True
                self._frames = self._frames[-self.keep_before:]
            return
        self._silence_run = 0 if speech else self._silence_run + 1
        if self._silence_run >= self.end_frames:
            self.ended = True

    def audio(self) -> np.ndarray:
        """The speech so far (with its pre-roll); empty if speech never started."""
        if not self.started or not self._frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._frames)
