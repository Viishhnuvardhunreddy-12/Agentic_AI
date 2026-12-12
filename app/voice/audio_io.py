"""Microphone and speaker access with sounddevice (Python bindings for PortAudio).

Push-to-talk: the microphone is open ONLY between the two Enter presses. Audio is kept in
memory and never written to disk. Needs the system library: sudo apt install libportaudio2
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from app.voice import RecordingCancelled, VoiceError
from app.voice.speech_to_text import SAMPLE_RATE

log = logging.getLogger(__name__)


def _sounddevice() -> Any:
    try:
        import sounddevice as sd
    except OSError as exc:  # the PortAudio system library is missing
        raise VoiceError("The audio library is missing. Install it with: "
                         "sudo apt install libportaudio2") from exc
    except ImportError as exc:
        raise VoiceError("The sounddevice package is missing. Run: pip install -r requirements.txt") from exc
    return sd


def resample(audio: np.ndarray, rate: int, target: int = SAMPLE_RATE) -> np.ndarray:
    """Linear resampling: good enough for speech recognition."""
    if rate == target or len(audio) == 0:
        return audio.astype(np.float32)
    n = int(round(len(audio) * target / rate))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _device(value: str) -> int | str | None:
    value = (value or "").strip()
    if not value:
        return None  # the system default (PipeWire decides: built-in mic or headset)
    return int(value) if value.isdigit() else value


class AudioIO:
    def __init__(self, input_device: str = "", output_device: str = "", max_seconds: float = 60) -> None:
        self.sd = _sounddevice()
        self.input_device = _device(input_device)
        self.output_device = _device(output_device)
        self.max_seconds = max_seconds

    def record_until_enter(self, wait: Callable[[str], Any] = input) -> np.ndarray:
        """Record from the microphone until Enter (or max_seconds). Returns 16 kHz mono float32."""
        chunks: list[np.ndarray] = []
        full = threading.Event()
        rate = SAMPLE_RATE
        recorded = [0]  # samples so far, at the stream's rate

        def callback(indata, frames, _time, status) -> None:
            if status:
                log.debug("audio status: %s", status)
            if recorded[0] >= self.max_seconds * rate:
                full.set()
                return
            chunks.append(indata[:, 0].copy())
            recorded[0] += frames

        try:
            stream = self.sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                         device=self.input_device, callback=callback)
        except Exception:
            # the device doesn't offer 16 kHz: record at its own rate and convert
            rate = int(self.sd.query_devices(self.input_device, "input")["default_samplerate"])
            try:
                stream = self.sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                             device=self.input_device, callback=callback)
            except Exception as exc:
                raise VoiceError(f"I couldn't open the microphone: {exc}") from exc
        try:
            with stream:
                wait(f"  recording... press Enter to stop (max {int(self.max_seconds)} s)")
        except (KeyboardInterrupt, EOFError) as exc:  # Ctrl+C / Ctrl+D: drop the recording
            raise RecordingCancelled("Recording cancelled.") from exc
        if full.is_set():
            print(f"  (stopped at the {int(self.max_seconds)} second limit)")
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return resample(audio, rate)

    def stop(self) -> None:
        """Stop what is playing now (called from another thread than play())."""
        try:
            self.sd.stop()
        except Exception as exc:  # nothing playing, or the device went away
            log.debug("stop: %s", exc)

    def play(self, audio: np.ndarray, rate: int) -> None:
        """Play and wait. Ctrl+C stops the speech (and nothing else)."""
        if len(audio) == 0:
            return
        try:
            self.sd.play(audio, rate, device=self.output_device)
            self.sd.wait()
        except KeyboardInterrupt:
            self.sd.stop()
            print("  (speech stopped)")
        except Exception as exc:
            raise VoiceError(f"I couldn't play the audio: {exc}") from exc
