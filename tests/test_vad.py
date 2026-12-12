"""Speech detection: recording stops after a pause; hands-free listens by itself.

A fake model ("speech" = loud) stands in for Silero; one test loads the real bundled model.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.security.audit import AuditLog
from app.voice import ListenTimeout, RecordingCancelled, VoiceError
from app.voice.audio_io import AudioIO
from app.voice.speech_to_text import SAMPLE_RATE
from app.voice.vad import FRAME, SpeechDetector, silero_probabilities
from app.voice.voice_interface import VoiceSession
from tests.test_voice import FakeWhisper, make_tts, model_dir, stt_with  # noqa: F401


def loud_is_speech(audio: np.ndarray) -> np.ndarray:
    frames = audio.reshape(-1, FRAME)
    return (np.abs(frames).mean(axis=1) > 0.05).astype(np.float32)


def sound(seconds: float, loud: bool) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    return np.full(n, 0.3 if loud else 0.001, dtype=np.float32)


def detector(**kw) -> SpeechDetector:
    return SpeechDetector(loud_is_speech, **kw)


def feed_in_blocks(d: SpeechDetector, audio: np.ndarray, block: int = 1600) -> None:
    for i in range(0, len(audio), block):
        d.feed(audio[i:i + block])


def test_speech_starts_and_ends_after_a_pause():
    d = detector(end_silence_s=1.0)
    feed_in_blocks(d, sound(2.0, False))
    assert not d.started and len(d.audio()) == 0
    feed_in_blocks(d, sound(1.5, True))
    assert d.started and not d.ended
    feed_in_blocks(d, sound(0.5, False))             # a short pause between words
    feed_in_blocks(d, sound(1.0, True))
    assert not d.ended
    feed_in_blocks(d, sound(1.2, False))             # the speaker has finished
    assert d.ended
    seconds = len(d.audio()) / SAMPLE_RATE
    assert 3.0 < seconds < 4.6  # the speech, its pauses and a short pre-roll; not the 2 s before


def test_a_click_is_not_speech():
    d = detector()
    feed_in_blocks(d, np.concatenate([sound(0.06, True), sound(2.0, False)]))
    assert not d.started


def test_audio_before_the_speech_is_not_kept():
    d = detector(preroll_s=0.3)
    feed_in_blocks(d, sound(30.0, False))
    assert len(d._frames) <= 32  # only about a second is ever held while waiting


def test_the_bundled_silero_model_loads_and_ignores_noise():
    prob = silero_probabilities()
    noise = (np.random.default_rng(0).standard_normal(SAMPLE_RATE) * 0.002).astype(np.float32)
    p = prob(noise[: 31 * FRAME])
    assert p.shape == (31,) and float(p.max()) < 0.5


# ---------------------------------------------------------------- recording with detection
class FakeStream:
    def __init__(self, callback, audio):
        self.callback, self.audio = callback, audio

    def __enter__(self):
        for i in range(0, len(self.audio), 1600):  # the sound card delivers blocks
            block = self.audio[i:i + 1600]
            self.callback(block.reshape(-1, 1), len(block), None, None)
        return self

    def __exit__(self, *a):
        return False


def fake_io(audio: np.ndarray, max_seconds: float = 60) -> AudioIO:
    io = AudioIO.__new__(AudioIO)
    io.sd = SimpleNamespace(InputStream=lambda callback, **kw: FakeStream(callback, audio))
    io.input_device, io.output_device, io.max_seconds = None, None, max_seconds
    return io


def test_recording_stops_by_itself_when_the_speaker_pauses():
    audio = np.concatenate([sound(0.5, False), sound(1.0, True), sound(1.5, False), sound(5.0, True)])
    got = fake_io(audio).record_speech(detector(end_silence_s=1.0), enter_pressed=lambda _t: False)
    assert got is not None and len(got) / SAMPLE_RATE < 3.0  # the later speech is not included


def test_handsfree_gives_up_when_nobody_speaks(monkeypatch):
    clock = iter(range(0, 1000))
    monkeypatch.setattr("app.voice.audio_io.time.monotonic", lambda: float(next(clock)))
    with pytest.raises(ListenTimeout, match="No speech for 5 seconds"):
        fake_io(sound(1.0, False)).record_speech(detector(), wait_s=5, enter_pressed=lambda _t: False)


def test_enter_before_speaking_records_nothing_and_ctrl_c_cancels():
    assert fake_io(sound(1.0, False)).record_speech(detector(), enter_pressed=lambda _t: True) is None

    def ctrl_c(_t):
        raise KeyboardInterrupt

    with pytest.raises(RecordingCancelled):
        fake_io(sound(1.0, True)).record_speech(detector(), enter_pressed=ctrl_c)


# ---------------------------------------------------------------- the voice session
class RecordingIO:
    def __init__(self, audio):
        self.audio, self.waits = audio, []

    def record_speech(self, det, *, wait_s=None):
        self.waits.append(wait_s)
        feed_in_blocks(det, self.audio)
        out = det.audio()
        return out if len(out) else None

    def play(self, audio, rate):
        pass


def test_session_uses_detection_and_handsfree_waits(tmp_path, model_dir):  # noqa: F811
    tts, _ = make_tts(tmp_path, {"en": "en_US-x"})
    io = RecordingIO(np.concatenate([sound(1.0, True), sound(1.2, False)]))
    voice = VoiceSession(stt_with(model_dir, FakeWhisper([("en", 0.9)], "what time is it")), tts, io,
                         AuditLog(tmp_path / "a.jsonl"), detector=detector, handsfree_wait_s=20)
    assert voice.listen().text == "what time is it"
    assert voice.listen(handsfree=True).text == "what time is it"
    assert io.waits == [None, 20]
    io.audio = sound(1.0, False)  # Enter pressed before anyone spoke
    assert voice.listen(handsfree=True).text == ""


def test_handsfree_needs_detection(tmp_path, model_dir):  # noqa: F811
    tts, _ = make_tts(tmp_path, {"en": "en_US-x"})
    voice = VoiceSession(stt_with(model_dir, FakeWhisper([("en", 0.9)])), tts, RecordingIO(sound(1, True)),
                         AuditLog(tmp_path / "a.jsonl"))
    assert not voice.can_detect_speech
    with pytest.raises(VoiceError, match="speech detection"):
        voice.listen(handsfree=True)


def test_cli_handsfree_pauses_after_silence(capsys):
    from app.main import listen_handsfree

    class Voice:
        def listen(self, handsfree=False):
            raise ListenTimeout("No speech for 30 seconds.")

    assert listen_handsfree(Voice()) == ("", False)
    assert "Hands-free paused" in capsys.readouterr().out
