"""Voice modules with fake models and fake audio: no microphone, speakers or downloads."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.security.audit import AuditLog
from app.voice import VoiceError
from app.voice.audio_io import resample
from app.voice.speech_to_text import SAMPLE_RATE, SpeechToText
from app.voice.text_to_speech import TextToSpeech, script_language, speakable
from app.voice.voice_interface import APPROVAL_NOTICE, VoiceSession


def speech(seconds=1.0):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class FakeWhisper:
    def __init__(self, scores, text="hello there"):
        self.scores, self.text, self.calls = scores, text, []

    def detect_language(self, audio, vad_filter=False):
        return self.scores[0][0], self.scores[0][1], self.scores

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        return iter([SimpleNamespace(text=f" {self.text} ")]), None


def add_model(models_dir, size):
    d = models_dir / f"whisper-{size}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.bin").write_bytes(b"x")


@pytest.fixture
def model_dir(tmp_path):
    """The voice models folder with only Whisper "small" downloaded."""
    add_model(tmp_path / "models", "small")
    return tmp_path / "models"


def stt_with(model_dir, fake, **kw):
    return SpeechToText(model_dir, loader=lambda _p, _t: fake, **kw)


def test_language_is_limited_to_the_users_languages(model_dir):
    # Whisper's top guess is Urdu; code picks the best allowed language (Hindi)
    fake = FakeWhisper([("ur", 0.6), ("hi", 0.3), ("en", 0.05)], text="नमस्ते")
    t = stt_with(model_dir, fake).transcribe(speech())
    assert t.language == "hi" and t.text == "नमस्ते"
    assert fake.calls[0]["language"] == "hi" and fake.calls[0]["vad_filter"] is True


def test_fixed_language_skips_detection(model_dir):
    fake = FakeWhisper([("en", 0.9)])
    stt = stt_with(model_dir, fake)
    stt.set_language("te")
    assert stt.transcribe(speech()).language == "te"
    with pytest.raises(VoiceError):
        stt.set_language("fr")


def test_silence_and_short_audio_give_no_text(model_dir):
    fake = FakeWhisper([("en", 0.9)])
    stt = stt_with(model_dir, fake)
    assert stt.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32)).text == ""
    assert stt.transcribe(speech(0.1)).text == ""
    assert fake.calls == []


def test_missing_model_explains_the_download(tmp_path):
    with pytest.raises(VoiceError, match="python -m app.voice.download"):
        SpeechToText(tmp_path / "nothing").model()


def test_script_language():
    assert script_language("The weather is nice today.") == "en"
    assert script_language("నమస్కారం, ఎలా ఉన్నారు?") == "te"
    assert script_language("नमस्ते, आप कैसे हैं? (Gemini 4)") == "hi"


def test_speakable_drops_sources_links_and_markup():
    text = ("## Answer\n\nGemini 4 has **four** models [1][2]. See https://x.org now.\n\n"
            "Sources:\n[1] A - https://a.org\n[2] B - https://b.org")
    said = speakable(text)
    assert said == "Answer. Gemini 4 has four models . See now."
    long = "This is one sentence. " * 60
    cut = speakable(long, max_chars=100)
    assert cut.endswith("The rest is on the screen.") and len(cut) < 140


class FakeVoice:
    pass


def make_tts(tmp_path, voices):
    for name in voices.values():
        if name:
            (tmp_path / f"{name}.onnx").write_bytes(b"x")
    said = []

    def synth(voice, text):
        said.append((voice.lang, text))
        return np.ones(10, dtype=np.int16), 22050

    loader = lambda p: SimpleNamespace(lang=p.stem)  # noqa: E731
    return TextToSpeech(voices, tmp_path, loader=loader, synth=synth), said


def test_voice_follows_the_script(tmp_path):
    tts, said = make_tts(tmp_path, {"en": "en_US-x", "te": "te_IN-y", "hi": ""})
    assert tts.synthesize("నమస్కారం")[2] == "te"
    assert said[-1] == ("te_IN-y", "నమస్కారం")
    # no Hindi voice downloaded: English voice says so instead of mangling Devanagari
    _, _, used = tts.synthesize("नमस्ते")
    assert used == "en" and "can't read this answer aloud" in said[-1][1]


def test_no_voice_at_all(tmp_path):
    tts, _ = make_tts(tmp_path, {"en": ""})
    with pytest.raises(VoiceError, match="app.voice.download"):
        tts.synthesize("hello")


def test_resample_to_16k():
    out = resample(np.ones(48000, dtype=np.float32), 48000)
    assert len(out) == 16000 and out.dtype == np.float32


class FakeIO:
    def __init__(self, audio):
        self.audio, self.played = audio, []

    def record_until_enter(self, wait=None):
        return self.audio

    def play(self, audio, rate):
        self.played.append(len(audio))


def test_session_listens_and_speaks(tmp_path, model_dir):
    audit = AuditLog(tmp_path / "audit.jsonl")
    tts, said = make_tts(tmp_path, {"en": "en_US-x"})
    io = FakeIO(speech(2.0))
    session = VoiceSession(stt_with(model_dir, FakeWhisper([("en", 0.9)], "move my pdfs")), tts, io, audit)
    heard = session.listen()
    assert heard.text == "move my pdfs" and "English" in session.describe(heard)
    event = audit.tail(1)[0]
    assert event["event"] == "voice_input" and event["chars"] == 12
    assert "move my pdfs" not in str(event)          # what was said is not in the audit log
    session.say(["Done."])
    session.notify_approval()
    assert [t for _, t in said] == ["Done.", APPROVAL_NOTICE] and len(io.played) == 2


def test_punctuation_only_is_reported_as_unclear(model_dir):
    # seen on the laptop: Telugu detected (0.92) but Whisper returned ",-."
    fake = FakeWhisper([("te", 0.92)], text=",-.")
    t = stt_with(model_dir, fake).transcribe(speech())
    assert t.text == "" and t.unclear and t.language == "te"


def test_one_pass_at_temperature_zero_by_default(model_dir):
    fake = FakeWhisper([("en", 0.9)])
    stt_with(model_dir, fake).transcribe(speech())
    assert fake.calls[0]["temperature"] == 0.0
    fake2 = FakeWhisper([("en", 0.9)])
    stt_with(model_dir, fake2, retry_temperatures=True).transcribe(speech())
    assert fake2.calls[0]["temperature"] == [0.0, 0.2, 0.4]


class Named(FakeWhisper):
    def __init__(self, name, scores, text):
        super().__init__(scores, text)
        self.name = name


def test_small_detects_and_turbo_writes_telugu(model_dir):
    add_model(model_dir, "large-v3-turbo")
    small = Named("small", [("te", 0.92), ("en", 0.01)], ",-.")
    turbo = Named("turbo", [("en", 0.36)], "నమస్కారం మీరు ఎలా ఉన్నారు")
    loaded = []

    def loader(path, _threads):
        loaded.append(path.name)
        return turbo if "turbo" in path.name else small

    stt = SpeechToText(model_dir, per_language={"te": "large-v3-turbo"}, loader=loader)
    t = stt.transcribe(speech())
    assert t.language == "te" and t.text.startswith("నమస్కారం") and t.model == "large-v3-turbo"
    assert turbo.calls[0]["language"] == "te" and small.calls == []   # small only detected
    # English stays on small, and turbo is loaded once
    small.scores, small.text = [("en", 0.8)], "hello"
    assert stt.transcribe(speech()).model == "small"
    assert loaded == ["whisper-small", "whisper-large-v3-turbo"]


def test_missing_bigger_model_falls_back_to_default(model_dir):
    fake = FakeWhisper([("hi", 0.9)], "नमस्ते")
    stt = stt_with(model_dir, fake, per_language={"hi": "large-v3-turbo"})
    assert stt.transcribe(speech()).model == "small"


def test_repetition_loop_is_unclear(model_dir):
    # "small" on Telugu, seen on the laptop
    fake = FakeWhisper([("te", 0.9)], "వార్లు" + "లు" * 60)
    t = stt_with(model_dir, fake).transcribe(speech())
    assert t.text == "" and t.unclear
    ok = FakeWhisper([("en", 0.9)], "Is there anything else that you can say to me about optimization theory?")
    assert stt_with(model_dir, ok).transcribe(speech()).text.startswith("Is there")


def test_ctrl_c_while_recording_cancels(monkeypatch):
    from app.voice import RecordingCancelled
    from app.voice.audio_io import AudioIO

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    io = AudioIO.__new__(AudioIO)
    io.sd = SimpleNamespace(InputStream=lambda **kw: Stream())
    io.input_device, io.max_seconds = None, 60

    def ctrl_c(_prompt):
        raise KeyboardInterrupt

    with pytest.raises(RecordingCancelled):
        io.record_until_enter(ctrl_c)


def test_the_open_command_of_a_found_conversation_is_not_spoken():
    from app.voice.text_to_speech import speakable

    text = 'I found 1 earlier chat about "Nipah":\n\n1. "what is Nipah" (15 December 2026)\n/open chat-1a2b3c4d'
    assert speakable(text) == 'I found 1 earlier chat about "Nipah": 1. "what is Nipah" (15 December 2026)'
