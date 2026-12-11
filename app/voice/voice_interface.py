"""Voice session: push-to-talk in, spoken replies out. Used by the CLI (and the web UI later).

A spoken request goes through exactly the same graph as a typed one: same router, same
agents, same approval rules. Approvals are still answered by typing y or n, never by voice
(a misheard "yes" must not move or replace files).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from app.security.audit import AuditLog
from app.voice import VoiceError
from app.voice.speech_to_text import LANGUAGE_NAMES, SpeechToText, Transcript
from app.voice.text_to_speech import TextToSpeech

log = logging.getLogger(__name__)

APPROVAL_NOTICE = "I need your approval. Please read the plan on the screen and type y or n."


class VoiceSession:
    def __init__(self, stt: SpeechToText, tts: TextToSpeech, io: Any, audit: AuditLog,
                 *, thread_id: Callable[[], str] = lambda: "") -> None:
        self.stt = stt
        self.tts = tts
        self.io = io
        self.audit = audit
        self.thread_id = thread_id

    def listen(self, wait: Callable[[str], Any] = input) -> Transcript:
        audio = self.io.record_until_enter(wait)
        result = self.stt.transcribe(audio)
        # what was said is the chat message itself; the audit log only notes that voice was used
        self.audit.record("voice_input", thread_id=self.thread_id(), seconds=round(result.audio_s, 1),
                          language=result.language, chars=len(result.text),
                          took_s=round(result.took_s, 1))
        return result

    def say(self, texts: Sequence[str]) -> None:
        for text in texts:
            try:
                audio, rate, _lang = self.tts.synthesize(text)
                self.io.play(audio, rate)
            except VoiceError as exc:
                print(f"  ({exc})")
                return

    def notify_approval(self) -> None:
        self.say([APPROVAL_NOTICE])

    @staticmethod
    def describe(t: Transcript) -> str:
        name = LANGUAGE_NAMES.get(t.language, t.language or "?")
        model = f" by Whisper {t.model}" if t.model else ""
        return f"{name}, {t.audio_s:.1f} s of audio, understood in {t.took_s:.1f} s{model}"
