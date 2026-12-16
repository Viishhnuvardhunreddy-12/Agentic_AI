"""Voice session: push-to-talk in, spoken replies out. Used by the CLI (and the web UI later).

A spoken request goes through exactly the same graph as a typed one: same router, same
agents, same approval rules. Approvals are still answered by typing y or n, never by voice
(a misheard "yes" must not move or replace files).

A chat answer is spoken sentence by sentence while the model is still writing the rest
(`speak_part`, a background thread), so the first words come after a second or two instead
of after the whole answer. Other replies (research, documents) are spoken whole (`say`).
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Sequence
from typing import Any

from app.security.audit import AuditLog
from app.voice import VoiceError
from app.voice.speech_to_text import LANGUAGE_NAMES, SpeechToText, Transcript
from app.voice.text_to_speech import REST_ON_SCREEN, TextToSpeech, script_language, speakable

log = logging.getLogger(__name__)

APPROVAL_NOTICE = "I need your approval. Please read the plan on the screen and type y or n."


class VoiceSession:
    def __init__(self, stt: SpeechToText, tts: TextToSpeech, io: Any, audit: AuditLog,
                 *, thread_id: Callable[[], str] = lambda: "",
                 detector: Callable[[], Any] | None = None, handsfree_wait_s: float = 30) -> None:
        self.stt = stt
        self.detector = detector  # makes a SpeechDetector; None = press Enter to stop
        self.handsfree_wait_s = handsfree_wait_s
        self.tts = tts
        self.io = io
        self.audit = audit
        self.thread_id = thread_id
        # background speech: (round, text); stop_speaking() starts a new round, so sentences
        # queued before it are skipped
        self._queue: queue.Queue[tuple[int, str]] = queue.Queue()
        self._round = 0
        self._worker: threading.Thread | None = None
        self.begin_turn()

    @property
    def can_detect_speech(self) -> bool:
        return self.detector is not None

    def listen(self, wait: Callable[[str], Any] = input, *, handsfree: bool = False) -> Transcript:
        """Record one request and turn it into text. With speech detection the recording ends
        after a pause; hands-free also starts by itself (ListenTimeout when nobody speaks)."""
        if self.detector is not None:
            print("  listening (hands-free)... speak now, or press Enter to type" if handsfree
                  else "  recording... it stops when you pause (Enter stops it too)")
            audio = self.io.record_speech(self.detector(),
                                          wait_s=self.handsfree_wait_s if handsfree else None)
            if audio is None:
                return Transcript("")  # Enter before anyone spoke
        elif handsfree:
            raise VoiceError("Hands-free needs speech detection (ASSISTANT_VOICE_AUTO_STOP=true).")
        else:
            audio = self.io.record_until_enter(wait)
        result = self.stt.transcribe(audio)
        # what was said is the chat message itself; the audit log only notes that voice was used
        self.audit.record("voice_input", thread_id=self.thread_id(), seconds=round(result.audio_s, 1),
                          language=result.language, chars=len(result.text),
                          took_s=round(result.took_s, 1))
        return result

    # ------------------------------------------------------------------ whole replies
    def say(self, texts: Sequence[str]) -> None:
        self.wait_until_quiet()  # after any sentence still being spoken
        for text in texts:
            try:
                audio, rate, _lang = self.tts.synthesize(text)
                self.io.play(audio, rate)
            except VoiceError as exc:
                print(f"  ({exc})")
                return

    def notify_approval(self) -> None:
        self.say([APPROVAL_NOTICE])

    def speak_reply(self, text: str) -> None:
        """Speak a whole reply in the background and return at once, so the next step of the
        turn (the weather search after the clock's answer) doesn't wait for the speech.
        Long replies are cut by the voice itself ("the rest is on the screen")."""
        if text.strip():
            self._enqueue(text)

    # ------------------------------------------------------------------ live chat answers
    def begin_turn(self) -> None:
        """A new answer: its spoken length starts from zero."""
        self._spoken_chars = 0
        self._full = False
        self._warned = False

    def speak_part(self, piece: str) -> None:
        """Speak one sentence of an answer that is still being written. Returns at once.
        Spoken text stops at the same length as a whole reply ("the rest is on the screen")."""
        language = script_language(piece)
        spoken = speakable(piece, 10**6, language)  # only to measure; synthesize() cleans it
        if not spoken or self._full:
            return
        if not self.tts.has_voice(language):
            if self._warned:
                return  # say "I can't read this aloud" once, not once per sentence
            self._warned = True
        elif self._spoken_chars and self._spoken_chars + len(spoken) > self.tts.max_chars:
            self._full = True
            piece = REST_ON_SCREEN.get(language, REST_ON_SCREEN["en"]).strip()
        self._spoken_chars += len(spoken)
        self._enqueue(piece)

    def _enqueue(self, text: str) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._speak_queued, name="speech", daemon=True)
            self._worker.start()
        self._queue.put((self._round, text))

    def _speak_queued(self) -> None:
        while True:
            round_, text = self._queue.get()
            try:
                if round_ != self._round:
                    continue  # stopped before its turn came
                audio, rate, _lang = self.tts.synthesize(text)
                if round_ == self._round:
                    self.io.play(audio, rate)
            except VoiceError as exc:
                if round_ == self._round:
                    print(f"\n  ({exc})")
                    self._round += 1  # don't repeat the same error for every sentence
            except Exception:  # keep the speech thread alive whatever happens
                log.exception("Speaking a sentence failed")
            finally:
                self._queue.task_done()

    def wait_until_quiet(self) -> None:
        """Wait until every queued sentence has been spoken. Ctrl+C stops the speech."""
        try:
            with self._queue.all_tasks_done:
                while self._queue.unfinished_tasks:
                    self._queue.all_tasks_done.wait(0.1)  # short waits, so Ctrl+C gets through
        except KeyboardInterrupt:
            self.stop_speaking()
            print("  (speech stopped)")

    def stop_speaking(self) -> None:
        """Drop the sentences not spoken yet and stop the one playing now."""
        self._round += 1
        stop = getattr(self.io, "stop", None)
        if stop is not None:
            stop()

    @staticmethod
    def describe(t: Transcript) -> str:
        name = LANGUAGE_NAMES.get(t.language, t.language or "?")
        model = f" by Whisper {t.model}" if t.model else ""
        return f"{name}, {t.audio_s:.1f} s of audio, understood in {t.took_s:.1f} s{model}"
