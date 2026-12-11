"""Stage 7 check: microphone, speech-to-text and text-to-speech, without the chat.

    python -m benchmarks.voice_check                 # devices, record, transcribe, speak back
    python -m benchmarks.voice_check --model base    # compare Whisper sizes (download it first)
    python -m benchmarks.voice_check --speak-only    # only test the voices
    python -m benchmarks.voice_check --lang te       # force a language instead of auto
    python -m benchmarks.voice_check --model large-v3-turbo --lang te --skip-voices

Reports how loud the recording was, the detected language with its scores, how long
transcription took (real-time factor: under 1.0 means faster than you spoke), the voice
synthesis time and the peak memory of this process. Nothing is saved to disk.
"""

from __future__ import annotations

import argparse
import resource
import sys
import time

import numpy as np

from app.config import get_settings
from app.voice import VoiceError
from app.voice.speech_to_text import LANGUAGE_NAMES, SAMPLE_RATE, SpeechToText
from app.voice.text_to_speech import TextToSpeech

SAMPLES = {
    "en": "Hello! I am your local assistant. Everything I say is generated on this laptop.",
    "hi": "नमस्ते! मैं आपका लोकल असिस्टेंट हूँ। मैं सब कुछ इसी लैपटॉप पर करता हूँ।",
    "te": "నమస్కారం! నేను మీ లోకల్ అసిస్టెంట్‌ని. నేను అన్నీ ఈ ల్యాప్‌టాప్‌లోనే చేస్తాను.",
}


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="Whisper size (default: from settings)")
    ap.add_argument("--lang", default=None, help="auto, en, te or hi")
    ap.add_argument("--speak-only", action="store_true")
    ap.add_argument("--rounds", type=int, default=3, help="recordings to try")
    ap.add_argument("--skip-voices", action="store_true", help="don't play the sample sentences")
    args = ap.parse_args(argv)
    s = get_settings()

    try:
        from app.voice.audio_io import AudioIO
        io = AudioIO(s.voice_input_device, s.voice_output_device, s.voice_max_record_s)
    except VoiceError as exc:
        print(f"❌ {exc}")
        return 1
    sd = io.sd
    print("Audio devices (> = default input, < = default output):")
    print(sd.query_devices())

    tts = TextToSpeech(s.voice_tts_voices, s.piper_voices_dir, max_chars=s.voice_max_spoken_chars)
    if not args.skip_voices:
        print("\n=== Text to speech (Piper) ===")
        for lang, text in SAMPLES.items():
            if lang not in s.voice_languages:
                continue
            name = s.voice_tts_voices.get(lang) or "(no voice set)"
            try:
                started = time.perf_counter()
                audio, rate, used = tts.synthesize(text)
                took = time.perf_counter() - started
            except VoiceError as exc:
                print(f"  {LANGUAGE_NAMES[lang]}: {exc}")
                continue
            seconds = len(audio) / rate if rate else 0
            note = "" if used == lang else f"  (no {LANGUAGE_NAMES[lang]} voice yet: used English)"
            print(f"  {LANGUAGE_NAMES[lang]:<8} voice {name}: {seconds:.1f} s of speech made in {took:.2f} s{note}")
            io.play(audio, rate)

    if args.speak_only:
        print(f"\nPeak memory: {peak_mb():.0f} MB")
        return 0

    # --model: one size for everything (to compare sizes); else the app's own setup
    size = args.model or s.voice_stt_model
    per_language = {} if args.model else s.voice_stt_models
    setup = ", ".join(f"{LANGUAGE_NAMES.get(l, l)}: {m}" for l, m in per_language.items())
    print(f"\n=== Speech to text (Whisper '{size}'{' + ' + setup if setup else ''}, "
          f"CPU int8, {s.voice_stt_threads} threads) ===")
    stt = SpeechToText(s.voice_models_dir, default=size, per_language=per_language,
                       languages=s.voice_languages,
                       language=args.lang or s.voice_language, threads=s.voice_stt_threads,
                       retry_temperatures=s.voice_stt_retry)
    try:
        started = time.perf_counter()
        stt.model()
        print(f"  model loaded in {time.perf_counter() - started:.1f} s")
    except VoiceError as exc:
        print(f"❌ {exc}")
        return 1

    for i in range(1, args.rounds + 1):
        try:
            input(f"\nRound {i}/{args.rounds}: press Enter, say a sentence (any of "
                  f"{', '.join(LANGUAGE_NAMES[l] for l in s.voice_languages)}), then press Enter. ")
        except (EOFError, KeyboardInterrupt):
            break
        audio = io.record_until_enter()
        level = float(np.abs(audio).max()) if len(audio) else 0.0
        print(f"  recorded {len(audio) / SAMPLE_RATE:.1f} s, peak level {level:.2f}"
              + ("  <- very quiet: check the microphone or input volume" if level < 0.05 else ""))
        t = stt.transcribe(audio)
        if not t.text:
            if t.unclear:
                print(f"  speech heard, detected {LANGUAGE_NAMES.get(t.language, t.language)}, "
                      f"but no words came out (took {t.took_s:.1f} s)")
            else:
                print("  heard nothing (silence or too short)")
            continue
        rtf = t.took_s / t.audio_s if t.audio_s else 0
        scores = ", ".join(f"{LANGUAGE_NAMES.get(l, l)} {p:.2f}" for l, p in t.scores) or "fixed"
        print(f"  language: {LANGUAGE_NAMES.get(t.language, t.language)} (scores: {scores})")
        print(f"  text: {t.text}")
        print(f"  took {t.took_s:.1f} s, real-time factor {rtf:.2f}, written by Whisper {t.model}")
        if not args.skip_voices:
            audio_out, rate, _ = tts.synthesize(t.text)
            io.play(audio_out, rate)

    print(f"\nPeak memory of this process: {peak_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
