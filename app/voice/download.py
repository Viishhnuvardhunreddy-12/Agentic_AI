"""One-time download of the voice models (the only time voice uses the internet).

    python -m app.voice.download            # the Whisper model and the configured voices
    python -m app.voice.download --list     # Piper voices available for English, Telugu, Hindi

Files go to data/voice_models/ (git-ignored). Sources: Hugging Face
(Systran/faster-whisper-<size> and rhasspy/piper-voices), the official homes of both projects.
"""

from __future__ import annotations

import argparse
import logging
import sys

from app.config import get_settings
from app.voice.speech_to_text import LANGUAGE_NAMES, whisper_model_dir

log = logging.getLogger(__name__)


def list_voices(languages: list[str]) -> dict[str, list[str]]:
    from piper_tts.download_voices import get_voices

    names = sorted(get_voices())
    return {lang: [n for n in names if n.split("_", 1)[0] == lang] for lang in languages}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download the voice models once")
    ap.add_argument("--list", action="store_true", help="list Piper voices for your languages")
    ap.add_argument("--whisper", help="Whisper size to download instead of the configured one")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    s = get_settings()
    langs = list(s.voice_languages)

    if args.list:
        for lang, names in list_voices(langs).items():
            print(f"{LANGUAGE_NAMES.get(lang, lang)}:")
            for n in names or ["(none)"]:
                print(f"  {n}")
        return 0

    from faster_whisper import download_model
    from piper_tts.download_voices import download_voice

    sizes = [args.whisper] if args.whisper else list(dict.fromkeys([s.voice_stt_model,
                                                                      *s.voice_stt_models.values()]))
    for size in sizes:
        target = whisper_model_dir(s.voice_models_dir, size)
        if (target / "model.bin").is_file():
            print(f"Speech-to-text: Whisper '{size}' already downloaded")
            continue
        print(f"Speech-to-text: Whisper '{size}' -> {target}")
        download_model(size, output_dir=str(target))
        print("  ok")

    s.piper_voices_dir.mkdir(parents=True, exist_ok=True)
    available = {n for names in list_voices(langs).values() for n in names}
    failed = 0
    for lang in langs:
        name = s.voice_tts_voices.get(lang, "")
        if not name:
            print(f"Voice for {LANGUAGE_NAMES.get(lang, lang)}: none configured, skipped")
            continue
        if name not in available:
            failed += 1
            print(f"Voice {name!r} doesn't exist. Pick one from: python -m app.voice.download --list")
            continue
        print(f"Voice for {LANGUAGE_NAMES.get(lang, lang)}: {name}")
        download_voice(name, s.piper_voices_dir)
        print("  ok")
    print(f"Done. Models are in {s.voice_models_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
