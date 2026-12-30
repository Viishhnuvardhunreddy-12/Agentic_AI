"""Do questions about pictures work on this laptop?

    python -m benchmarks.picture_check                  # three pictures it draws itself
    python -m benchmarks.picture_check ~/Downloads/bill.jpg "what is the total?"

Shows what Tesseract reads, what the picture model answers, how long it takes and how much of the model is
on the graphics card. Nothing is kept.
"""

from __future__ import annotations

import io
import sys
import tempfile
import time
from pathlib import Path

from langchain_core.messages import HumanMessage
from PIL import Image, ImageDraw, ImageFont

from app.config import get_settings
from app.llm import OllamaUnavailable, check_ollama
from app.main import build_picture_agent
from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools import ocr
from app.tools.pictures import PictureError, PictureStore, picture_message, text_of
from benchmarks.telugu_check import running

ROWS = (("SRI SAI STORES", "", ""), ("Rice 5 kg", "1", "385.00"), ("Toor dal 1 kg", "2", "296.00"),
        ("Sunflower oil 1 L", "1", "164.00"), ("Milk 500 ml", "4", "112.00"), ("TOTAL", "", "957.00"))


def _png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def bill() -> bytes:
    """A shop bill, a little tilted like a photo."""
    image = Image.new("RGB", (700, 460), "#fbfaf5")
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=24)
    for i, row in enumerate(ROWS):
        for x, text in zip((40, 420, 540), row):
            draw.text((x, 40 + i * 64), text, font=font, fill="#222222")
    return _png(image.rotate(3, expand=True, fillcolor="#6b5a48", resample=Image.BICUBIC))


def shapes() -> bytes:
    image = Image.new("RGB", (640, 400), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((60, 100, 260, 300), fill="red")
    draw.rectangle((380, 100, 580, 300), fill="blue")
    return _png(image)


def maths() -> bytes:
    """A page with formulas, which the text reader can't read: the picture model copies it."""
    image = Image.new("RGB", (560, 300), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    for i, line in enumerate(("6x + 2y = 2λx,   2x + 6y = 2λy", "This is an eigenvalue problem. It needs", "(3 − λ)² − 1 = 0",
                              "λ = 4: y = x,   λ = 2: y = −x", "So the maximum is 4 and the minimum is 2.")):
        draw.text((30, 25 + i * 52), line, font=font, fill="black")
    return _png(image)


CHECKS = ((bill, (("How much did the toor dal cost?", ("296",)), ("What is the total?", ("957",)),
                  ("What do the rice and the oil cost together?", ("549",)))),
          (shapes, (("Which shapes and colours do you see?", ("red", "blue")),)),
          (maths, (("explain this", ("λ=4", "λ=2")),)))


def main(argv: list[str]) -> int:
    settings = get_settings()
    try:
        check_ollama(settings)
    except OllamaUnavailable as exc:
        print(f"❌ {exc}")
        return 1
    checks = CHECKS
    if argv:
        path, question = Path(argv[0]).expanduser(), " ".join(argv[1:]) or "What is in this picture?"
        if not path.is_file():
            print(f"❌ There is no file {path}")
            return 1
        checks = ((path.read_bytes, ((question, ()),)),)

    ok = total = 0
    size, on_gpu = 0.0, 0
    with tempfile.TemporaryDirectory() as folder:
        agent = build_picture_agent(settings, PathGuard(folder), AuditLog(Path(folder) / "audit.jsonl"),
                                    PictureStore(Path(folder) / "pictures"))
        print(f"Text reader: {'ready, ' + ', '.join(sorted(agent.reader.installed() - {'osd'})) if agent.reader.available() else '❌ missing. Run: ' + ocr.INSTALL}")
        print(f"Picture model: {settings.picture_model or '(switched off)'}"
              f"{'' if agent.eyes.ready() else f' ❌ not installed. Run: ollama pull {settings.picture_model}'}\n")
        for make, questions in checks:
            messages: list = []
            for question, expected in questions:
                try:
                    asked = HumanMessage(question) if messages else picture_message(question, agent.store.add(make()))
                except PictureError as exc:
                    print(f"❌ {exc}")
                    return 1
                started = time.monotonic()
                got = agent.node({"messages": [*messages, asked]}, {"configurable": {"thread_id": "check"}})["messages"]
                loaded = running(settings, settings.picture_model)
                size, on_gpu = loaded if loaded[0] else (size, on_gpu)  # a maths page ends with the other model
                took, answer = time.monotonic() - started, str(got[-1].content)
                if not messages and text_of(got[-1]):
                    print("Text in the picture:\n" + "\n".join(f"    {line}" for line in text_of(got[-1]).splitlines()) + "\n")
                messages += got if len(got) > 1 else [asked, *got]
                good = all(word in answer.lower().replace(" ", "") for word in expected)
                ok, total = ok + good, total + 1
                print(f"{'PASS' if good else 'FAIL'}  {question}  ({took:.1f} s)\n      {answer}\n")
    print(f"Memory: {size:.1f} GB, {on_gpu}% on the graphics card")
    if not argv:
        print(f"Pictures: {ok}/{total}")
    return 0 if ok == total else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
