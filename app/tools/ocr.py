"""Reading the text in a picture with Tesseract (no model, no internet).

Tesseract is a small program from Ubuntu's packages (Apache-2.0) that only reads letters. It gets prices and names
right where the picture model guesses (it said 580 for a price of 296.00), so numbers in an answer come from here.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
import statistics
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image, ImageOps, ImageStat

logger = logging.getLogger(__name__)

INSTALL = "sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-tel"
TIMEOUT_S = 60
GOOD = 88          # average confidence at which English alone is good enough
SURE = 40          # words below this confidence are left out
WORK_SIZE, MAX_SIZE = 1800, 3000   # small pictures are enlarged, big ones reduced (longest side in pixels)
TILT = 0.6         # degrees
MORE = 1.08        # the other layout is used when it finds this much more text
CELL_GAP = 1.3     # a gap of this many letter heights separates two cells

Run = Callable[..., str]


@dataclass(frozen=True)
class Word:
    line: object
    x: int
    y: int
    w: int
    h: int
    conf: float
    text: str


@dataclass(frozen=True)
class ReadText:
    text: str
    confidence: int
    language: str


def run_tesseract(args: list[str], data: bytes | None = None) -> str:
    """Runs the program with fixed arguments: no shell, and the picture goes in through stdin. One thread:
    several wait for each other in a busy loop, and with the model running on the same CPU a page took
    more than 20 s instead of 0.4 s."""
    done = subprocess.run(["tesseract", *args], input=data, capture_output=True, timeout=TIMEOUT_S, check=True,
                          env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "OMP_THREAD_LIMIT": "1"})
    return done.stdout.decode("utf-8", "replace")


def _words(table: str) -> list[Word]:
    found = []
    for row in table.splitlines()[1:]:
        c = row.split("\t")
        if len(c) == 12 and c[0] == "5" and c[11].strip():
            found.append(Word((c[2], c[3], c[4]), *(int(v) for v in c[6:10]), float(c[10]), c[11].strip()))
    return found


def _lines(words: list[Word]) -> list[list[Word]]:
    lines: dict[object, list[Word]] = {}
    for word in words:
        lines.setdefault(word.line, []).append(word)
    return list(lines.values())


_PRICE = re.compile(r"\d[\d,]*\.\d\d")


def join_words(words: list[Word]) -> str:
    """Line by line; a wide gap becomes a tab, so the cells of a table stay apart. A lone 1 in front of a
    price is often read as a letter ("Rice i 385.00")."""
    out = []
    wide = CELL_GAP * statistics.median([w.h for w in words] or [0])
    for line in _lines(words):
        texts = [w.text for w in line]
        for i, after in enumerate(texts[1:]):
            if texts[i] in ("i", "l", "I", "|") and _PRICE.fullmatch(after):
                texts[i] = "1"
        gaps = ["\t" if b.x - (a.x + a.w) > wide else " " for a, b in zip(line, line[1:])]
        out.append("".join(t + gap for t, gap in zip(texts, [*gaps, ""])))
    return "\n".join(out)


def confidence(words: list[Word]) -> float:
    letters = sum(len(w.text) for w in words)
    return sum(w.conf * len(w.text) for w in words) / letters if letters else 0.0


def _found(words: list[Word]) -> int:
    """How many letters were read with some confidence."""
    return sum(len(w.text) for w in words if w.conf >= SURE)


def _number_lines(words: list[Word]) -> int:
    return sum(not any(ch.isalpha() for ch in line) for line in join_words(words).splitlines())


def needs_rows(words: list[Word]) -> bool:
    """Prices that were read as a column of their own, apart from the things they belong to."""
    return _number_lines(words) >= 2


def tilt(words: list[Word]) -> float:
    """How many degrees the lines of text lean."""
    angles = []
    for line in _lines(words):
        a, b = line[0], line[-1]
        if b.x - a.x > 100:
            angles.append(math.degrees(math.atan2((b.y + b.h / 2) - (a.y + a.h / 2),
                                                  (b.x + b.w / 2) - (a.x + a.w / 2))))
    return statistics.median(angles) if angles else 0.0


def _prepare(picture: bytes) -> Image.Image:
    gray = ImageOps.exif_transpose(Image.open(io.BytesIO(picture))).convert("L")
    if ImageStat.Stat(gray).median[0] < 110:  # light text on a dark screen
        gray = ImageOps.invert(gray)
    longest = max(gray.size)
    scale = min(max(1.0, min(3.0, WORK_SIZE / longest)), MAX_SIZE / longest)
    if abs(scale - 1) > 0.05:
        gray = gray.resize((max(1, round(gray.width * scale)), max(1, round(gray.height * scale))), Image.LANCZOS)
    return gray


class TextReader:
    def __init__(self, run: Run = run_tesseract, languages: tuple[str, ...] = ("tel", "hin")) -> None:
        self._run, self._others = run, languages
        self._installed: set[str] | None = None

    def installed(self) -> set[str]:
        """Languages on this computer; empty when the program is missing (asked again next time)."""
        if not self._installed:
            try:
                self._installed = set(self._run(["--list-langs"]).splitlines()[1:])
            except (OSError, subprocess.SubprocessError):
                return set()
        return self._installed

    def available(self) -> bool:
        return "eng" in self.installed()

    def _scan(self, image: Image.Image, language: str, layout: int = 3) -> list[Word]:
        data = io.BytesIO()
        image.save(data, "PNG", compress_level=1)
        return _words(self._run(["-", "-", "--psm", str(layout), "-l", language, "tsv"], data.getvalue()))

    def read(self, picture: bytes) -> ReadText | None:
        """The text in the picture, or None when Tesseract is missing or fails. Two layouts are tried: the
        usual one reads pages well, but it once left out a bill's whole column of prices."""
        if not self.available():
            return None
        try:
            image = _prepare(picture)
            language, words = "eng", self._scan(image, "eng")
            if confidence(words) < GOOD:
                for other in self._others:
                    if other in self.installed():
                        tried = self._scan(image, f"{other}+eng")
                        if confidence(tried) > confidence(words) + 3:
                            language, words = f"{other}+eng", tried
            lean = tilt(words)
            if abs(lean) > TILT:
                image = image.rotate(lean, expand=True, fillcolor=255, resample=Image.BICUBIC)
                words = self._scan(image, language)
            block = self._scan(image, language, layout=6)  # the whole picture as one block of rows
            if _found(block) > MORE * _found(words) or (
                    needs_rows(words) and _number_lines(block) < _number_lines(words)):
                words = block
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logger.warning("Tesseract could not read a picture: %s", exc)
            return None
        sure = [w for w in words if w.conf >= SURE]
        return ReadText(join_words(sure), round(confidence(sure)), language) if sure else ReadText("", 0, "")
