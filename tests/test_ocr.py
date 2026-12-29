"""Reading the text in a picture with Tesseract (app/tools/ocr.py)."""

from __future__ import annotations

import io
import shutil
import subprocess

import pytest
from PIL import Image, ImageDraw, ImageFont

from app.tools.ocr import INSTALL, ReadText, TextReader, Word, join_words, needs_rows, run_tesseract

HEAD = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"


def tsv(*rows):
    """(line, x, conf, text) -> Tesseract's table."""
    return "\n".join([HEAD, *(f"5\t1\t1\t1\t{line}\t{i}\t{x}\t{line * 50}\t60\t20\t{conf}\t{text}"
                              for i, (line, x, conf, text) in enumerate(rows))])


class FakeRun:
    """Stands in for the program: answers by language, records the calls."""

    def __init__(self, answers, languages="eng\nhin\ntel\nosd"):
        self.answers, self.languages, self.calls = answers, languages, []

    def __call__(self, args, data=None):
        self.calls.append(args)
        if "--list-langs" in args:
            return "List of available languages (4):\n" + self.languages
        language, layout = args[args.index("-l") + 1], args[args.index("--psm") + 1]
        return self.answers.get((language, layout)) or self.answers.get(language, HEAD)


def picture(size=(400, 300), color="white"):
    out = io.BytesIO()
    Image.new("RGB", size, color).save(out, "PNG")
    return out.getvalue()


ENGLISH = tsv((1, 10, 95, "TOTAL"), (1, 300, 96, "957.00"))
GOOD_TELUGU = tsv((1, 10, 93, "నీ"), (1, 80, 92, "స్నేహితుడు"))
BAD = tsv((1, 10, 35, "VD"), (1, 80, 44, "SEYS"))


def test_english_is_read_in_one_pass():
    run = FakeRun({"eng": ENGLISH})
    assert TextReader(run).read(picture()) == ReadText("TOTAL\t957.00", 96, "eng")
    assert {c[c.index("-l") + 1] for c in run.calls if "-l" in c} == {"eng"}


def test_the_layout_that_finds_more_text_is_used():
    """Seen with a bill: the usual layout left out the whole column of prices, without any warning."""
    lost = tsv((1, 10, 95, "TOTAL"))
    assert TextReader(FakeRun({("eng", "3"): lost, ("eng", "6"): ENGLISH})).read(picture()).text == "TOTAL\t957.00"
    page = tsv((1, 10, 95, "left"), (2, 10, 95, "right"))   # a page with two columns: about the same text,
    mixed = tsv((1, 10, 95, "left"), (1, 300, 95, "right"))  # so the reading order of the usual one counts
    assert TextReader(FakeRun({("eng", "3"): page, ("eng", "6"): mixed})).read(picture()).text == "left\nright"

def test_another_language_is_tried_when_english_makes_no_sense():
    run = FakeRun({"eng": BAD, "tel+eng": GOOD_TELUGU, "hin+eng": BAD})
    got = TextReader(run).read(picture())
    assert got.text == "నీ స్నేహితుడు" and got.language == "tel+eng"


def test_only_installed_languages_are_used():
    run = FakeRun({"eng": BAD}, languages="eng\nosd")
    TextReader(run).read(picture())
    assert {c[c.index("-l") + 1] for c in run.calls if "-l" in c} == {"eng"}


def test_words_it_is_not_sure_of_are_left_out():
    run = FakeRun({"eng": tsv((1, 10, 95, "Milk"), (1, 80, 20, "~|"), (1, 200, 94, "112.00"), (2, 10, 12, "%%"))})
    assert TextReader(run).read(picture()).text == "Milk\t112.00"


def test_a_picture_without_text():
    run = FakeRun({"eng": HEAD, "tel+eng": HEAD, "hin+eng": tsv((1, 10, 20, "x"))})
    assert TextReader(run).read(picture()) == ReadText("", 0, "")


def test_the_program_is_missing_or_fails():
    def missing(_args, _data=None):
        raise FileNotFoundError("tesseract")
    reader = TextReader(missing)
    assert not reader.available() and reader.read(picture()) is None
    assert "sudo apt install tesseract-ocr" in INSTALL and "tesseract-ocr-tel" in INSTALL


def test_prices_read_apart_from_their_rows():
    apart = [Word(1, 0, 0, 50, 20, 90, "Rice"), Word(2, 300, 0, 50, 20, 90, "385.00"), Word(3, 300, 40, 50, 20, 90, "296.00")]
    assert needs_rows(apart)  # two lines with nothing but numbers
    assert not needs_rows([Word(1, 0, 0, 50, 20, 90, "Rice"), Word(1, 300, 0, 50, 20, 90, "385.00")])
    assert join_words(apart) == "Rice\n385.00\n296.00"


def test_a_wide_gap_starts_a_new_cell():
    words = [Word(1, 0, 0, 60, 20, 90, "Rice"), Word(1, 68, 0, 40, 20, 90, "5"), Word(1, 300, 0, 10, 20, 90, "1"),
             Word(1, 420, 0, 60, 20, 90, "385.00")]
    assert join_words(words) == "Rice 5\t1\t385.00"


def test_a_lone_one_before_a_price():
    row = lambda *texts: [Word(1, i * 60, 0, 50, 20, 90, t) for i, t in enumerate(texts)]
    assert join_words(row("Rice", "i", "385.00")) == "Rice 1 385.00"
    assert join_words(row("I", "paid", "385.00")) == "I paid 385.00"
    assert join_words(row("Part", "I", "2026")) == "Part I 2026"


def test_the_program_is_called_safely(monkeypatch):
    seen = {}

    def fake_run(args, **kw):
        seen.update(kw, args=args)
        return subprocess.CompletedProcess(args, 0, b"ok", b"")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert run_tesseract(["-", "-"], b"picture") == "ok"
    assert seen["args"][0] == "tesseract" and "shell" not in seen and seen["timeout"] <= 60
    assert seen["env"]["OMP_THREAD_LIMIT"] == "1"  # more threads are 50 times slower on a busy CPU


# ---------------------------------------------------------------- the real program
real = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract isn't installed")


def bill(angle=0, dark=False):
    im = Image.new("RGB", (620, 420), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
    for i, (what, n, price) in enumerate([("Rice 5 kg", "1", "385.00"), ("Toor dal 1 kg", "2", "296.00"),
                                          ("Milk 500 ml", "4", "112.00"), ("TOTAL", "", "793.00")]):
        for x, t in ((40, what), (350, n), (470, price)):
            d.text((x, 60 + i * 60), t, font=font, fill="black")
    im = im.rotate(angle, expand=True, fillcolor="white", resample=Image.BICUBIC)
    if dark:
        im = Image.eval(im, lambda v: 255 - v)
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


@real
def test_no_column_is_lost():
    from benchmarks.picture_check import bill as check_bill
    text = TextReader().read(check_bill()).text
    for row in ("Toor dal 1 kg\t2\t296.00", "Milk 500 ml\t4\t112.00", "TOTAL\t957.00"):
        assert row in text, text


@real
@pytest.mark.parametrize("options", [{}, {"angle": 4}, {"angle": -3}, {"dark": True}])
def test_a_bill_is_read_row_by_row(options):
    text = TextReader().read(bill(**options)).text
    for row in ("Rice 5 kg\t1\t385.00", "Toor dal 1 kg\t2\t296.00", "Milk 500 ml\t4\t112.00", "TOTAL\t793.00"):
        assert row in text, text
