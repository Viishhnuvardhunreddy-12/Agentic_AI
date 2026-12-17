"""Fonts for PDFs in English, Hindi and Telugu.

DejaVu Sans (the PDFs' font since Stage 5) has no Devanagari or Telugu letters, so Hindi and
Telugu text came out as empty boxes. Here every piece of text gets a font that has its letters:
DejaVu for Latin (and Greek, Cyrillic, ...), Noto Sans Devanagari for Hindi, Noto Sans Telugu
for Telugu (Ubuntu's fonts-noto-core). HarfBuzz (uharfbuzz) joins the letters (see "shaping").
Word files use `split_scripts` too, to name the Noto font for Hindi/Telugu runs.
"""

from __future__ import annotations

import functools
import logging
import threading
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

log = logging.getLogger(__name__)

LATIN = "latin"
DEVANAGARI = "deva"
TELUGU = "telu"
INDIC = (DEVANAGARI, TELUGU)

_DEJAVU = Path("/usr/share/fonts/truetype/dejavu")  # fonts-dejavu-core
_NOTO = Path("/usr/share/fonts/truetype/noto")  # fonts-noto-core
# script -> (font family name in the PDF, regular file, bold file)
FONT_FILES: dict[str, tuple[str, Path, Path]] = {
    LATIN: ("DejaVuSans", _DEJAVU / "DejaVuSans.ttf", _DEJAVU / "DejaVuSans-Bold.ttf"),
    DEVANAGARI: ("NotoSansDevanagari", _NOTO / "NotoSansDevanagari-Regular.ttf", _NOTO / "NotoSansDevanagari-Bold.ttf"),
    TELUGU: ("NotoSansTelugu", _NOTO / "NotoSansTelugu-Regular.ttf", _NOTO / "NotoSansTelugu-Bold.ttf"),
}


def font_available(script: str) -> bool:
    """True when this laptop has the regular and bold font files for the script."""
    _, regular, bold = FONT_FILES[script]
    return regular.is_file() and bold.is_file()


# Unicode blocks. The dandas (U+0964/U+0965) end sentences in Hindi AND Telugu, so they belong
# to no single script; they follow the text around them, like punctuation.
_BLOCKS = {
    DEVANAGARI: ((0x0900, 0x097F), (0xA8E0, 0xA8FF), (0x1CD0, 0x1CFF)),
    TELUGU: ((0x0C00, 0x0C7F),),
}
_DANDAS = {"\u0964", "\u0965"}


def _strong(ch: str) -> str | None:
    """The script a letter or sign belongs to; None for spaces, digits, punctuation, joiners."""
    if ch in _DANDAS:
        return None
    code = ord(ch)
    for script, ranges in _BLOCKS.items():
        if any(lo <= code <= hi for lo, hi in ranges):
            return script
    return LATIN if unicodedata.category(ch).startswith("L") else None


def has_indic(text: str) -> bool:
    """True when the text has Hindi or Telugu letters (they need shaping)."""
    return any(_strong(ch) in INDIC for ch in text)


def _everywhere(script: str, ch: str) -> bool:
    return True


def split_scripts(text: str, has_glyph: Callable[[str, str], bool] = _everywhere) -> list[tuple[str, str]]:
    """Split text into runs of one script each: [("latin", "Python "), ("deva", "एक भाषा")].

    Letters decide their own script. A space between two words of one script goes with them.
    Other characters (digits, punctuation, joiners, dandas) follow the nearest letter of their
    own word, else the nearest letter before them (else after). A character the chosen script's
    font doesn't have goes to a font that does (`has_glyph(script, ch)`): "$" to DejaVu, a danda
    after an English word to the Devanagari font.
    """
    if not text:
        return []
    scripts = _resolve(text)
    runs: list[tuple[str, str]] = []
    for ch, script in zip(text, scripts):
        if not has_glyph(script, ch):
            script = next((s for s in (LATIN, *INDIC) if has_glyph(s, ch)), script)
        if runs and runs[-1][0] == script:
            runs[-1] = (script, runs[-1][1] + ch)
        else:
            runs.append((script, ch))
    return runs


def _resolve(text: str) -> list[str]:
    """The script of every character (see split_scripts), in two passes over the text."""
    strong = [_strong(ch) for ch in text]
    n = len(text)
    before, after = [None] * n, [None] * n  # nearest letter's script on each side
    word_before, word_after = [None] * n, [None] * n  # the same, within the character's word
    last = last_in_word = None
    for i in range(n):
        before[i], word_before[i] = last, last_in_word
        if text[i].isspace():
            last_in_word = None
        elif strong[i]:
            last = last_in_word = strong[i]
    last = last_in_word = None
    for i in range(n - 1, -1, -1):
        after[i], word_after[i] = last, last_in_word
        if text[i].isspace():
            last_in_word = None
        elif strong[i]:
            last = last_in_word = strong[i]
    scripts = []
    for i, ch in enumerate(text):
        if strong[i]:
            scripts.append(strong[i])
        elif ch.isspace():  # one script around it: that one; two different scripts: Latin
            around = {s for s in (before[i], after[i]) if s}
            scripts.append(around.pop() if len(around) == 1 else LATIN)
        else:
            scripts.append(word_before[i] or word_after[i] or before[i] or after[i] or LATIN)
    return scripts


# --------------------------------------------------------------------------- registered fonts


@dataclass(frozen=True)
class PdfFonts:
    """The fonts registered with ReportLab for this run of the assistant."""

    latin: str  # regular font name for Latin text ("DejaVuSans"; "Helvetica" without DejaVu)
    latin_bold: str
    families: dict[str, str] = field(default_factory=dict)  # Hindi/Telugu script -> family name
    shaping: bool = False  # HarfBuzz (uharfbuzz) can join letters into conjuncts

    def has_glyph(self, script: str, ch: str) -> bool:
        from reportlab.pdfbase import pdfmetrics

        name = self.latin if script == LATIN else self.families.get(script)
        if not name or name == "Helvetica":
            return script == LATIN
        return ord(ch) in pdfmetrics.getFont(name).face.charToGlyph

    def markup(self, text: str, *, bold: bool = False) -> str:
        """ReportLab markup for plain text: escaped (model text must never become markup), each
        Hindi/Telugu run in its own font. English text comes back exactly as escape(text).
        `bold` names the bold font for those runs: <font face> resets <b> and bold styles."""
        out = []
        for script, chunk in split_scripts(text, self.has_glyph):
            family = self.families.get(script) if script != LATIN else None
            if family:
                out.append(f'<font face="{family}{"-Bold" if bold else ""}">{escape(chunk)}</font>')
            else:
                out.append(escape(chunk))
        return "".join(out)


@functools.cache
def get_fonts() -> PdfFonts:
    """Register the fonts once. Missing Noto fonts only mean that script can't be shown."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    registered = set(pdfmetrics.getRegisteredFontNames())
    names: dict[str, str] = {}
    for script, (family, regular, bold) in FONT_FILES.items():
        if not font_available(script):
            if script != LATIN:
                log.warning("No %s font (%s): sudo apt install fonts-noto-core", script, regular)
            continue
        if family not in registered:
            pdfmetrics.registerFont(TTFont(family, str(regular)))
            pdfmetrics.registerFont(TTFont(f"{family}-Bold", str(bold)))
            pdfmetrics.registerFontFamily(family, normal=family, bold=f"{family}-Bold",
                                          italic=family, boldItalic=f"{family}-Bold")
        names[script] = family
    latin = names.pop(LATIN, None)
    shaping = bool(names) and _install_shaping({n for f in names.values() for n in (f, f"{f}-Bold")})
    if latin:
        return PdfFonts(latin, f"{latin}-Bold", names, shaping)
    return PdfFonts("Helvetica", "Helvetica-Bold", names, shaping)


_LANGUAGE = {DEVANAGARI: "Hindi", TELUGU: "Telugu"}


def missing_fonts_note(text: str) -> str:
    """For the reply: what a PDF of this text can't show on this laptop, and how to fix it."""
    scripts = [s for s in INDIC if any(_strong(ch) == s for ch in text)]
    if not scripts:
        return ""
    fonts = get_fonts()
    missing = [_LANGUAGE[s] for s in scripts if s not in fonts.families]
    if missing:
        return (f"The {' and '.join(missing)} text in this PDF shows as empty boxes because its font "
                "is not installed. To fix it, run: sudo apt install fonts-noto-core, "
                "then ask me to make the PDF again.")
    if not fonts.shaping:
        return (f"The {' and '.join(_LANGUAGE[s] for s in scripts)} letters in this PDF may not join "
                "correctly because the uharfbuzz package is missing. To fix it, run: "
                "pip install -r requirements.txt, then ask me to make the PDF again.")
    return ""


def shaped_style(style):
    """The same paragraph style with HarfBuzz shaping on, for text with Hindi or Telugu letters.
    A little more line height: vowel signs reach above and below the line."""
    from reportlab.lib.styles import ParagraphStyle

    return ParagraphStyle(f"{style.name}-shaped", parent=style, shaping=1,
                          leading=max(style.leading, round(style.fontSize * 1.4, 1)))


# --------------------------------------------------------------------------- shaping
# ReportLab 5 shapes text with HarfBuzz (the uharfbuzz package) when a paragraph style has
# shaping=1. Two things go wrong out of the box, so two of its functions are wrapped:
#
# 1. A word that mixes fonts ("AI-आधारित": DejaVu, then Noto) is shaped with the FIRST font's
#    glyphs only, which draws the Hindi as boxes. `_shape_word` shapes each font's part on its own.
#    Words without a Hindi/Telugu font are left alone, so English is drawn exactly as before.
# 2. Text read back from the PDF (pypdf, copy and paste) was wrong. A shaped syllable is drawn
#    with glyphs that are not one letter each: "क्ष" is one glyph, and in "हि" the vowel sign ि is
#    drawn BEFORE ह. The PDF's ToUnicode map says which text each glyph code stands for, and
#    ReportLab put private codes (\ue000...) there. `_fix_text` gives each such syllable its own
#    codes instead: the first glyph stands for the whole syllable ("हि"), the others for nothing.
#    Code widths are chosen so readers see no gaps inside a word: the glyph standing for the
#    syllable is as wide as the syllable (else Ubuntu's viewer, poppler, read "रि पोर्ट"), and a
#    vowel sign drawn under the letter before it covers its offset (else pypdf read "कु छ").
# The glyphs and their positions are exactly HarfBuzz's: only the codes and the text change.

_PRIVATE_FIRST, _PRIVATE_LAST = 0xF0000, 0xFFFFD  # Supplementary Private Use Area-A
_lock = threading.Lock()
_shaped_fonts: set[str] = set()
_text_for_code: dict[str, dict[int, str]] = {}  # font file name -> {code: the text it stands for}
_code_for: dict[str, dict[tuple[int, str, float], int]] = {}  # font -> {(glyph, text, width): code}
_next_code: dict[str, int] = {}
_originals: dict[str, Callable] = {}


def _install_shaping(font_names: set[str]) -> bool:
    try:
        import uharfbuzz  # noqa: F401  (ReportLab shapes with it)
        from reportlab.pdfbase import ttfonts
        from reportlab.platypus import paragraph
    except ImportError:
        log.warning("uharfbuzz is not installed: Hindi/Telugu letters in PDFs won't join "
                    "(pip install -r requirements.txt)")
        return False
    if not all(hasattr(ttfonts, n) for n in ("ShapedStr", "ShapeData", "makeShapedFragWord",
                                             "makeToUnicodeCMap")) or not hasattr(paragraph, "shapeFragWord"):
        log.warning("This ReportLab version shapes differently: Hindi/Telugu PDFs are drawn, "
                    "but reading their text back may fail")
        return True
    with _lock:
        _shaped_fonts.update(font_names)
        if not _originals:
            _originals["shape"] = paragraph.shapeFragWord
            _originals["cmap"] = ttfonts.makeToUnicodeCMap
            paragraph.shapeFragWord = _shape_word
            ttfonts.makeToUnicodeCMap = _to_unicode_cmap
    return True


def _shape_word(word):
    """Replacement for ReportLab's shapeFragWord: [width, (frag, text), ...] -> shaped word."""
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.pdfbase.ttfonts import ShapedFragWord, makeShapedFragWord

    pieces = word[1:]
    if isinstance(word, ShapedFragWord) or not any(f.fontName in _shaped_fonts for f, _ in pieces):
        return word  # English: not shaped, drawn as before
    if any(hasattr(f, "cbDefn") for f, _ in pieces):
        return _originals["shape"](word)
    runs: list[list] = []  # consecutive pieces in one font
    for f, s in pieces:
        if runs and runs[-1][0][0].fontName == f.fontName:
            runs[-1].append((f, s))
        else:
            runs.append([(f, s)])
    parts, changed = [], False
    for run in runs:
        part = [sum(stringWidth(str(s), f.fontName, f.fontSize) for f, s in run), *run]
        if run[0][0].fontName in _shaped_fonts:
            shaped = _originals["shape"](part)
            if shaped is not part:
                part, changed = _fix_text(shaped, "".join(s for _, s in run)), True
        parts.append(part)
    if not changed:
        return word
    out = makeShapedFragWord(word)([sum(p[0] for p in parts)])
    for p in parts:
        out.extend(p[1:])
    return out


def _fix_text(shaped, text: str):
    """Give glyphs codes whose ToUnicode text is the syllable they draw (see above)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import ShapeData, ShapedStr

    pieces = shaped[1:]
    if not all(isinstance(s, ShapedStr) for _, s in pieces):
        return shaped
    glyphs = [[n, ch, sd, f] for n, (f, s) in enumerate(pieces) for ch, sd in zip(s, s.__shapeData__)]
    i = 0
    while i < len(glyphs):
        cluster = glyphs[i][2].cluster
        j = i
        while j < len(glyphs) and glyphs[j][2].cluster == cluster:
            j += 1
        end = glyphs[j][2].cluster if j < len(glyphs) else len(text)
        syllable = text[cluster:end]
        reordered = "".join(g[1] for g in glyphs[i:j]) != syllable
        advance = sum(g[2].x_advance for g in glyphs[i:j])
        for k in range(i, j):
            _, ch, sd, f = glyphs[k]
            if reordered and k == i:  # the glyph standing for the syllable: its box covers it all
                width = advance - sd.x_offset
            else:  # no jump to the right needed after this glyph
                width = sd.x_advance - sd.x_offset
            width = width if width >= 0 and abs(width - sd.width) > 0.5 else sd.width
            if not reordered and width == sd.width:
                continue
            ttf = pdfmetrics.getFont(f.fontName)
            stands_for = (syllable if k == i else "") if reordered else ch
            code = _private_code(ttf, ttf.face.charToGlyph[ord(ch)], stands_for, width)
            if code is not None:
                glyphs[k][1], glyphs[k][2] = chr(code), sd._replace(width=width)
        i = j
    out = shaped.__class__([shaped[0]])
    for n, (f, _) in enumerate(pieces):
        mine = [g for g in glyphs if g[0] == n]
        out.append((f, ShapedStr("".join(g[1] for g in mine), shapeData=[ShapeData(*g[2]) for g in mine])))
    return out


def _font_key(face) -> str:
    return (face.name + face.subfontNameX).decode("pdfdoc")  # as in the PDF's BaseFont


def _private_code(ttf, glyph: int, stands_for: str, width: float) -> int | None:
    """A private character code drawing `glyph` at `width`, read back as `stands_for`."""
    face = ttf.face
    key, wanted = _font_key(face), (glyph, stands_for, round(width, 3))
    with _lock:
        codes = _code_for.setdefault(key, {})
        if wanted in codes:
            return codes[wanted]
        code = _next_code.get(key, _PRIVATE_FIRST)
        while code in face.charToGlyph:
            code += 1
        if code > _PRIVATE_LAST:
            return None  # all used up (never seen): the glyph keeps ReportLab's code
        _next_code[key] = code + 1
        face.charToGlyph[code] = glyph
        face.charWidths[code] = width
        codes[wanted] = code
        _text_for_code.setdefault(key, {})[code] = stands_for
        return code


def _to_unicode_cmap(fontname: str, subset: list[int]) -> str:
    """ReportLab's ToUnicode map, with the syllable text for our private codes."""
    cmap = _originals["cmap"](fontname, subset)
    texts = _text_for_code.get(fontname.split("+", 1)[-1])
    if not texts or not any(code in texts for code in subset):
        return cmap
    lines = cmap.split("\n")
    first = next(n for n, line in enumerate(lines) if line.endswith("beginbfchar")) + 1
    for n, code in enumerate(subset):
        if code in texts and lines[first + n].startswith(f"<{n:02X}> "):
            lines[first + n] = f"<{n:02X}> <{texts[code].encode('utf-16-be').hex().upper()}>"
    return "\n".join(lines)
