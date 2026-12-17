"""Hindi and Telugu in generated PDFs: real files, real fonts (Ubuntu's fonts-noto-core), no model.

The PDF must look right (letters joined into conjuncts, vowel signs in place: HarfBuzz shaping)
AND give the same words back when it is read (pypdf, as the assistant itself reads PDFs).
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest
from pypdf import PdfReader

from app.security.audit import AuditLog
from app.security.permissions import PathGuard
from app.tools import pdf_fonts
from app.tools.document_tools import DocumentTools, _pdf_inline

needs_noto = pytest.mark.skipif(
    not (pdf_fonts.font_available(pdf_fonts.DEVANAGARI) and pdf_fonts.font_available(pdf_fonts.TELUGU)),
    reason="Noto Sans Devanagari/Telugu not installed: sudo apt install fonts-noto-core",
)

HINDI_MD = """# परियोजना रिपोर्ट

प्रिय राहुल जी,

कृपया मुझे कल सुबह तक रिपोर्ट भेज दीजिए। प्रधानमंत्री ने राष्ट्रीय शिक्षा नीति के बारे में कहा कि
विद्यार्थियों को कौशल और ज्ञान दोनों चाहिए। हमारी संस्कृति बहुत पुरानी और समृद्ध है।

## मुख्य बातें
- क्षत्रिय, श्रद्धा, कृष्ण, द्वार, प्रेम, धर्म, कार्य, पूर्ण, सूर्य
- ट्रेन, ड्रामा, शुद्ध, हृदय, ऋषि, ज़िंदगी, फ़िल्म, स्त्री, उन्होंने

| नाम | अंक |
|---|---|
| अर्जुन | 96 |
| प्रिया | 88 |
"""

TELUGU_MD = """# తెలుగు నివేదిక

హైదరాబాద్ తెలంగాణ రాష్ట్రానికి రాజధాని. దయచేసి రేపు ఉదయం లోపు నివేదిక పంపండి.

- శ్రీ క్షేత్రం, స్త్రీ, కృష్ణ, ప్రభుత్వం, విద్యార్థులు
- ముఖ్యమంత్రి, సంస్కృతి, ద్వారా, అర్థం, కార్యక్రమం, శుభోదయం
"""

_PRIVATE = re.compile("[\ue000-\uf8ff\U000f0000-\U000ffffd\x00\ufffd]")


@pytest.fixture
def tools(tmp_path):
    ws = tmp_path / "assistant_workspace"
    (ws / ".trash").mkdir(parents=True)
    return DocumentTools(PathGuard(ws, []), AuditLog(tmp_path / "audit.jsonl"), ws / "generated_documents")


def words(markdown: str) -> list[str]:
    plain = re.sub(r"[#|*-]+", " ", markdown)
    return [w for w in plain.split() if w]


def pdf_text(path) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(str(path)).pages)


def pdf_fonts_used(path) -> set[str]:
    names = set()
    for page in PdfReader(str(path)).pages:
        for font in page["/Resources"]["/Font"].values():
            names.add(str(font.get_object()["/BaseFont"]).lstrip("/").split("+", 1)[-1])
    return names


def to_unicode_targets(path, font_prefix: str) -> set[str]:
    """The texts the ToUnicode maps of the given font give for its glyphs."""
    targets = set()
    for page in PdfReader(str(path)).pages:
        for font in page["/Resources"]["/Font"].values():
            font = font.get_object()
            if not str(font["/BaseFont"]).split("+", 1)[-1].startswith(font_prefix):
                continue
            cmap = font["/ToUnicode"].get_object().get_data().decode("latin1")
            entries = cmap.split("beginbfchar", 1)[1].split("endbfchar", 1)[0]
            for hexa in re.findall(r"<[0-9A-F]{2}> <([0-9A-F]*)>", entries):
                targets.add(bytes.fromhex(hexa).decode("utf-16-be"))
    return targets


@needs_noto
def test_hindi_pdf_gives_every_word_back(tools):
    text = pdf_text(tools.write_markdown_doc("pdf", HINDI_MD, filename="hindi"))
    assert not _PRIVATE.search(text), "unreadable characters instead of Hindi"
    got = set(text.split())
    missing = [w for w in words(HINDI_MD) if w not in got]
    assert not missing


@needs_noto
def test_telugu_pdf_gives_every_word_back(tools):
    text = pdf_text(tools.write_markdown_doc("pdf", TELUGU_MD, filename="telugu"))
    assert not _PRIVATE.search(text)
    got = set(text.split())
    missing = [w for w in words(TELUGU_MD) if w not in got]
    assert not missing


@needs_noto
def test_hindi_is_drawn_with_shaped_noto_fonts(tools):
    path = tools.write_markdown_doc("pdf", HINDI_MD, filename="hindi")
    fonts = pdf_fonts_used(path)
    assert {"NotoSansDevanagari-Regular", "NotoSansDevanagari-Bold"} <= fonts  # body and headings
    targets = to_unicode_targets(path, "NotoSansDevanagari")
    # shaped: one glyph for the conjunct "क्ष", and "त्रि" drawn as ि before त्र
    assert "क्ष" in targets and "त्रि" in targets


@needs_noto
def test_telugu_is_drawn_with_shaped_noto_fonts(tools):
    path = tools.write_markdown_doc("pdf", TELUGU_MD, filename="telugu")
    assert "NotoSansTelugu-Regular" in pdf_fonts_used(path)
    assert any(len(t) > 1 for t in to_unicode_targets(path, "NotoSansTelugu"))


@needs_noto
def test_english_and_hindi_in_one_word_and_one_line(tools):
    md = "# Mixed\n\nPython एक भाषा है (2026)। AI-आधारित सिस्टम, $5 कीमत।"
    got = pdf_text(tools.write_markdown_doc("pdf", md, filename="mixed")).split()
    for w in ("Python", "एक", "भाषा", "है", "(2026)।", "AI-आधारित", "सिस्टम,", "$5", "कीमत।"):
        assert w in got


@needs_noto
def test_bold_hindi_uses_the_bold_font(tools):
    path = tools.write_markdown_doc("pdf", "# T\n\n**महत्वपूर्ण** सूचना", filename="bold")
    assert {"NotoSansDevanagari-Regular", "NotoSansDevanagari-Bold"} <= pdf_fonts_used(path)


@needs_noto
def test_markup_in_hindi_text_is_shown_literally(tools):
    md = '# T\n\nहिंदी <font face="Helvetica">x</font> & <b>y</b>'
    text = pdf_text(tools.write_markdown_doc("pdf", md, filename="markup"))
    assert '<font face="Helvetica">x</font>' in text and "&" in text and "<b>y</b>" in text


def test_english_pdf_is_unchanged(tools):
    path = tools.write_markdown_doc("pdf", "# Office notes\n\nFind the **fluffy** office file & more.",
                                    filename="english")
    assert pdf_fonts_used(path) <= {"DejaVuSans", "DejaVuSans-Bold", "Helvetica", "Helvetica-Bold"}
    # not shaped: no ligatures ("fi", "ffl") or other many-letter glyphs
    assert all(len(t) == 1 for t in to_unicode_targets(path, "DejaVuSans"))
    assert _pdf_inline("Sales went **up** & <a lot>") == "Sales went <b>up</b> &amp; &lt;a lot&gt;"


@needs_noto
def test_long_hindi_paragraph_over_several_pages(tools):
    sentence = "कृपया मुझे कल सुबह तक रिपोर्ट भेज दीजिए, हमारी संस्कृति बहुत पुरानी है। "
    path = tools.write_markdown_doc("pdf", "# लंबा पत्र\n\n" + sentence * 120, filename="long")
    assert len(PdfReader(str(path)).pages) > 1
    text = pdf_text(path)
    assert not _PRIVATE.search(text)
    got = set(text.split())
    assert not [w for w in words(sentence) if w not in got]


@pytest.fixture
def no_devanagari_font(monkeypatch, tmp_path):
    """This laptop without Noto Sans Devanagari (fonts-noto-core not installed)."""
    family = pdf_fonts.FONT_FILES[pdf_fonts.DEVANAGARI][0]
    monkeypatch.setitem(pdf_fonts.FONT_FILES, pdf_fonts.DEVANAGARI,
                        (family, tmp_path / "missing.ttf", tmp_path / "missing-Bold.ttf"))
    pdf_fonts.get_fonts.cache_clear()
    yield
    pdf_fonts.get_fonts.cache_clear()


def test_missing_font_still_writes_the_pdf_and_says_what_to_install(tools, no_devanagari_font):
    path = tools.write_markdown_doc("pdf", HINDI_MD, filename="hindi")
    assert path.is_file()
    note = tools.font_note(path)
    assert "Hindi" in note and "sudo apt install fonts-noto-core" in note
    english = tools.write_markdown_doc("pdf", "# Notes\n\nPlain English.", filename="english")
    assert tools.font_note(english) == ""


@needs_noto
def test_no_font_note_when_the_fonts_are_installed(tools):
    path = tools.write_markdown_doc("pdf", HINDI_MD + "\n" + TELUGU_MD, filename="both")
    assert tools.font_note(path) == ""


@pytest.mark.parametrize("fmt", ["docx", "md", "txt"])
def test_word_markdown_and_text_keep_hindi_and_telugu(tools, fmt):
    """These formats store the letters themselves (Word, editors and Markdown viewers shape them)."""
    path = tools.write_markdown_doc(fmt, HINDI_MD + "\n" + TELUGU_MD, filename="both")
    got = set(tools.read(str(path)).text.replace("|", " ").split())
    assert not [w for w in words(HINDI_MD + "\n" + TELUGU_MD) if w not in got]


def test_word_file_gives_hindi_and_telugu_their_font_and_bold(tools):
    """Word keeps fonts and bold for Hindi/Telugu ("complex scripts") apart from English: without
    them a viewer may pick a font that can't join the letters, and bold Hindi isn't bold."""
    import docx
    from docx.oxml.ns import qn

    md = "## मुख्य बातें\n\n**ज़रूरी సూచన** normal सामान्य\n\n| नाम | Marks |\n|---|---|\n| अर्जुन | 96 |"
    d = docx.Document(str(tools.write_markdown_doc("docx", md, filename="word")))
    paragraphs = d.paragraphs + [p for t in d.tables for row in t.rows for c in row.cells for p in c.paragraphs]
    runs = {r.text: r for p in paragraphs for r in p.runs}

    def cs_font(run):
        fonts = run._element.rPr.rFonts if run._element.rPr is not None else None
        return fonts.get(qn("w:cs")) if fonts is not None else None

    assert cs_font(runs["मुख्य बातें"]) == "Noto Sans Devanagari"  # heading: bold from its style
    assert cs_font(runs["ज़रूरी"]) == "Noto Sans Devanagari" and runs["ज़रूरी"].font.cs_bold
    assert cs_font(runs["సూచన"]) == "Noto Sans Telugu" and runs["సూచన"].font.cs_bold
    assert cs_font(runs["सामान्य"]) == "Noto Sans Devanagari" and not runs["सामान्य"].font.cs_bold
    assert runs["नाम"].font.cs_bold and runs["Marks"].bold  # table header row
    assert cs_font(runs[" normal "]) is None and runs[" normal "].bold is False  # English as before


@needs_noto
@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext (poppler-utils) not installed")
def test_ubuntu_pdf_viewers_read_the_words_without_extra_spaces(tools):
    """Poppler (Ubuntu's Document Viewer, pdftotext) splits words where a glyph's box ends early:
    "रि पोर्ट" when the narrow ि carries the syllable "रि"."""
    for md in (HINDI_MD, TELUGU_MD):
        path = tools.write_markdown_doc("pdf", md, filename="viewer")
        text = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=True).stdout
        got = set(text.split())
        assert not [w for w in words(md) if w not in got]
