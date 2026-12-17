"""Scripts in PDFs: which font each piece of text gets (pure functions, no fonts needed)."""

from __future__ import annotations

from app.tools.pdf_fonts import has_indic, split_scripts

# what the Ubuntu fonts really lack: Noto Devanagari/Telugu have no $ & @ ` or bullet,
# DejaVu has no danda
NOTO_LACKS = set("$&@`•")
DEJAVU_LACKS = set("।॥")


def ubuntu_glyphs(script: str, ch: str) -> bool:
    if script == "latin":
        return ch not in DEJAVU_LACKS
    return ch not in NOTO_LACKS and not (ch.isascii() and ch.isalpha())


def test_english_is_one_latin_run():
    text = "Sales went up 5% this week (costs fell)."
    assert split_scripts(text) == [("latin", text)]


def test_spaces_between_hindi_words_stay_with_hindi():
    assert split_scripts("नमस्ते दुनिया, आप कैसे हैं?") == [("deva", "नमस्ते दुनिया, आप कैसे हैं?")]


def test_english_word_before_hindi_and_numbers_after_it():
    assert split_scripts("Python एक भाषा है (2026)।") == [("latin", "Python "), ("deva", "एक भाषा है (2026)।")]


def test_telugu_after_english():
    assert split_scripts("Hello తెలుగు.") == [("latin", "Hello "), ("telu", "తెలుగు.")]


def test_hindi_and_telugu_with_a_space_between():
    assert split_scripts("हिंदी తెలుగు") == [("deva", "हिंदी"), ("latin", " "), ("telu", "తెలుగు")]


def test_one_word_mixing_latin_and_hindi_is_split_where_the_script_changes():
    assert split_scripts("AI-आधारित end") == [("latin", "AI-"), ("deva", "आधारित"), ("latin", " end")]


def test_joiners_and_signs_stay_inside_the_hindi_word():
    word = "क्\u200dष"  # half form forced with a zero-width joiner
    assert split_scripts(word) == [("deva", word)]


def test_character_missing_from_the_chosen_font_goes_to_one_that_has_it():
    assert split_scripts("कीमत $5 है", ubuntu_glyphs) == [("deva", "कीमत "), ("latin", "$"), ("deva", "5 है")]
    # DejaVu has no danda: after an English word it is drawn with the Devanagari font
    assert split_scripts("Hello।", ubuntu_glyphs) == [("latin", "Hello"), ("deva", "।")]


def test_has_indic():
    assert has_indic("नमस्ते")
    assert has_indic("abc తెలుగు")
    assert not has_indic("Plain English, 2026 – fine.")
    assert not has_indic("x।")  # a danda alone needs a font with it, not shaping
