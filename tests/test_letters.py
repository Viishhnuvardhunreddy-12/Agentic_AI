"""What a letter saved as a file looks like (laptop, 29 Dec 2026).

"write a short letter in Telugu to Rahul as a PDF" came out as a table (Title, To, Date, Body)
under the heading "Short Letter to Rahul"; the same model in the cloud session wrote "I'm unable to
generate a PDF file directly in this environment" into the PDF.
"""

from __future__ import annotations

import pytest

from app.tools.letters import (is_letter_request, letter_from_fields, tidy_letter, without_file_words,
                               without_notes)


@pytest.mark.parametrize("asked,expected", [
    ("write a short letter in Telugu to Rahul as a PDF", "write a short letter in Telugu to Rahul"),
    ("write a letter in Hindi to Rahul as a Word document", "write a letter in Hindi to Rahul"),
    ("write a leave letter in PDF format", "write a leave letter"),
    ("Write a trip plan and save it as a pdf", "Write a trip plan"),
    ("write a report on solar panels, save it in word", "write a report on solar panels"),
    ("Make a Word document about bees", "Make a document about bees"),
    ("create a pdf on gradient descent", "create a document on gradient descent"),
    ("write notes about the PDF format", "write notes about the PDF format"),
    ("explain how to save money", "explain how to save money"),
])
def test_the_writer_is_not_told_about_files(asked, expected):
    assert without_file_words(asked) == expected


def test_letter_requests():
    for text in ("write a letter to Rahul", "leave application for 3 days as pdf", "email to my boss in word",
                 "Rahul ko chitthi likho pdf me", "write a cover letter as a PDF"):
        assert is_letter_request(text), text
    for text in ("write a report on solar panels", "make a list of capital letters", "a pdf about email security"):
        assert not is_letter_request(text), text


def test_the_table_becomes_a_letter():
    table = ("| Title | Short Letter to Rahul |\n|---|---|\n| To | Rahul |\n| Date | Tuesday, 29 December 2026 |\n"
             "| Body | హలో రాహుల్, ఎలా ఉన్నావు?<br>ధన్యవాదాలు |")
    assert letter_from_fields(table) == ("Tuesday, 29 December 2026\n\nహలో రాహుల్, ఎలా ఉన్నావు?\n\nధన్యవాదాలు")
    fields = "**Date:** 29 December 2026\n**To:** Rahul\n**Subject:** Dinner\n**Body:** Dear Rahul,\n\nCome on Sunday.\n\nYours,\nVishnu"
    assert letter_from_fields(fields) == ("29 December 2026\n\n**Subject:** Dinner\n\nDear Rahul,\n\nCome on Sunday.\n\nYours,\nVishnu")


def test_other_tables_and_letters_stay():
    marks = "Dear Rahul,\n\n| Name | Marks |\n|---|---|\n| Aarav | 96 |\n\nYours,\nVishnu"
    formal = "To\nThe Manager\nZentree Labs\n\nSubject: Leave\n\nRespected Sir,\n\nI need leave."
    for text in (marks, formal):
        assert letter_from_fields(text) == text


def test_talk_about_the_file_is_removed():
    text = ("I'm unable to generate a PDF file directly in this environment. However, I can provide the content of the "
            "letter in Telugu as requested. You can copy this text into a document editor.\n\n---\n\nDear Rahul,\n\n"
            "I cannot come on Sunday.\n\nYours,\nVishnu\n\n---\n\n*Note: This letter is a placeholder and does not "
            "contain meaningful content.*")
    assert without_notes(text) == "Dear Rahul,\n\nI cannot come on Sunday.\n\nYours,\nVishnu"
    assert without_notes("Here is the letter:\n\nDear Rahul,\n\nHello.") == "Dear Rahul,\n\nHello."


def test_ordinary_text_is_not_removed():
    for text in ("Dear Rahul,\n\nI am unable to attend the meeting on Friday.",
                 "# Files\n\nA PDF file cannot be edited easily.\n\nIt keeps its layout.",
                 "Note: bring water.\n\nMeet at 5."):
        assert without_notes(text) == text


def test_a_letter_has_no_title_above_the_greeting():
    assert tidy_letter("# Letter to Rahul\n\nDear Rahul,\n\nHello.") == "Dear Rahul,\n\nHello."
    assert tidy_letter("**Letter to Rahul**\n\nDear Rahul,\n\nHello.") == "Dear Rahul,\n\nHello."
    assert tidy_letter("Dear Rahul,\n\nHello.\nVishnu") == "Dear Rahul,\n\nHello.  \nVishnu"


# ---------------------------------------------------------------- lines that belong on their own
CLOSING = "Dear Rahul,\n\nSee you on Sunday.\n\nYours,  \nVishnu"


@pytest.mark.parametrize("text,first,second", [(CLOSING, "Yours,", "Vishnu"),
                                               ("ప్రియమైన రాహుల్,\n\nమళ్ళీ కలుద్దాం.\n\nమీ స్నేహితుడు,  \nవిష్ణు", "మీ స్నేహితుడు,", "విష్ణు")])
def test_the_name_stays_below_the_closing(tmp_path, text, first, second):
    import docx
    from pypdf import PdfReader

    from app.security.audit import AuditLog
    from app.security.permissions import PathGuard
    from app.tools.document_tools import DocumentTools

    tools = DocumentTools(PathGuard(tmp_path, []), AuditLog(tmp_path / "a.jsonl"), tmp_path / "generated_documents")
    pdf = PdfReader(tools.write_markdown_doc("pdf", text, filename="a")).pages[0].extract_text().splitlines()
    lines = [ln.strip() for ln in pdf]
    assert first in lines and lines[lines.index(first) + 1] == second
    word = docx.Document(tools.write_markdown_doc("docx", text, filename="a"))
    assert word.paragraphs[-1].text == f"{first}\n{second}"
    assert f"{first}\n{second}" in tools.write_markdown_doc("txt", text, filename="a").read_text()


def test_ordinary_wrapped_lines_are_still_joined(tmp_path):
    from app.tools.document_tools import parse_markdown

    assert parse_markdown("one\ntwo  \nthree")[0].text == "one two\nthree"


def test_keep_lines_only_inside_paragraphs():
    from app.tools.letters import keep_lines

    assert keep_lines("Dear Rahul,\n\nYours,\nVishnu") == "Dear Rahul,\n\nYours,  \nVishnu"
    listing = "Please bring:\n- water\n- food\n\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert keep_lines(listing) == listing


def test_an_email_from_the_chat_is_a_letter_too():
    from app.tools.letters import looks_like_letter

    for text in ("Subject: Leave\n\nDear Ravi,\n\nHello", "Dear Rahul,\n\nHello", "प्रिय राहुल,\n\nनमस्ते", "ప్రియమైన రాహుల్,\n\nహలో"):
        assert looks_like_letter(text), text
    for text in ("RAM is memory.", "Dear old friends are rare.", "# Report\n\nText"):
        assert not looks_like_letter(text), text


REAL = """Sure! Here's a friendly and polite letter you can send to your friend:

---

**Subject:** Let’s Have Dinner!

Hi Ravi,

I'd love to invite you and your family.

Warm regards,
Viishhnu

---

You can replace [Friend's Name] with actual details. Let me know if you'd like a different tone!"""


def test_only_the_letter_goes_into_the_file():
    """"put that in a PDF" after a letter in the chat, as the real model writes it."""
    from app.tools.letters import letter_part

    assert letter_part(REAL).startswith("**Subject:**") and letter_part(REAL).endswith("Viishhnu")
    assert letter_part("Here is your email:\n\nDear Ravi,\n\nHello.") == "Dear Ravi,\n\nHello."
    for text in ("RAM is memory.", "One.\n\n---\n\nTwo.", "Dear Ravi,\n\nHello."):
        assert letter_part(text) == text


def test_a_note_below_the_letter_is_not_part_of_it():
    from app.tools.letters import letter_part
    letter = "Subject: Leave\n\nDear [Manager's Name],\n\nI need two days off.\n\nBest regards,\nVishnu"
    assert letter_part(letter + "\n\n*Note: Replace [Manager's Name] and other details.*") == letter
