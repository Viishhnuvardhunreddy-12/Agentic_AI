"""How the web page reads a reply (app/api/static/format.js): letters, sources, document cards.

The functions are pure, so they run in Node. Without Node these tests are skipped: the app itself
doesn't need it.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from app.api.server import STATIC

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node isn't installed")

RUN = """
import fs from "node:fs";
const [file, fn, args] = JSON.parse(fs.readFileSync(0, "utf8"));
const source = fs.readFileSync(file, "utf8");
const mod = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));
process.stdout.write(JSON.stringify(mod[fn](...args)) ?? "null");
"""


def js(fn: str, *args):
    out = subprocess.run(["node", "--input-type=module", "-e", RUN], capture_output=True, text=True,
                         input=json.dumps([str(STATIC / "format.js"), fn, args]), timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


EMAIL = ("Subject: Request for 3-Day Leave\n\nDear [Manager's Name],\n\nI would like to take leave from "
         "[start date] to [end date].\n\nBest regards,\n[Your Name]")


# ---------------------------------------------------------------- plain replies
def test_plain_text_keeps_its_lines():
    assert js("parseReply", "Hello there.\nSecond line.\n\nNew paragraph.") == [
        {"type": "p", "text": "Hello there.\nSecond line."}, {"type": "p", "text": "New paragraph."}]


def test_lists_headings_code_and_tables():
    got = js("parseReply", "## Steps\n1. Open it\n2. Read it\n\n- one\n* two\n\n```python\nx = 1\n\ny = 2\n```\n\n"
                           "| Name | Marks |\n|---|---|\n| Ravi | 96 |")
    assert got == [
        {"type": "h", "level": 2, "text": "Steps"},
        {"type": "ol", "start": 1, "items": [{"text": "Open it", "blocks": []}, {"text": "Read it", "blocks": []}]},
        {"type": "ul", "items": [{"text": "one", "blocks": []}, {"text": "two", "blocks": []}]},
        {"type": "code", "lang": "python", "text": "x = 1\n\ny = 2"},
        {"type": "table", "head": ["Name", "Marks"], "rows": [["Ravi", "96"]]},
    ]


def test_a_text_that_only_looks_special_stays_text():
    for text in ("- ", "5 * 3 = 15", "It costs 3 - 4 dollars", "a | b", "#hashtag", "2026 was good"):
        assert js("parseReply", text) == [{"type": "p", "text": text.strip()}], text


def test_no_text_is_lost():
    import re

    text = EMAIL + "\n\nSources:\n[1] A - https://a.example/x\n(note)"
    kept = json.dumps(js("parseReply", text), ensure_ascii=False)
    for word in re.findall(r"\w{3,}", text.replace("https", "")):
        assert word in kept or word in ("Subject", "Sources"), word


# ---------------------------------------------------------------- inside a line
def test_inline_parts():
    got = js("parseInline", "See **this** and `code` at https://a.example/x_(1), as in [1].")
    assert got == [{"type": "text", "text": "See "}, {"type": "b", "text": "this"},
                   {"type": "text", "text": " and "}, {"type": "code", "text": "code"},
                   {"type": "text", "text": " at "}, {"type": "link", "url": "https://a.example/x_(1)"},
                   {"type": "text", "text": ", as in "}, {"type": "cite", "n": 1}, {"type": "text", "text": "."}]


def test_only_web_links_become_links():
    for text in ("javascript:alert(1)", "data:text/html,x", "file:///etc/passwd", "<b>x</b>"):
        assert js("parseInline", text) == [{"type": "text", "text": text}], text


def test_brackets_are_blanks_only_in_a_letter():
    assert js("parseInline", "Dear [Your Name],") == [{"type": "text", "text": "Dear [Your Name],"}]
    assert js("parseInline", "Dear [Your Name],", {"blanks": True}) == [
        {"type": "text", "text": "Dear "}, {"type": "blank", "label": "Your Name"}, {"type": "text", "text": ","}]


# ---------------------------------------------------------------- letters
def test_an_email_becomes_a_letter_with_blanks():
    [letter] = js("parseReply", EMAIL)
    assert letter["type"] == "letter" and letter["subject"] == "Request for 3-Day Leave"
    assert letter["body"][0] == {"type": "p", "text": "Dear [Manager's Name],"}
    assert letter["blanks"] == ["Manager's Name", "start date", "end date", "Your Name"]
    assert letter["text"] == EMAIL


def test_words_before_the_email_stay_outside():
    intro, letter = js("parseReply", "Here is your email:\n\n" + EMAIL)
    assert intro == {"type": "p", "text": "Here is your email:"} and letter["text"] == EMAIL


@pytest.mark.parametrize("text", [
    "विषय: तीन दिन की छुट्टी\n\nआदरणीय [मैनेजर का नाम] जी,\n\nधन्यवाद,\n[आपका नाम]",
    "విషయం: మూడు రోజుల సెలవు\n\nప్రియమైన [మేనేజర్ పేరు],\n\nధన్యవాదాలు",
    "Dear [Teacher's Name],\n\nMy son can't come today.\n\nRegards,\n[Your Name]",
    "To\nThe Manager\n[Company Name]\n\nRespected Sir,\n\nI request leave.",
])
def test_letters_in_other_languages_and_without_a_subject(text):
    [letter] = js("parseReply", text)
    assert letter["type"] == "letter" and letter["text"] == text and letter["blanks"]


def test_not_every_reply_with_brackets_is_a_letter():
    for text in ("The list is [a, b, c] in Python.", "Dear old friends are rare.", "Hello! How can I help?",
                 "To be or not to be [Hamlet]."):
        assert js("parseReply", text)[0]["type"] == "p", text


def test_copying_uses_the_filled_in_blanks():
    filled = {"Manager's Name": "Ravi", "Your Name": "Vishnu $1", "start date": "  "}
    text = js("fillBlanks", EMAIL, filled)
    assert "Dear Ravi," in text and text.endswith("Vishnu $1")
    assert "[start date] to [end date]" in text  # still empty: left as they were


# ---------------------------------------------------------------- the assistant's own fixed texts
def test_a_saved_document_becomes_a_card():
    text = "Saved ~/assistant_workspace/generated_documents/pdfs/solar panels (1).pdf (PDF, 41.2 KB)."
    assert js("parseReply", text) == [{
        "type": "document", "verb": "Saved", "name": "solar panels (1).pdf", "kind": "pdf", "size": "41.2 KB",
        "shown": "~/assistant_workspace/generated_documents/pdfs/solar panels (1).pdf",
        "path": "pdfs/solar panels (1).pdf"}]


def test_what_follows_the_saved_line_is_kept():
    updated = ("Updated ~/assistant_workspace/generated_documents/docs/report.docx (DOCX, 12 KB). The previous "
               "version is in the trash: ~/assistant_workspace/.trash/x_report.docx.")
    card, rest = js("parseReply", updated)
    assert (card["verb"], card["path"]) == ("Updated", "docs/report.docx")
    assert rest["type"] == "note" and rest["text"].startswith("The previous version is in the trash")


def test_the_real_replies_are_recognised(tmp_path):
    """Made by the app's own code, so a changed wording there fails here."""
    from app.agents.document_agent import DocumentAgent
    from app.agents.research_agent import source_line
    from app.security.audit import AuditLog
    from app.security.permissions import PathGuard
    from app.tools.document_tools import DocumentTools
    from app.tools.web_tools import Page, SearchResult

    tools = DocumentTools(PathGuard(tmp_path, []), AuditLog(tmp_path / "a.jsonl"), tmp_path / "generated_documents")
    agent = DocumentAgent.__new__(DocumentAgent)
    agent.tools, agent.guard = tools, tools.guard
    path = tools.write_markdown_doc("txt", "hello", filename="hello")
    [card] = js("parseReply", agent._saved(path, "txt"))
    assert (card["type"], card["kind"], card["path"]) == ("document", "txt", "texts/hello.txt")

    result = SearchResult(title="Leave - rules", url="https://example.com/a", snippet="")
    line = source_line(1, result, Page(url=result.url, title="", text="", published="2026-12-10"))
    [_, sources] = js("parseReply", f"Twelve days [1].\n\nSources:\n{line}")
    [item] = sources["items"]
    assert (item["n"], item["title"], item["url"], item["site"]) == (
        1, "Leave - rules", "https://example.com/a", "example.com")
    assert "2026" in item["when"]


def test_sources_and_the_notes_after_them():
    text = ("Fine [2].\n\nSources:\n[1] One (10 December 2026) - https://www.one.example/a\n[2] Two - "
            "https://two.example/b-c\n(I left out a statement with a date or number that isn't in any of these "
            "pages, so it may have been made up.)")
    p, sources, note = js("parseReply", text)
    assert [(s["n"], s["title"], s["when"], s["site"]) for s in sources["items"]] == [
        (1, "One", "10 December 2026", "one.example"), (2, "Two", "", "two.example")]
    assert note["type"] == "note" and note["text"].startswith("I left out a statement") and note["caution"]


def test_found_conversations():
    text = ('I found 2 earlier chats about "Nipah":\n\n1. "what is Nipah" (15 December 2026)\nMy answer: A virus.\n'
            '/open chat-1a2b3c4d\n\n2. "bats" (14 December 2026)\n/open work')
    head, one, two = js("parseReply", text)
    assert head["type"] == "p"
    assert one == {"type": "chat", "title": "what is Nipah", "date": "15 December 2026", "answer": "A virus.",
                   "id": "chat-1a2b3c4d"}
    assert two["id"] == "work" and two["answer"] == ""


# ---------------------------------------------------------------- dates and the activity list
@pytest.mark.parametrize("when,group", [
    ("2026-12-29T00:05:00+05:30", "Today"), ("2026-12-28T23:50:00+05:30", "Yesterday"),
    ("2026-12-24T10:00:00+05:30", "This week"), ("2026-12-02T10:00:00+05:30", "December"),
    ("2025-11-02T10:00:00+05:30", "November 2025"),
])
def test_conversations_are_grouped_by_day(when, group, monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    assert js("dayGroup", when, "2026-12-29T12:00:00+05:30") == group


def test_every_audit_event_has_a_plain_sentence():
    """No event name from the code reaches the page as "doc_update_planned"."""
    import re
    from pathlib import Path

    code = "\n".join(p.read_text() for p in Path("app").rglob("*.py"))
    names = set(re.findall(r'audit\.record\(\s*"([a-z_]+)"', code))
    assert len(names) > 15
    for name in names:
        got = js("describeEvent", {"event": name, "ts": "2026-12-29T06:40:02+00:00", "path": "/x/a.pdf"})
        assert "_" not in got["title"] and got["title"][0].isupper(), name
        assert got["known"], f"add a sentence for {name} in format.js"


def test_event_details_are_readable():
    got = js("describeEvent", {"event": "research_search", "query": "leave rules", "results": 4, "thread_id": "t"})
    assert "leave rules" in got["detail"] and "thread" not in got["detail"]
    unknown = js("describeEvent", {"event": "new_thing", "a": 1, "b": {"c": 2}})
    assert unknown["title"] == "New thing" and "a: 1" in unknown["detail"] and not unknown["known"]


# ---------------------------------------------------------------- approvals
def test_an_approval_shows_what_goes_and_what_comes():
    from app.agents.document_agent import describe_update

    text = describe_update("~/w/docs/report.docx", "# Nipah report\n\n- 5 rows\n\nSame.\n" + "x" * 90,
                           "# Nipah in Kerala\n\n+5 rows\n\nSame.")
    got = js("parseSummary", text)
    assert got[0] == {"type": "text", "text": "Update ~/w/docs/report.docx"}
    changes = [(p["type"], p["text"]) for p in got if p["type"] in ("add", "remove")]
    assert ("remove", "Nipah report") in changes and ("add", "Nipah in Kerala") in changes
    assert ("remove", "- 5 rows") in changes and ("add", "+5 rows") in changes
    assert any(p["type"] == "warning" and "much shorter" in p["text"] for p in got)
    assert got[-1]["type"] == "text" and ".trash" in got[-1]["text"]


def test_a_list_in_another_approval_is_not_a_change():
    text = "Forget everything you asked me to remember:\n- Your name: Vishnu\nYour conversations are kept."
    assert [p["type"] for p in js("parseSummary", text)] == ["text", "text", "text"]
    assert js("parseSummary", text)[1]["text"] == "- Your name: Vishnu"


# ---------------------------------------------------------------- written by the real qwen3:4b (29 Dec 2026)
REAL = """Sure! Here's a friendly and polite letter you can send to your friend:

---

**Subject:** Let’s Have Dinner – Family Meet-Up!

Hi [Friend's Name],

I hope you're doing well! How about [suggest a date, e.g., Saturday, 3rd January 2027]?

Warm regards,
Viishhnu

---

You can replace [Friend's Name] and [suggest a date] with actual details. Let me know if you'd like a different tone!"""


def test_the_letter_ends_where_the_advice_begins():
    intro, letter, advice = js("parseReply", REAL)
    assert intro["type"] == advice["type"] == "p" and advice["text"].startswith("You can replace")
    assert letter["subject"] == "Let’s Have Dinner – Family Meet-Up!"
    assert letter["blanks"] == ["Friend's Name", "suggest a date, e.g., Saturday, 3rd January 2027"]
    assert letter["text"].startswith("**Subject:**") and letter["text"].endswith("Viishhnu")
    assert "---" not in json.dumps([intro, letter, advice])


def test_copying_leaves_the_stars_out():
    assert js("fillBlanks", "**Subject:** Dinner\n\nHi [Name],", {"Name": "Ravi"}) == "Subject: Dinner\n\nHi Ravi,"


def test_a_rule_between_paragraphs_is_not_text():
    assert js("parseReply", "One.\n\n---\n\nTwo.") == [{"type": "p", "text": "One."}, {"type": "p", "text": "Two."}]


# ---------------------------------------------------------------- answers about a picture
def test_the_notes_below_an_answer_about_a_picture():
    from app.agents.picture_agent import NO_READER
    from app.tools.pictures import HARD_TO_READ, LEFT_OUT, NOTE_STARTS

    blocks = js("parseReply", f"The total is 957.\n\n{LEFT_OUT}\n\n{HARD_TO_READ}\n\n{NO_READER}")
    assert [b["type"] for b in blocks] == ["p", "note", "note", "note"]
    assert blocks[1]["text"] == LEFT_OUT[1:-1] and blocks[1]["caution"]
    for start in NOTE_STARTS:  # each one the agent can write
        full = start if start.endswith(")") else f"{start} and so on)"
        assert js("parseReply", f"It is a bill.\n\n{full}")[-1]["type"] == "note", start
    assert js("parseReply", "It is a bill.\n\n(It is from a shop.)")[-1]["type"] == "p"


def test_a_picture_in_the_activity_list():
    assert js("describeEvent", {"event": "picture_read", "words": 12})["detail"] == "12 words of text in it"
    assert js("describeEvent", {"event": "picture_read", "words": 0})["detail"] == "No text found in it"


# ---------------------------------------------------------------- structured answers (30 Dec 2026)
def test_formulas_on_their_own_and_in_a_sentence():
    text = "We get $x^2$ and \\(y\\):\n\n$$\n\\begin{bmatrix}\n1 & 2 \\\\\n3 & 4\n\\end{bmatrix}\n$$\n\nSo $ x = 2 $. \\[ z = 1 \\]"
    blocks = js("parseReply", text)
    assert [b["type"] for b in blocks] == ["p", "math", "p"]
    assert blocks[1]["tex"] == "\\begin{bmatrix}\n1 & 2 \\\\\n3 & 4\n\\end{bmatrix}"
    assert js("parseInline", blocks[0]["text"]) == [
        {"type": "text", "text": "We get "}, {"type": "math", "tex": "x^2", "display": False}, {"type": "text", "text": " and "},
        {"type": "math", "tex": "y", "display": False}, {"type": "text", "text": ":"}]
    assert [p for p in js("parseInline", blocks[2]["text"]) if p["type"] == "math"] == [
        {"type": "math", "tex": "x = 2", "display": False}, {"type": "math", "tex": "z = 1", "display": True}]


def test_lines_that_are_only_formulas_are_a_calculation():
    assert js("parseReply", "$3 - x = 1$\n$ x = 2 $") == [
        {"type": "math", "tex": "\\begin{aligned}\n3 - x &= 1 \\\\[0.4em]\nx &= 2\n\\end{aligned}"}]
    assert js("parseReply", "$x$ is 2.\n$y = 3$")[0]["type"] == "p"


def test_money_and_code_are_no_formulas():
    assert [p["type"] for p in js("parseInline", "it is $ 4 $ or $ f(x, y) $")] == ["text", "math", "text", "math"]
    for text in ("It costs $ 5 and $ 10.", "It costs $5 and the other $10.", "US$ 20 and $30", "between $5-$10", "`$x$` is code"):
        assert "math" not in [p["type"] for p in js("parseInline", text)], text


def test_lines_of_a_calculation_stay_lines():
    """The model writes them below each other without LaTeX line breaks; LaTeX would put them in one line."""
    got = js("parseReply", "$$\n6 - 2x = 2\nx = 2\n$$")[0]["tex"]
    assert got == "\\begin{aligned}\n6 - 2x &= 2 \\\\[0.4em]\nx &= 2\n\\end{aligned}"  # in line at the "="
    got = js("parseReply", "$$x = \\frac{7 + 5}{4}$$  \n$$x = 3$$\n\n$$\\sum_{i=1}^n i$$")
    assert got == [{"type": "math", "tex": "\\begin{aligned}\nx &= \\frac{7 + 5}{4} \\\\[0.4em]\nx &= 3\n\\end{aligned}"},
                   {"type": "math", "tex": "\\sum_{i=1}^n i"}]
    assert js("parseReply", "$$\na &= b \\\\\n&= c\n$$")[0]["tex"] == "\\begin{aligned}\na &= b \\\\\n&= c\n\\end{aligned}"
    assert js("parseReply", "$$\nx =\n\\frac{1}{2}\n$$")[0]["tex"] == "x =\n\\frac{1}{2}"  # one formula over two lines


def test_steps_and_heading_levels():
    got = js("parseReply", "## Step 1: Set it up\nWhy.\n\n**Step 2: Solve it**\n\nStep 3: Check it\nIt fits.\n\n### More\n\n**Only bold**")
    assert got == [{"type": "h", "level": 2, "step": 1, "text": "Set it up"}, {"type": "p", "text": "Why."},
                   {"type": "h", "level": 2, "step": 2, "text": "Solve it"}, {"type": "h", "level": 2, "step": 3, "text": "Check it"},
                   {"type": "p", "text": "It fits."}, {"type": "h", "level": 3, "text": "More"},
                   {"type": "h", "level": 3, "text": "Only bold"}]
    assert js("parseReply", "**Example usage:**\n- a")[0] == {"type": "h", "level": 3, "text": "Example usage"}


def test_lists_inside_lists_and_formulas_in_a_step():
    text = ("1. **Start**: take it\n   $$\n   x = 1\n   $$\n\n2. Then:\n   - one\n   - two\n     more\n3. End\n\nText after.")
    got = js("parseReply", text)
    assert [b["type"] for b in got] == ["ol", "p"]
    first, second, third = got[0]["items"]
    assert first == {"text": "**Start**: take it", "blocks": [{"type": "math", "tex": "x = 1"}]}
    assert second["blocks"][0]["items"][1]["text"] == "two\nmore" and third == {"text": "End", "blocks": []}


def test_numbering_goes_on_after_a_formula():
    got = js("parseReply", "1. First\n\n$$x = 1$$\n\n2. Second")
    assert [(b["type"], b.get("start")) for b in got] == [("ol", 1), ("math", None), ("ol", 2)]


def test_the_answer_stands_out():
    got = js("parseReply", "$$2x = 6$$\n\n**Answer:** $x = 3$ or $x = 0.5$")
    assert got[1] == {"type": "answer", "label": "Answer", "text": "$x = 3$ or $x = 0.5$", "blocks": []}
    got = js("parseReply", "## Step 1: Solve\n**Final Answer:**\n$$x = 3$$\n\nBye.")
    assert got[1] == {"type": "answer", "label": "Final answer", "text": "", "blocks": [{"type": "math", "tex": "x = 3"}]}
    assert js("parseReply", "**Answer** the phone.")[0]["type"] == "p"
    # a fact needs no box: the real model wrote this for "how many days are in a leap year?"
    assert [b["type"] for b in js("parseReply", "It has 366 days.\n\n**Answer:** 366 days.")] == ["p", "p"]


def test_bold_italic_and_quotes():
    assert js("parseInline", "a *b* and **c $x$** 5 * 3 * 2") == [
        {"type": "text", "text": "a "}, {"type": "i", "text": "b"}, {"type": "text", "text": " and "}, {"type": "b", "text": "c $x$"},
        {"type": "text", "text": " 5 * 3 * 2"}]
    assert js("parseReply", "> said\n> twice")[0] == {"type": "quote", "blocks": [{"type": "p", "text": "said\ntwice"}]}


def test_a_formula_that_was_cut_off_shows_as_text():
    assert js("parseReply", "So:\n$$\nx = 1 +") == [{"type": "p", "text": "So:"}, {"type": "p", "text": "x = 1 +"}]


def test_the_real_answer_of_the_model():
    """Written by the laptop's model with the new prompt."""
    text = ("## Step 1: Identify the quadratic equation  \nThe given equation is:  \n$$ 2x^2 - 7x + 3 = 0 $$  \nThis is in the form "
            "$ ax^2 + bx + c = 0 $, where:  \n- $ a = 2 $  \n- $ b = -7 $  \n\n**Answer:** $ x = 3 $ or $ x = 0.5 $")
    assert [b["type"] for b in js("parseReply", text)] == ["h", "p", "math", "p", "ul", "answer"]


def test_plain_text_for_copying():
    got = js("withoutMarks", "## Step 1: Do it\n**Bold** and `code` and *this*\n- item\n\n[1] stays, 5 * 3 * 2")
    assert got == "Step 1: Do it\nBold and code and this\n- item\n\n[1] stays, 5 * 3 * 2"


def test_numbered_headings_and_advice_below_a_letter():
    assert js("parseReply", "### 1. **Speed**\nTCP is slower.")[0] == {"type": "h", "level": 3, "number": 1, "text": "Speed"}
    got = js("parseReply", EMAIL + "\n\n*Note: Replace [Your Name] with yours.*")
    assert got[0]["type"] == "letter" and "Note" not in got[0]["text"] and got[1]["type"] == "p"


# ---------------------------------------------------------------- code in colours (31 Dec 2026)
JAVA = '''// a kite
public class Kite {
    public static void main(String[] args) {
        int n = 42;  /* rows
        of stars */
        System.out.println("    *  // no comment");
    }
}'''
PYTHON = '''import math  # numbers
def area(r):
    """Two lines
    of text"""
    return math.pi * r ** 2 + 1.5e3
print(f'it\\'s {area(3)}')'''


def kinds(text: str, lang: str) -> list[tuple[str, str]]:
    return [(p["type"], p["text"]) for p in js("highlight", text, lang)]


@pytest.mark.parametrize(("text", "lang"), [
    (JAVA, "java"), (PYTHON, "python"), (PYTHON, ""), ("SELECT * FROM t WHERE a = 'x' -- why", "sql"), ("<p class=\"a\">3 < 4</p>", "html"),
    ("#!/bin/bash\nfor f in *.txt; do echo \"$f\"; done", "bash"), ("a 'broken string\nnext", "js"), ("", "c"), ("/* never closed", "c"), ("नमस्ते 123", "")])
def test_coloured_code_keeps_every_character(text, lang):
    assert "".join(t for _k, t in kinds(text, lang)) == text


def test_what_gets_a_colour():
    java, python = kinds(JAVA, "java"), kinds(PYTHON, "python")
    assert java[0] == ("comment", "// a kite")
    assert ("comment", "/* rows\n        of stars */") in java and ("string", '"    *  // no comment"') in java
    assert ("keyword", "public") in java and ("number", "42") in java and ("name", "println") in java
    assert ("comment", "# numbers") in python and ("string", '"""Two lines\n    of text"""') in python
    assert ("keyword", "def") in python and ("name", "area") in python and ("number", "1.5e3") in python
    assert ("comment", "-- why") in kinds("SELECT 1 -- why", "sql") and ("keyword", "SELECT") in kinds("SELECT 1 -- why", "sql")
    # signs that mean something else in the other language
    assert not [k for k in kinds("a = 7 // 2", "python") if k[0] == "comment"]
    assert not [k for k in kinds("#include <stdio.h>\nx--;", "c") if k[0] == "comment"]


def test_an_approval_in_the_activity_list_names_the_file():
    for event in ("approved", "rejected"):
        got = js("describeEvent", {"event": event, "title": "update ~/assistant_workspace/generated_documents/docs/report.docx"})
        assert got["detail"] == "report.docx"
    assert js("describeEvent", {"event": "approved", "title": "Forget everything"})["detail"] == "Forget everything"


def test_the_answer_after_a_comparison_stands_out():
    """Real model, 31 Dec 2026: a table, then "**Answer:** Choose a laptop ..." came without its box."""
    text = "| Feature | Laptop | Tablet |\n|---|---|---|\n| Typing | good | poor |\n\n**Answer:** Choose a laptop."
    assert js("parseReply", text)[1] == {"type": "answer", "label": "Answer", "text": "Choose a laptop.", "blocks": []}
