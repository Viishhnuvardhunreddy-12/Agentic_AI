# Structured answers (30 Dec 2026)

## Intent

The user pasted a maths answer full of `$$`, `begin{bmatrix}` and missing lines, cut off in the middle, and wrote:
"change many things like output format like in maths etc. make sure that i will give the users to structured output.
with good formatting."

## What was wrong

- The live answer was cut into pieces line by line, so a formula over several lines was changed in fragments, and the
  filter for repeated sentences deleted lines such as `\begin{bmatrix}` and `=`.
- The prompts asked for plain text, because replies may be read aloud.
- An answer ended at 512 tokens.
- "solve step by step" after a picture went to the normal chat, with the badly read text (2Ax) of an old chat.

## Design

**A reply keeps its structure; each place shows it in its own way.**

| Where | How |
|---|---|
| Web page | Markdown blocks (headings, steps, nested lists, tables, code, an answer box) and typeset formulas (KaTeX, MIT, files in `app/api/static/katex/`, nothing from the internet) |
| Terminal | formulas as signs (λ²), bold headings |
| Voice | formulas as signs, no code and tables |
| PDF, Word, text | the same structure, formulas as signs; Markdown files keep LaTeX |

- One text, `LAYOUT`, says how answers look and is in all prompts: a simple question still gets one or two sentences;
  explaining, solving and comparing gets headings, steps, lists, a table. Emails and letters stay plain.
- A live answer shows a formula or a matrix only when it is complete.
- Longer answers fit: 1200 tokens in the chat; the conversation the model sees is cut to what fits its memory.
- Copy gives formatted text to Word or an email, and plain text elsewhere.

## Approaches considered

| | Trade-off | |
|---|---|---|
| KaTeX on the page | 570 KB of local files; builds its elements itself, so the page's strict policy stays | **chosen** |
| The browser's own MathML | smaller; needs a LaTeX converter anyway, and matrices look poor without a maths font | rejected |
| Only signs (λ², [3 1; 1 3]) | nothing to add; unreadable for fractions and matrices, as the user saw | rejected |

## Not included

Typeset formulas in PDF and Word files (they get signs), formulas typed by the user.
