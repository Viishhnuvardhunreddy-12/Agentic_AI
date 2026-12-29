# Web page redesign (29 Dec 2026)

## Intent

The user: "make sure that UI/UX of the application interface has to be excellent and looks amazing".
The page worked but looked like a form: grey boxes, step timings as the only feedback, raw file paths
instead of files, and emails with "[start date]" left for the user to find and edit elsewhere.

## Idea

A notebook on the user's own laptop. The sidebar is its ink-dark cover, the conversation is the page.
One accent, a **marigold highlighter**, and it always means "look here": the current conversation,
the step being worked on, blanks to fill in, an approval. Nothing else is yellow.

- Type: **Anek** (Ek Type, OFL), one family drawn for Latin, Devanagari and Telugu, so an English, a
  Hindi and a Telugu reply look like the same voice. Shipped in `app/api/static/fonts/`.
- Colour: blue-black ink, cool paper, marigold. Document types keep their usual colours on the file
  icon only (PDF red, Word blue, Excel green). Light and dark follow the laptop's setting.

## What changes for the user

| Moment | Before | Now |
|---|---|---|
| New conversation | one grey sentence | greeting and four starters that fill the message box; the part to change is selected |
| Waiting | "Working (research)..." | the steps, as they happen, with the time; folded to one line afterwards |
| An email or letter | plain text with [placeholders] | a letter sheet: fill the highlighted blanks in place, then Copy |
| "Saved ~/.../x.pdf" | a path | a file card with Open (or Download for Word and Excel) |
| Web answers | URLs | numbered links in the text and a source list with site and date |
| Approval | a box above the message field | takes the message field's place (nothing else can be done then); nothing is pre-pressed |
| Conversations | first 60 letters, no dates | grouped by day, with a filter; finds text inside old chats too |
| Documents | folder paths under Activity | a Documents view: everything made so far, by type |
| Activity | event names and key: value pairs | plain sentences; the app log is folded away |

## Approaches considered

| | Trade-off | |
|---|---|---|
| Plain HTML, CSS and JavaScript modules, as before | No build step, nothing to install, the strict security policy stays | **chosen** |
| React + Tailwind + shadcn in one bundled file (web-artifacts-builder) | Ready-made components, but inline script, which the page's policy forbids (replies quote untrusted web pages), and a Node build | rejected; its style rules are used |

## Rules kept

- Replies are text: parsed by `format.js` (pure functions) and built as DOM nodes by `render.js`,
  never `innerHTML`. Content-Security-Policy stays strict; only `font-src 'self'` is added.
- Opening a document: the server serves only files from `DocumentTools.own_documents()` (a lookup
  in that list, no path from the browser is joined to anything). Read-only.
- The filled-in blanks stay in the browser: they are for copying and are not saved.
- Keyboard: everything reachable, visible focus, Ctrl+K for the filter. Motion only as feedback,
  off with "reduce motion".
