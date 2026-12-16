# Documents-only assistant (16 Dec 2026)

## Intent

The user wants the assistant to focus on three things: web research, making documents, and
voice. File and folder management (move, rename, organize, trash, create folders, open
things) goes away. It caused most of the laptop failures (misroutes, "open the folder named
downloads", "assign marks" refused by the file agent), and a 4B model is more reliable with
fewer jobs.

## Goals

- Every new document is saved in one folder, sorted by type:
  `~/assistant_workspace/generated_documents/{pdfs,docs,spreadsheets,mds,texts}/`
  (PDF, Word, Excel, Markdown, plain text).
- Research + document requests save into the right subfolder.
- Requests to move, rename, delete, open or organize files get a short fixed reply from
  code. The model never claims it did them.
- Kept: chat, research with sources, the clock, voice, the web UI and Docker. Also kept:
  reading documents and editing the assistant's own documents, which needs approval and
  keeps the old version in `.trash`.

## Non-goals

- No file manager, no "open" tool and no saving into user-named folders.
  "Save it in /reports" saves in the type folder and says so.
- No change to research, voice or the clock.

## Decisions

- **Reading the user's files: option A (read only), my call.** The user did not pick A or B;
  A was my recommendation. Downloads and Documents stay readable ("summarise the PDF in
  Downloads") but are never changed. An edit of such a file becomes a new
  "<name> edited" copy in the type folder. Docker mounts these two folders read-only.
  Option B is one setting: `ASSISTANT_EXTRA_ROOTS='[]'`.
- **Delete the code, don't switch it off.** The file agent, file tools, open tool and open
  agent go, with their tests and the file-agent eval. Commit 383845e keeps the old version.
- **The type folders are a constant in the document tools.** Only the parent folder stays a
  setting (`documents_subdir`).
- **TXT gets its own `texts/` folder**, my call: the user listed four folders, and plain text
  is the fifth type the app writes.
- **Markdown sources stay hidden in `generated_documents/.sources/`**, mirrored by relative
  path (`.sources/pdfs/report.pdf.md`). Old flat files keep `.sources/report.pdf.md`.
- **Old documents.** Files already in `generated_documents/` still count as the assistant's
  own and can still be found. A one-time command sorts them into the type folders after a
  typed y/n: `python -m app.sort_documents`.
- **File-management check (code, before the router).** The message starts with a
  file-management verb (move, rename, copy, delete, trash, organize, open, launch, list,
  create or make a folder, find duplicates, zip). Then it is answered by a fixed reply, unless:
  - it is about a document's contents (`is_document_content_request`), or
  - it also asks for research or a document. Then the normal route runs, and a note says
    folders are not handled.
- **Router:** intents become chat, research, document and multi_step. The rule
  "research + document format -> multi_step" stays.

## Approaches considered

1. **Remove file management and route document requests to type folders (chosen).**
   Smallest app, fewest router choices, and nothing left that can change the user's files.
2. **Keep the code but switch it off with a setting.** Rejected: dead code and tests stay to
   maintain, and the router prompt would still need two versions.
3. **Keep the file agent but only for the documents folder.** Rejected: the user asked for no
   file management, and the misroutes would remain.

## Left to the builder

- Wording of the fixed reply, and the CLI/web texts.
- The exact verb list of the file-management check, tested against the laptop transcripts.
- Updating CLAUDE.md, README, COMMANDS, APPLICATION_FLOW and both PDFs.
