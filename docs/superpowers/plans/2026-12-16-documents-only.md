# Documents-only assistant Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove file/folder management and the open tool. Save every new document in a type
folder under `generated_documents/`.

**Architecture:**
- `DocumentTools` decides the type folder and finds documents by name.
- A code check in the supervisor answers file-management requests with a fixed reply.
- The router keeps four intents.
- A one-time command sorts old documents into the type folders.

**Tech Stack:** Python 3.12, LangGraph, openpyxl/reportlab/python-docx (already used), pytest
with fake models.

**Spec:** `docs/superpowers/specs/2026-12-16-documents-only-design.md`

## Global Constraints

- Type folders: `pdf->pdfs`, `docx->docs`, `xlsx->spreadsheets`, `md->mds`, `txt->texts`,
  all under `settings.documents_dir`.
- Nothing outside `generated_documents/` is ever written. Downloads and Documents are read only.
- Replacing the assistant's own document still needs approval, and the old version goes to `.trash`.
- No new packages. No model call in approval or execute nodes. Plain-text replies, no emojis.
- No model IDs in commits. Commit trailers as in CLAUDE.md's session reminder.

## Review Focus

1. **An old conversation paused on a file approval.** The app must not crash, and the user is
   told to start a new conversation → test in Task 4.
2. **A `.env` that still sets `ASSISTANT_OPEN_APPS` or `ASSISTANT_MAX_PLAN_OPERATIONS`.**
   It is ignored and the app starts → test in Task 4.
3. **"how do I move files in Linux?"** This is a question, not a request: no fixed reply,
   the router decides → test in Task 3.
4. **An old flat `report.pdf` and a new `pdfs/report.pdf`.** Their Markdown sources must not
   overwrite each other → test in Task 1.
5. **"open the excel file and assign arav mehta marks as 96"** still goes to the document
   agent, not the fixed reply → test in Task 3.

---

### Task 1: Type folders in DocumentTools

**Files:**
- Modify: `app/tools/document_tools.py` (move `_human_size`, `_unique` here from file_tools)
- Test: `tests/test_document_tools.py`

**Interfaces (produces):**
- `TYPE_FOLDERS: dict[str, str]`
- `DocumentTools.folder_for(fmt: str) -> Path`
- `DocumentTools.is_own_document(path) -> bool`: True when the parent is `output_dir` or one
  of its type folders.
- `DocumentTools._source_path(path)`: `output_dir/.sources/<relative path>.md`.
- `DocumentTools.find_document(name: str) -> tuple[Path | None, str]`, returning the path
  and a note. It searches the own folders first, then the allowed roots: an exact name,
  else a single fuzzy match. Several exact matches raise `DocumentError` listing where they are.
- `human_size(n) -> str` and `unique_path(path) -> Path`, public in document_tools.

- [ ] **Step 1: Write the failing tests**
  - `test_new_documents_go_to_type_folders`: pdf, docx, xlsx, md and txt land in their folders.
  - `test_edited_copy_goes_to_spreadsheets`
  - `test_old_flat_document_is_still_own`
  - `test_sources_do_not_collide_flat_and_typed` (Review Focus 4)
  - `test_find_document_exact_fuzzy_and_ambiguous`
- [ ] **Step 2: Run them.** `pytest tests/test_document_tools.py -q` should fail.
- [ ] **Step 3: Implement.** `_new_path` uses `folder_for(fmt)`; the guard checks
  `path.parent == folder_for(fmt)`. `__init__` creates the type folders.
- [ ] **Step 4: Run them again.** They should pass.
- [ ] **Step 5: Commit.**

### Task 2: Document agent without file tools

**Files:**
- Modify: `app/agents/document_agent.py`
- Test: `tests/test_document_agent.py`, `tests/test_robustness.py`, `tests/test_multi_step_agent.py`

**Interfaces:**
- Consumes `find_document` and `folder_for`.
- Removes `file_tools`, `_offer_move`, `file_plan` and `handoff` from the results.
- `after_document` returns only `"approve" | "end"`.
- `folder_note(message: str, saved: Path, display: str) -> str` returns "" or a note:
  "I save every new PDF in ~/.../pdfs; I don't create or choose folders."
  It uses the existing `requested_folder` / `created_folders`.

- [ ] **Step 1: Write the failing tests**
  - "make a PDF ... save it in /reports": the reply says `pdfs` and the note, and there is no `file_plan`.
  - "summarise report.pdf" finds `pdfs/report.pdf`.
  - A misspelt own-document name gets a correction note through `find_document`.
- [ ] **Step 2: Run them.** They should fail.
- [ ] **Step 3: Implement.**
  - `parse_request` turns a found path into the full path, so bare names work.
  - `_existing` also checks the type folder for the extension.
- [ ] **Step 4: Run them.** `pytest tests/test_document_agent.py tests/test_multi_step_agent.py -q` should pass.
- [ ] **Step 5: Commit.**

### Task 3: Routing: four intents and the fixed reply

**Files:**
- Modify: `app/graph/state.py`, `app/graph/routing.py`, `app/graph/workflow.py`,
  `app/graph/nodes.py`, `app/agents/multi_step_agent.py`
- Test: `tests/test_graph.py`, `tests/test_multi_step_agent.py`

**Interfaces (produces):**
- `INTENTS = ("chat", "research", "document", "multi_step")`
- `routing.is_file_management(text: str) -> bool`
- `routing.FILE_MANAGEMENT_REPLY: str`
- A graph node `"unsupported"` (code only) leading to END.
- The supervisor sets `intent="unsupported"` before the router is called.

- [ ] **Step 1: Write the failing tests**
  - "move report.pdf to Downloads", "open downloads folder", "organize my Downloads" and
    "create a folder ML": the fixed reply, and the router is not called.
  - "how do I move files in Linux?" goes to the router (Review Focus 3).
  - "open the excel file and assign arav mehta marks as 96" goes to the router (Review Focus 5).
  - "create a folder ML and research gradient descent and save the pdf in it" goes to the router.
- [ ] **Step 2: Run them.** They should fail.
- [ ] **Step 3: Implement.**
  - Remove the `files` → `document` upgrade and the "files" stub.
  - The router prompt drops `files`.
  - The chat prompt lists the new scope.
  - `multi_step` uses `FILE_MANAGEMENT_REPLY` instead of `FILE_OPS_REPLY`.
- [ ] **Step 4: Run them.** `pytest tests/test_graph.py tests/test_multi_step_agent.py -q` should pass.
- [ ] **Step 5: Commit.**

### Task 4: Remove file agent, file tools and open tool; wire the app

**Files:**
- Delete: `app/agents/file_agent.py`, `app/tools/file_tools.py`, `app/tools/opener.py`,
  `app/agents/open_agent.py`, `tests/test_file_agent.py`, `tests/test_file_tools.py`,
  `tests/test_opener.py`, `benchmarks/file_agent_eval.py`
- Modify:
  - `app/config.py`: drop `open_apps`, `max_plan_operations`, `max_listing_entries`,
    `max_hash_bytes` and `tool_max_tokens`.
  - `app/main.py`: `Assistant` without `file_agent`/`opener`; it gets `guard`.
    `/folders` and `/help` texts change. A pending approval whose resume fails says
    "start a new conversation with /new".
  - `app/web.py`, `app/api/server.py` texts, `.env.example`, `deploy/compose.yaml`
    (Downloads and Documents `:ro`), `benchmarks/router_eval.py`.
- Test: `tests/test_config.py`, `tests/test_cli.py`, `tests/test_web.py`,
  `tests/test_docker.py`, `tests/test_robustness.py`

- [ ] **Step 1: Write the failing tests**
  - A `.env` with old keys still loads (Review Focus 2).
  - The compose mounts for Downloads and Documents are `:ro`.
  - A thread paused on a `file_approval` interrupt: a new message still gets an answer, or a
    clear message (Review Focus 1).
- [ ] **Step 2: Delete and rewire.** Run the full suite: `pytest -q -p no:warnings` should pass.
- [ ] **Step 3: Commit.**

### Task 5: One-time sort of old documents

**Files:**
- Create: `app/sort_documents.py` (`python -m app.sort_documents`)
- Test: `tests/test_sort_documents.py`

**Interfaces (produces):**
- `plan_sort(output_dir: Path) -> list[tuple[Path, Path]]`: loose files with a known
  extension, mapped to `unique_path(type folder / name)`.
- `apply_sort(pairs, output_dir, audit) -> int`: moves each file and its `.sources` entry,
  and audits `doc_sorted`.
- `main(argv=None) -> int`: prints the list, asks for a typed y/n, and does nothing on n.

- [ ] **Step 1: Write the failing tests**
  - The plan maps the files and leaves other types alone.
  - Apply moves the file and its source, and a name clash gets " (1)".
  - Answering n moves nothing.
- [ ] **Step 2: Implement, then run.** `pytest tests/test_sort_documents.py -q` should pass.
- [ ] **Step 3: Commit.**

### Task 6: Docs, PDFs, push

- [ ] Update CLAUDE.md:
  - project summary, architecture, hard rule 4 wording;
  - file access replaced by "Documents folder";
  - stage table, additions, directory layout.
- [ ] Update README, COMMANDS.md and APPLICATION_FLOW.md (diagrams). Rebuild both PDFs, and
  check every diagram renders.
- [ ] Run the full suite, commit and push to `claude/pensive-brahmagupta-lf8jlo`.
