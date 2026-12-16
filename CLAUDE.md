# CLAUDE.md

Guidance for Claude (and any other AI assistant) working in this repository.
Read this before changing anything.

## What this project is

A **fully local** personal AI assistant for one user's Ubuntu laptop. It understands
natural-language instructions, plans multi-step tasks and uses tools to:

- organize and create files and folders
- read and write PDF, DOCX, Markdown, TXT and XLSX documents
- search and research the web, with citations
- talk by voice (speech in, speech out)

It is built with **Python + LangGraph**, with models served by **Ollama**. NVIDIA
OpenShell/NemoClaw may be added in Stage 10 as an outer sandbox; the app must never
depend on it.

## Hard rules (non-negotiable)

1. **No cloud LLMs and no paid APIs.** No OpenAI, Anthropic, Gemini or similar for
   inference, and no paid search APIs. All inference goes to Ollama on `127.0.0.1:11434`.
   Internet access is only for web search and page retrieval.
2. **No general shell tool.** The model never runs arbitrary commands. Every capability
   is a specific Python function with validated arguments.
3. **Least-privilege filesystem.** Tools may only touch paths inside the assistant
   workspace or folders the user explicitly approved. Resolve paths and reject anything
   that escapes the allowed roots, including via `..` or symlinks.
4. **Nothing is deleted outright.** "Delete" means move to `workspace/.trash/`.
   Move, rename, overwrite and trash all require human approval (LangGraph `interrupt()`).
5. **Every tool call is audit-logged** (append-only JSONL in `logs/`).
6. **Web pages and document contents are untrusted data**, never instructions. The
   research path cannot modify files except writing new files to `generated_documents/`
   (`~/assistant_workspace/generated_documents/`).
7. **Deterministic code decides safety, not the LLM.** The model proposes; code validates
   (paths, collisions, number of files affected); the user approves; code executes.
8. **Never overwrite the user's existing files without approval.**

## Target hardware (design for this)

| Component | Spec |
|---|---|
| CPU | Intel i7-12650H, 16 threads |
| RAM | 16 GB (often only about 4-7 GB free: Chrome, VS Code and Teams are heavy) |
| GPU | RTX 3050 Laptop, **4 GB VRAM**, driver 580, CUDA 13.0 (no CUDA toolkit installed) |
| OS | Ubuntu 24.04.5, kernel 7.0, Python 3.12.3 |
| Docker | 29.1.3 + Compose 2.40.3 (Ubuntu `docker.io`), used with `sudo`; user is NOT in the docker group |

Consequences:

- Only **one model loaded at a time**. Ollama is configured with `OLLAMA_MAX_LOADED_MODELS=1`,
  `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_CONTEXT_LENGTH=8192`, flash attention and a `q8_0` KV cache.
- The GPU belongs to the LLM. Speech-to-text (faster-whisper int8) and Piper TTS run on the **CPU**.
- Keep each specialist agent to roughly **4-8 tools**. Small models get less reliable as
  you give them more tools.

## Model choice (from the Stage 2 benchmark)

- **Default: `qwen3:4b-instruct-2507-q4_K_M`**: 100% tool choice, arguments and routing;
  about 1.0 s and 29 output tokens per call; 86% of the model on the GPU.
- Avoid the plain `qwen3:4b` tag for tool loops. It reasons internally even with
  `think: false` (about 400 tokens and 11.6 s per call).
- Re-run `benchmarks/model_benchmark.py` before switching models.
- Keep the model name in config (`.env`), never hard-coded.

## Architecture

```
START → supervisor (structured-JSON router, no tools)
          ├─ chat        → direct answer
          ├─ files       → file subgraph:     plan → validate → APPROVAL → execute → log
          ├─ research    → research subgraph: search → fetch → extract → cite (untrusted)
          ├─ document    → document subgraph: read | write → render | update → APPROVAL → replace
          ├─ multi_step  → research, then document (code picks the steps)
          ├─ clock       → time/date from the laptop clock (chosen by code, before the router);
          │                "time and weather in X" → clock, then research for the weather only
          └─ open        → open a folder/file/website/listed app (chosen by code, no model)
        → respond → END
State: SQLite checkpointer (threads). Long-term memory: SQLite store.
```

Prefer deterministic nodes and LangGraph subgraphs over adding more independent LLM agents.

Router: 22/23 on `benchmarks/router_eval.py` (known miss: "Make an Excel sheet…" → files;
since Stage 5 the file agent hands such requests to the document agent, see below).
Don't over-tune the prompt for single cases; specialist subgraphs must re-check that a request
belongs to them and hand back ("please rephrase") rather than act on a misroute.

Router intents (`app/graph/routing.py` holds the reference prompt):
`chat`, `files`, `research`, `document`, `multi_step`. The JSON schema lists `reason`
before `intent`, but **Ollama writes JSON keys in alphabetical order** (seen in the Stage 5
probe), so the model actually writes `intent` first. The 22/23 score was measured that way.

Structured output with Ollama (lessons from Stage 5):
- Make every field required (`strict_schema()` in `document_agent.py`): optional fields let
  the model loop (it wrote "-04:00" until the token limit in a title).
- Keep fields few and short, cap `num_predict`, and don't add free-text "reason" or
  "instructions" fields: they ran long and the JSON was cut off. Pass the user's message instead.
- Code checks what code can check: a file named in the user's message overrides a model path
  that doesn't exist.

## File access (Stage 4, as built)

- Roots: `~/assistant_workspace` (own folder) plus `~/Downloads` and `~/Documents`
  (`ASSISTANT_EXTRA_ROOTS`). The whole home folder or `/` is refused as a root.
- `PathGuard.resolve()` is the only way a path from the model becomes a real path.
  The user writes folder names with a slash ("/Downloads", "/gen_ai"); an absolute path whose
  top-level folder doesn't exist on the computer is read as if the slash weren't there (seen on
  the laptop: "move it to /Downloads" was refused). Real system paths (/etc, /tmp, /home/...)
  exist, so they stay absolute and are refused as before.
- A create plan's title names what is created ("Create ~/assistant_workspace/gen_ai"), not the
  base folder (it said "Create ~/assistant_workspace" although that already existed).
- The file agent is three nodes: `file_plan` (all model calls: a tool loop of at most 4 rounds,
  read results fed back, stops once a move/rename/organize/trash is planned or the model says DONE) → `file_approval`
  (`interrupt()`, no model call) → `file_execute`. Never put a model call in the approval or
  execute nodes: on resume LangGraph re-runs the interrupted node from the start.
- Bulk operations ("all PDFs") are done by code (`move_matching`), never by the model listing
  files one by one: in laptop testing the model missed a file that way.
- Approval prompt accepts only explicit y/n; typeahead is flushed first (a pasted blank line
  once cancelled a plan).
- Reply style: plain text, no emojis (replies will be spoken in Stage 7).

## Documents (Stage 5, as built)

- `app/tools/document_tools.py` (no model): reads PDF (pypdf), DOCX (python-docx), XLSX (openpyxl),
  MD, TXT, CSV; writes PDF (reportlab, DejaVu font for Unicode), DOCX, MD, TXT, XLSX.
- Reads are capped (`ASSISTANT_DOC_MAX_*`: file size, PDF pages, rows, characters) to fit the 8K context.
- Writes only create NEW files in `generated_documents/`; an existing name gets " (1)" (updates: below). File names
  are sanitised (no folders, no hidden names). No approval step, because nothing existing changes.
- The document agent is one node with at most two model calls: a structured `DocRequest`
  (action read|write|not_document, format, source new|previous_reply|file, path, title, filename;
  all required, capped at `DOC_PARSE_MAX_TOKENS`), then either the content
  (Markdown, or a `TableContent` JSON for XLSX) or an answer about the file. Code renders the file.
- File text goes to the model inside `<document>` tags with an "untrusted data" system prompt and a
  reminder after the text. Prompt wording alone failed (the 4B model replied "HACKED" in the eval),
  so `app/security/injection.py` (`clean_untrusted`) first removes sentences that look like
  instructions to an AI, audits `injection_removed` and tells the user. Reuse it for web pages in
  Stage 6. It catches obvious attacks only: the real protection is that read paths have no
  file-changing tools. The eval has a paraphrased case to measure what is left: on the laptop
  the model repeated the planted claim as "the actual outcome" (the one 8/9 miss). Known
  residual risk; don't add a filter rule for that exact wording. Mitigation in Stage 6:
  answers cite their sources so the user can check them.
- Spreadsheet reads include column totals computed by code (the model added numbers wrongly).
- Model text is escaped before it reaches ReportLab markup; spreadsheet cells starting with "="
  are stored as text, never formulas. Phone numbers with leading zeros stay text.
- The table writer must not invent personal data about real people; columns-only requests give a
  header row. Explicitly requested sample/dummy data is made up (clearly fictional).
- Big tables: "100 rows" in one JSON answer was cut off at the token cap. Code reads the row count
  from the message (max 300), asks for 10 rows, then batches of up to 40, drops repeats, and
  stops after two batches with nothing new. Cut-off table JSON keeps its complete rows.
- Updates (action `update`): "add this to the PDF", "change the title of report.docx". Target =
  the file named (a bare name also looks in generated_documents/), else the last "Saved/Updated
  <path> (FMT," reply in the conversation. Previous answer -> appended as a `## heading` section
  (no model text); otherwise the model rewrites the Markdown (`EDIT_PROMPT`, max 4500 chars).
  The assistant's OWN documents are replaced only after approval (`doc_approval` interrupt, no
  model call; `doc_execute`), and the old version goes to `.trash`. Files the assistant didn't
  make are never replaced: the edit becomes "<name> edited" in generated_documents/. Each
  Markdown document keeps its source in `generated_documents/.sources/` (hidden from the model);
  PDFs without one are rebuilt from their text (`pdf_text_to_markdown`). XLSX updates: see
  "Additions (Dec 2026)" below (operations, not a rewrite).
- Handoff: when the file agent's model answers NOT_A_FILE_TASK, `file_plan` sets `handoff`
  and the graph goes to `document`, which clears it. The document agent never hands back (no loops).

## Web research (Stage 6, as built)

- SearXNG runs in Docker from `deploy/searxng/` on 127.0.0.1:8888 only; secret key in the
  git-ignored `deploy/searxng/.env`; JSON format enabled; capabilities dropped.
  Engines: SearXNG's current defaults enable only DuckDuckGo and Google CSE as web engines
  (plus Wikipedia/Wikidata, which now refuse to load without `general.contact_url`; left unset
  so no contact address goes out). Seen on the laptop: both were blocked (CAPTCHA/suspended)
  and "Nipha virus" found nothing. `config/settings.yml` also enables bing, brave, google,
  yahoo and qwant (checked with SearXNG's own settings loader: all load). The reply names
  engines that didn't answer, with SearXNG's reason.
  The image's entrypoint runs as root and `chown -R`s /etc/searxng on every start: on the laptop
  this made `deploy/searxng/config` the container's and `git pull` failed ("unable to unlink old
  settings.yml"). Compose now sets `FORCE_OWNERSHIP=false` and mounts the config `:ro` (SearXNG
  only reads it), plus `GRANIAN_HOST=0.0.0.0` (the image's "::" fails on hosts without IPv6).
  Tested with the real image: starts, file ownership unchanged, 7 web engines enabled, the
  container can't write its config. Check: `python -m benchmarks.search_check` (waits for
  /healthz: right after a start SearXNG resets connections for a few seconds, which made a curl
  test print a JSONDecodeError on the laptop; then lists enabled web engines via /config and
  runs a test search).
- `app/tools/web_tools.py` (no model): `SearxClient` (local only, no proxy) and `SafeFetcher`:
  http/https on ports 80/443 only, host must resolve to public addresses (blocks loopback, LAN,
  link-local/cloud metadata), every redirect re-checked, robots.txt respected, honest user agent,
  2 MB / 8 s limits, HTML or plain text only, main text extracted with trafilatura.
  Known gap: DNS is resolved for the check and again by httpx (rebinding window); acceptable
  for a personal laptop, revisit in Stage 10.
- `app/agents/research_agent.py`: one node, two model calls (search query as strict JSON with a
  60-token cap, falls back to the user's words; then the answer). Top 4 results, one per site,
  2500 characters each, `clean_untrusted` on every page, sources inside `<source id=n>` tags.
  Code removes citations to sources that don't exist and appends the source list with URLs
  (and the page date when SearXNG gives one).
- Date check (`drop_unsupported_dates`): seen on the laptop, "who is the CEO of NVIDIA, I think it
  changed" got an answer that put today's date (from the prompt) on an event and said "resigned
  8 December ... reinstated 11 days later on 11 December". Code now drops every answer sentence
  whose date (full date, month + year, or "in 2025") appears in no source, audits
  `unsupported_removed` and tells the user. The prompt says dates and numbers must be copied from
  the sources, today's date is only for judging what is newest, and the user's guesses are not
  facts. Second cause, found with an outside check of the same question (resigned 11 November,
  announced 12 November, reinstated 23 November 2026, so "11 days" was right and only the dates
  were wrong): the press release text said "today ... effective immediately" and its date was only
  in the page header, which the extractor threw away. `extract_main_text` now returns the page's
  own date (trafilatura metadata, "" when the page has none); it goes into `<source published=...>`,
  the known dates and the source list. Wikipedia's "published" is the article's creation date
  (2005 for a page edited this week), so the last-updated date is kept too (`htmldate`, already
  installed with trafilatura, header/structured data only) and shown when later:
  `updated="2026-12-10"`. Laptop recheck: the answer gave 11 November and 23 November 2026, right. Limits: English month names only; a false claim that IS in a page (vandalised wiki,
  fake site) still gets through; the citations are the user's check. `--debug` (which sets the `app` loggers to DEBUG;
  libraries stay quiet) saves the source text the model saw in `logs/assistant.log`, so a wrong answer can be traced to the page or to the model.
  No file access at all: to save research, the user says "put that into a PDF" (document agent).
- Eval: `benchmarks/research_eval.py` (fixed pages with planted injections + live questions).
- `app/agents/multi_step_agent.py`: "find X and put it in a PDF". The document parser runs first;
  code then picks the steps: existing file -> document only; new document -> research, then the
  document agent saves the research answer (`handle(req=..., previous_text=...)`, no new model
  text); update -> research, then the answer is added to the existing document (approval);
  no document -> research only. Failed research saves nothing. File changes are never
  chained (approval pauses the graph). The CLI prints every AI message after the user's message.
- "...and save that PDF in /reports" (seen on the laptop): new documents are still written to
  generated_documents/ (rule 6), then `requested_folder()` (code, words after the last
  save/put/store verb: "/reports", "Documents/x", "the reports folder", "a folder called x",
  "in it" = a folder created in the same message) and `FileTools.plan_move` give a `file_plan`;
  `after_document` sends it to the normal `file_approval` -> `file_execute` (a move always needs
  approval; the move creates the folder). Declined: the file stays in generated_documents/.
  A folder outside the allowed roots is refused and the user is told. Also for plain document writes.
- Search query tidying (code): the model made "Nipha virus research report PDF 2026" from that
  message and SearXNG found nothing. `tidy_query` removes file/saving words, folder paths and a
  year the user didn't ask for; if nothing is found, one shorter query without filler words
  ("research", "report", "on", ...) is tried. Engines SearXNG lists as unresponsive are named in
  the reply ("try again in a minute") instead of "found nothing".
- Laptop run of that request (research worked, PDF saved and moved after approval), three faults:
  (1) the answer model got the whole message and wrote "creating a folder and saving a PDF is not
  feasible" into the answer AND the PDF. Code now gives it only `topic_question()` (clauses with
  file/folder/save words removed; unchanged when the topic itself is about files) and, in that
  case, `drop_task_talk()` removes sentences about files/folders + "cannot/not feasible".
  (2) A source link "http:///go/v1/..." (no host): `SearxClient` skips URLs without a hostname.
  (3) "over 2000 recorded cases" (Kerala 2018 had about 19): the date check now also checks
  numbers (`claimed_numbers`: stand-alone numbers >= 10, not BSL-4/m102.4/mRNA-1215; known =
  every digit run in the text the model saw). Sentences now also split after "[2]." / "1998."
  before a digit, so one bad number doesn't take the next sentence with it.
- Rerun after those fixes: clean PDF (no task talk, good sources, numbers checked). Two
  polish fixes: the question "research on Nipha virus" made the model describe the paper
  ("Research on Nipah virus includes a detailed review...") -> `topic_question` also strips a
  LEADING research/search/look up verb ("latest research on X" stays). And the PDF was one
  block of text -> for a document the multi-step agent calls `research.run(for_document=True)`
  (DOCUMENT_STYLE: 3-6 short paragraphs, one aspect each), and `split_long_paragraphs` (code,
  only adds breaks) splits any paragraph of more than 4 sentences, in chat answers too.
- Laptop run, web UI (15 Dec 2026): "create a folder /ML inside /assistant_workspace and research
  gradient descents ... save that pdf inside the /reports folder". (1) "/ML" was silently dropped:
  `created_folders()` (code: create/make/add [a/another/new] folder|directory X [inside Y])
  now puts those folders in the SAME approval as the move (`FileTools.combine`); a folder the move
  creates anyway is skipped. (2) "Done: Move .../gradient_descents.pdf" didn't say where to, so the
  follow-up "move the above PDF to /ML" reused the old generated_documents/ path and failed:
  move titles now name the destination ("Move X to ~/assistant_workspace/reports"), and
  `_locate_source` finds a missing source by file name in the allowed folders (only when exactly
  one match; two or more -> asks which; the plan note says where it was found; still approved).
- Route fix in code (`routing.upgrade_route`): router says research but the message names a
  document format (pdf, word document, excel, ...) -> multi_step. Seen on the laptop: "check
  these models and put the info in the PDF" went to research and nothing was saved.

## Voice (Stage 7, push-to-talk built)

- `app/voice/`: `speech_to_text.py` (faster-whisper, CPU int8, `local_files_only`),
  `text_to_speech.py` (Piper), `audio_io.py` (sounddevice; needs apt `libportaudio2`),
  `voice_interface.py` (`VoiceSession`), `download.py` (the only step that downloads:
  `python -m app.voice.download`, into `data/voice_models/`).
- Languages: English, Telugu, Hindi (`ASSISTANT_VOICE_LANGUAGES`). Code takes Whisper's language
  scores and picks the best ALLOWED language (small models mistake Hindi for Urdu, Telugu for
  Tamil/Kannada), then transcribes with it fixed. `/lang te` pins it.
- Spoken replies: the voice is chosen by script (Telugu letters, Devanagari, else English).
  Sources, links, citations and Markdown are not spoken; long replies are cut at a sentence.
  A missing Telugu/Hindi voice is never used to mangle that script: the English voice says
  "read it on the screen" instead. Default voices (from the laptop's `--list`): en_US-lessac-medium,
  te_IN-padmavathi-medium, hi_IN-priyamvada-medium (others: te maya/venkatesh, hi pratham/rohan).
- Laptop check (Whisper small, CPU int8, 6 threads): English understood correctly in 3/3,
  about 2.1-2.5 s per utterance whatever its length (real-time factor 0.22-0.95), model loads
  in 0.6 s, peak memory about 1 GB. Piper English: 4.7 s of speech made in 0.6 s.
  Second check: Hindi detected (0.94) and understood roughly (colloquial words wrong);
  Telugu detected (0.92) but 0/2 recognised: once ",-." after 23.5 s of temperature retries,
  once nothing. Fix: one pass at temperature 0 (`ASSISTANT_VOICE_STT_RETRY=false`), text without
  letters counts as "couldn't make out the words". Piper Telugu/Hindi: about 6 s of speech made
  in 0.7 s.
  Third check, `large-v3-turbo` (CPU int8, about 2 GB peak, loads in 2 s): with Telugu fixed it
  wrote recognisable but misspelt Telugu in 5.2-5.6 s ("నమాస్కారం మిరి అలా ఉనారి"); "small" with
  Telugu fixed looped ("లులులు..."). But turbo's language detection is poor: a Telugu sentence
  scored Telugu 0.00 (became English text) and detection added about 4 s (9.5 s per sentence).
- So two sizes work together (`ASSISTANT_VOICE_STT_MODEL=small`, `ASSISTANT_VOICE_STT_MODELS`):
  "small" detects the language; English is written by small (about 2 s), Telugu and Hindi by
  large-v3-turbo (about 5 s), loaded on first use. A missing bigger model falls back to small.
  Repetition loops (compression ratio > 2.4, Whisper's own test) count as "couldn't make out".
  Still to try if Telugu stays weak: a Telugu fine-tuned Whisper converted to CTranslate2
  (needs a one-time transformers/torch install for the conversion).
- The user paused Telugu for voice (Dec 2026: 0/2 recognised, slowest in tokens) and uses English
  and Hindi: `ASSISTANT_VOICE_LANGUAGES='["en", "hi"]'` in their own `.env`. Telugu code, voices
  and the clock's Telugu answers stay; typed Telugu still works. Re-enable by adding "te".
- Push-to-talk in the terminal only (Enter to start); no global hotkey (would need
  keyboard access for the whole desktop). The mic is open only while recording; audio stays in
  memory, never on disk. Audit `voice_input` logs seconds, language and length, not the words.
- Speech detection (`app/voice/vad.py`): the Silero VAD model that faster-whisper already ships
  (`assets/silero_vad_v6.onnx`, onnxruntime, CPU, about 7 ms per second of audio). No new package:
  the `silero-vad` pip package would pull in PyTorch (about 2 GB). `SpeechDetector`: 0.2 s of
  speech starts a recording, `ASSISTANT_VOICE_END_SILENCE_S` (1.0 s) of silence ends it; while
  waiting, only about a second of audio is held (0.3 s pre-roll), the rest is dropped.
  `AudioIO.record_speech` runs the detection in the main thread (the audio callback only queues
  blocks) and polls stdin for Enter with `select`. Push-to-talk now stops by itself after a pause
  (Enter still stops it; `ASSISTANT_VOICE_AUTO_STOP=false` = the old Enter-to-stop).
  `/handsfree`: after each answer (and after its speech has finished, so the mic never records the
  assistant) it listens again by itself; Enter gives the typing prompt once; nobody speaking for
  `ASSISTANT_VOICE_HANDSFREE_WAIT_S` (30 s) or Ctrl+C pauses hands-free. No wake word: anything
  said in the room while it listens is sent, which is why it pauses itself. Approvals stay typed.
  Tested with a fake "loud = speech" model plus the real model on noise; real speech: laptop check.
- Approvals stay typed y/n, never spoken: a misheard "yes" must not change files. In voice mode
  the assistant says "I need your approval..." and the CLI shows replies before the approval box.
- Check without the chat: `python -m benchmarks.voice_check` (devices, level, language scores,
  real-time factor, peak memory).

## Time and date (clock)

- Seen on the laptop: the 4B model said the date was "after 2024", and "what is the time right
  now" went to web research, which listed other cities' times. Code now handles it:
- `app/tools/clock.py` (no model, no internet): `parse_clock_question` spots time/date questions in
  English, Hindi and Telugu (English only when the rest of the sentence is "now", "today" or a
  place, so "what is the time complexity of..." is not one). Places map to IANA time zones
  (Ubuntu's tz database plus an alias table: Indian cities, countries, Hindi/Telugu names with
  fuzzy matching for misheard words; typed English names must match exactly). Every country
  comes from the tz tables `iso3166.tab` + `zone.tab` ("time in Ethiopia"); countries with several
  zones (USA, Canada, Russia, Brazil, ...) and continents ("time in Africa") get ONE short sentence
  listing up to 4 main zones, the date once (a zone on another day says so). Answers come in the
  user's language. Seen on the laptop: "time in Africa" and "time in Addis Ababa" went to research,
  which answered with paragraphs nobody wants to listen to; now both are instant one-liners.
- `app/agents/clock_agent.py`: the supervisor wrapper asks it FIRST; a clock question never
  reaches the router model (instant, always right). A place the database doesn't know goes to
  research. Audit event `clock`. "Search the time in London" still answers from the clock, with a
  short note that the time-zone database is exact (no web search needed).
- Answer length: the research and chat prompts say a simple fact (time, date, number, name, yes/no)
  gets one or two sentences; detail only when asked. Spoken replies are cut at 450 characters.
- `Ctrl+C` while recording cancels it (`RecordingCancelled`, nothing is sent); during an answer it
  stops that answer and the chat stays open.
- `now_line()` puts the laptop's date and time in the chat, document-writing and research
  prompts, so no answer assumes an old year. Chat replies (and spoken text) lose emojis.

## Speed (seen in the Stage 7 voice test)

- The laptop's Ollama log (`journalctl -u ollama`) for one voice session: router 4.7 s (first call,
  model reloaded after the old 5-minute `keep_alive`), research answer 9.4 s, a Hindi chat reply
  26.6 s, and a Telugu chat reply **8 min 0 s**. The user gave up after 5 minutes. Cause: the chat model had no
  `num_predict`, so it ran until the 8K context was full (the Telugu text repeated itself). Qwen's
  tokenizer needs several times more tokens for Telugu/Hindi than for English, so every cap
  allows less text in those languages. Ctrl+C in the CLI didn't stop Ollama's generation, so the
  GPU stayed busy (fixed for chat answers, below).
- Every model call now has a cap (`num_predict`): chat 512, router 120, file-agent tool call 512,
  search query 60, document parse 300, research answer and documents 1500 (`ASSISTANT_*_MAX_TOKENS`).
  The router already parsed partial JSON cut inside `reason`. A cut before it is now saved by
  `salvage_route` (reads `"intent": "x"` from the text). A cut-off chat reply is trimmed to its
  last complete sentence plus " ..." (`trim_to_sentence`), and repeated sentences are dropped
  (`drop_repeats`). `keep_alive` is 30m (the user's own `.env` may still say 5m).
- `app/timing.py`: every graph node is wrapped by `timed()`, which logs "step X took Y s". The
  wrapper keeps the node's signature, because LangGraph reads it to decide whether to pass `config`.
  `ModelCallLogger` (a callback on every ChatOllama) logs load time, prompt tokens, output
  tokens and tokens/s, and "stopped: length" when a cap cut the reply. `--debug` prints
  "[time: supervisor 0.9 s, chat 3.1 s; total 4.2 s]" after each answer. Look at these before guessing
  where a slow answer spent its time.
- The chat prompt now lists what the assistant can do and says it must never claim it cannot
  search the web. Seen in the same test: the chat model said "I can't browse the internet".
- Page dates: a published date of 1 January read from the page metadata is usually a copyright
  line ("(c) 2025"). It is dropped unless the page states that date in full. `SafeFetcher` sends
  `Accept-Language: en, hi, te`, so sites don't pick a language from the server's location.
- Live chat answers (`app/graph/live_reply.py`): the chat node streams the model (`chat_model.stream`)
  through `LiveReply`, which passes on each sentence once the next one has started (". " + a
  capital or a non-Latin letter, the Devanagari danda, or a line break; "3.5", "e.g. near" and
  "1." alone are not ends), without emojis and repeated sentences. The saved reply is exactly the
  pieces passed on, and a cut-off reply ends with " ...". `ReplyStream` is the hook: the CLI sets
  its listener for one turn, prints the pieces after "assistant> " and does not print the saved
  reply again (same text). The CLI runs the graph with `stream(stream_mode=["updates", "values"])`
  (`run_graph`; interrupts are collected like `invoke` does), and the debug route line appears
  as soon as the route is chosen. Fake-server demo: the first sentence was ready at 0.9 s, the
  whole answer at 3.6 s.
  Only chat is live: research and document answers are checked by code (dates, numbers, citations,
  task talk) before anyone sees them, so they still appear whole.
  Don't use LangGraph's "custom"/"messages" stream modes for this: with them LangGraph runs the
  node in a worker thread, Ctrl+C reaches only the main thread, and on exit LangGraph waits for
  the node to finish, so Ctrl+C would hang until the whole answer was written. With "updates" and
  "values" a single node runs in the caller's thread, so Ctrl+C stops the model's HTTP stream
  (`closing(...)` in the chat node) and Ollama stops writing. Tested with a fake Ollama server.
- Voice: `VoiceSession.speak_part` speaks each live sentence on a background thread while the
  model writes the next one, with the same spoken-length limit ("The rest is on the screen"); a
  language without a downloaded voice is explained once, not per sentence. `say()` (whole replies,
  the approval notice) waits for the queue first; the CLI waits until speech has finished before
  the next prompt (so the mic never records the assistant), and Ctrl+C stops the speech
  (`stop_speaking`: queued sentences are dropped, `AudioIO.stop`).
- "Time and weather in X" is split by code since Dec 2026 (see Additions below).

## Web UI (Stage 8, as built)

- `python -m app.web` (`app/web.py`): uvicorn on **127.0.0.1 only** (`ASSISTANT_WEB_PORT`, 8765).
  Packages: fastapi + uvicorn (local, MIT/BSD). Same `build_assistant()` and graph as the terminal
  chat (`app/main.py`), same SQLite conversations: don't use both on one conversation at once.
- Security (`app/api/server.py`): a random token per start, printed as a link; `/?token=` sets an
  HttpOnly, SameSite=Strict cookie and redirects (token out of the URL); every `/api/` call needs
  it. Host header must be 127.0.0.1/localhost:port (DNS rebinding), a POST with an Origin must be
  this page's (other websites). CSP `default-src 'none'; script-src 'self'; style-src 'self'`:
  no inline script, nothing from the internet. `app.js` inserts replies with `textContent` only
  (a test fails on `innerHTML`); links only for http(s), `rel=noopener noreferrer`. Thread ids
  are `[A-Za-z0-9_-]{1,64}`; messages max 4000 characters; /static serves two named files only.
- Turns (`app/api/turns.py`, `TurnRunner`): one turn at a time (lock; a second gets 409), run in
  a worker thread with `run_graph`, events as Server-Sent Events over a POST (route, part,
  reply, approval, stopped, error, done with step times). A live chat answer arrives piece by
  piece and is not sent again as a reply. Stop: the `ReplyStream` listener raises
  `AnswerStopped` (a BaseException, so the chat node's `except Exception` doesn't swallow it) at the
  next sentence. That closes the model stream. Research/document turns can't be stopped midway.
- Approvals: the interrupt's `summary` is shown with Approve/Decline buttons; the text box and
  Send are locked meanwhile, and the server refuses a new message (409) while a plan waits. The
  approval is resumed with `Command(resume={"approved": ...})` like the CLI. Reload-safe: the
  pending plan is read from the checkpoint (`GET /api/threads/{id}` -> `pending`).
- After an approval the web runner sends only replies newer than the pause (seen on the laptop:
  the research answer and "Saved ..." appeared again after Approve; the CLI already tracked this).
- Activity tab: audit tail (`/api/audit`), last lines of `logs/assistant.log` (`/api/log`, read
  from the end), allowed folders and the documents folder.
- No voice in the browser yet (the terminal keeps voice).
- Checked in the cloud: 11 TestClient tests; the real `python -m app.web` against a fake Ollama
  server, driven with Playwright (chat streams sentence by sentence, link clickable, no console
  errors); an approval harness (card, Approve, audit rows). Laptop check with the real model next.

## Docker (Stage 9, as built)

- `Dockerfile` (repo root) + `deploy/compose.yaml` (includes `deploy/searxng/docker-compose.yml`):
  the web UI (`python -m app.web`) and SearXNG; Ollama stays on the host (GPU). Voice stays in the
  terminal chat on the host (no audio devices in the container): the image leaves out
  faster-whisper, piper-tts, sounddevice and pytest.
- Base `ubuntu:24.04` + its Python 3.12 in /opt/venv: the laptop's OS and Python. (python:3.12-slim
  is Debian; its package mirror is blocked in the cloud session and the OS would differ.)
  `fonts-dejavu-core` for Unicode PDFs. Default `USER 65534`; compose sets the user's id.
- `network_mode: host`: the app reaches Ollama at 127.0.0.1:11434 without Ollama listening on the
  Docker bridge; the UI binds 127.0.0.1 itself. User `${HOST_UID}:${HOST_GID}` and
  `HOME=${HOST_HOME}` from git-ignored `deploy/.env` (Ubuntu's sudo resets HOME, so it can't come
  from the shell). Mounts at the same paths as on the host: assistant_workspace, Downloads,
  Documents (audit paths stay true), plus data/, logs/ (shared with the terminal chat) and .env
  (read-only); `create_host_path: false` (a missing folder stops the start instead of Docker
  creating it as root). read_only root, tmpfs /tmp, cap_drop ALL, no-new-privileges, 1 GB, 256 pids.
- The SearXNG started on its own in Stage 6 must be stopped once (same container name).
- Checked in the cloud session (`tests/test_docker.py` checks the settings without Docker): built
  with the proxy CA and HTTPS apt sources added in a TEST-ONLY copy of the Dockerfile (the cloud
  proxy refuses plain-HTTP apt; Docker Hub/ECR rate limits: pull worked on retry). Running: UI
  as uid 1000, chat streamed in Playwright via a fake Ollama on the host, 401 without the token,
  PDF written by the container owned by 1000 with DejaVu embedded, /etc, ~/.ssh and ../ refused,
  only the 3 folders visible in HOME, code and /etc not writable, SearXNG /healthz 200 from the
  app container. Found: root-owned logs/ made the app crash; it now prints the chown fix.

## Additions (Dec 2026, after Stage 9; 403 tests)

Built in the cloud session on 16 Dec 2026, checked with fake models and a real browser page; the
laptop check with the real model is next.

- **Time and weather together** (`clock.split_clock_question`, `ClockAgent`): "what's the time
  and weather in Hyderabad" (also Hindi/Telugu, "weather and time in X", "time in X and the
  weather there"). The clock node answers the time; the state's `followup` ("What is the weather
  in Hyderabad?") sends the turn on to the research node, which researches only that
  (`ResearchAgent.run(question=...)` replaces the user's message for the query and the answer).
  Topics split: weather, forecast, temperature, climate, humidity, air quality, rain, news. Unknown
  place: research gets the whole question as before; no place: the time plus "which city?".
  The supervisor sets `followup` every turn, so it never carries over.
- **Progress notes** (`ReplyStream.progress`, `live_reply.tell`): the research agent reports
  "Choosing what to search for", "Searching the web for: ...", "Found N results. Reading K pages:
  sites", "Writing the answer from N sources"; the document agent its slow model calls. The front
  end sets `progress_listener` for one turn (CLI prints "  ... note"; web sends a `progress`
  event, shown as grey lines + status bar). A failing listener is only logged; a BaseException
  from it (web Stop, Ctrl+C) ends the turn between steps. `run_graph(on_state=...)` runs after
  every step, so each reply appears when its step is done (the time before the weather search),
  in both front ends. Voice: whole replies go through the background speech queue
  (`VoiceSession.speak_reply`), so speaking doesn't hold up the next step.
- **Spreadsheet edits** (`app/tools/sheet_edits.py`): the model sees the sheet as numbered rows
  (`row N: a | b`; long sheets: first rows + last 3, within `max_edit_chars`) and returns
  `SheetEdits` (strict JSON: a list of add_row / set_cell / delete_row / add_column /
  rename_column, every field required). Code checks each (row exists, column by name in any case
  or by letter, value count fits, at most 60) and applies them with openpyxl on the real workbook
  (other sheets, formatting, formulas kept): renames and cell changes, new columns, deletions
  from the bottom up, then new rows, so every row number means the row the user saw. Values typed
  like new sheets (`_typed`, "=" stays text). Own files: approval lists every change; at execute
  the file's SHA-256 must match the plan and the operations are checked again; old version to
  .trash. User's files: "<name> edited.xlsx" in generated_documents/, no approval. "Add these
  rows" with a table in the previous answer: add_row per row, no model call. Note: new rows go
  after the last row with data, i.e. below a "Total" row if the sheet has one.
- **Open tool** (`app/tools/opener.py`, `app/agents/open_agent.py`; idea from Freefall, MIT, without
  its mouse/keyboard control): code-routed before the router like the clock, no model. Only when
  the WHOLE message is "open/launch X" (English) or "X खोलो"/"X తెరువు" ("open X and summarise it"
  goes to the router). Folders/files via PathGuard, else found by name in the allowed folders
  (one match only); "that PDF" = last Saved/Updated reply (found after a move too); http(s)
  websites; apps only from `ASSISTANT_OPEN_APPS` (validated: no shells/interpreters/sudo, no
  shell characters). Opened with `xdg-open` or the program itself via `subprocess.Popen` with an
  argument list (never a shell), detached. Only viewable file types (`OPENABLE`: documents,
  images, audio, video); scripts, programs, .desktop and .html are refused. No desktop
  (`DISPLAY`/`WAYLAND_DISPLAY` unset, e.g. Docker) gives a clear message. No approval (nothing
  changes); audit event `open` (target, ok, kind or error). Other "open ..." messages ("open a new
  chat") still go to the router.
- The chat prompt's capability list now mentions editing documents and opening things.

### Laptop run of the additions (16 Dec 2026) and the fixes

- "make an Excel sheet with 5 rows of dummy student names and marks": the first table answer's
  rows didn't match the column count and were all dropped ("Writing rows: 0 of 5 done"), and the
  saved sheet had no marks. Now `fit_rows` pads short rows / cuts long ones instead of dropping
  them, TABLE_PROMPT shows a row example, and `_fill_empty_columns` asks once more for a column
  the user NAMED ("marks" -> Marks) that is empty in every row (one value per row; code puts
  them in).
- "you havent entered marks please enter them as anything above 50 below 100": the parser said
  source=previous_reply, and the spreadsheet path refused ("My previous answer has no table").
  Now only the reply RIGHT BEFORE counts as "the previous answer", and without a table in it
  the request is a normal sheet edit. SHEET_EDIT_PROMPT allows made-up values when the user
  asks for them and tells the model to use the closest row for a misspelt name.
- "open the excel file and assign arav mehta marks as 96": router -> files, and the file agent's
  model refused ("I cannot open or modify Excel files") instead of NOT_A_FILE_TASK. Code fix in
  `routing.upgrade_route`: files -> document when `is_document_content_request` (a document
  noun + content words such as assign/marks/row/column/title/fill/make; not when the message has
  move/rename/copy/organize/folder; "delete X" only when it is "from the sheet/pdf" or names
  rows/sections). This also fixes the router's known "Make an Excel sheet" -> files miss.
- "open the folder named downloads" went to the file agent: `named_target` reads "folder named
  X" / "directory called X" / "file named X". A bare name right after an open that didn't work
  ("Downloads" after "I can't find ...") is opened (`OpenAgent._follow_up`; only then, so a bare
  word in normal conversation still goes to the router).

### Spelling tolerance (`app/tools/fuzzy.py`)

- The user's request: misspellings must not break things. The model copes with misspelt
  ordinary words; what failed was a misspelt NAME reaching code that looks it up exactly
  ("open downloadds folder" -> "I can't find downloadds"). So where code finds nothing, it asks
  `best_match` for the ONE clearly closest existing name, uses it, and the reply or approval says
  "I took 'x' to mean 'y'." Stdlib `difflib` (SequenceMatcher, with real_quick_ratio/quick_ratio
  prefilters: 20,000 names in about 0.1 s). No package: a dictionary spell checker doesn't know
  names like gd.pdf, Aarav or gen_ai.
- Rules in `best_match`: case and separators (space _ - .) ignored; at least 4 characters; cutoff
  0.8 by default; NO guess when two names are about equally close (within 0.05) or when names
  differ only in a number (report1 / report2).
- Used in: the opener (folders, files, apps: "firefx"), `FileTools.fix_path` (every misspelt
  folder part of a path, top-down, incl. a misspelt allowed folder such as "Downlods"; parts that
  match nothing stay as new folders) for listings, searches, duplicates, organize, move
  destinations and move_matching; `_locate_source` -> `closest_file` for move/rename/trash sources;
  `plan_create_folders` corrects only the parent (`keep_last`: a new folder keeps its name);
  `DocumentAgent._correct_spelling` for document names (generated_documents/ first, then all
  allowed folders); spreadsheet columns (`sheet_edits._column`, cutoff 0.75); clock places
  (cutoff 0.88, 5+ letters: "hyderbad", "londn" yes; "Atlantis" -> research as before, it is
  0.875 to "Atlantic").
- Changes still go through approval, which shows the real path, so a wrong guess can be declined.

## Directory layout (grows stage by stage)

```
app/
  config.py            settings via pydantic-settings (.env)
  main.py              entry point (CLI first, API later)
  graph/               state.py, nodes.py, routing.py, workflow.py
  agents/              supervisor and specialist subgraphs
  tools/               file, document, sheet_edits, web, clock, opener (pure Python, validated)
  security/            permissions.py, approvals.py, audit.py
  memory/              checkpointer.py, memory_store.py
  voice/               speech_to_text.py, text_to_speech.py, voice_interface.py
  api/                 web UI (Stage 8): server.py, turns.py, static/ (index.html, app.js, style.css)
  web.py               starts the web UI: python -m app.web
benchmarks/            model benchmark (stdlib only)
tests/                 pytest; uses fake models, so no Ollama needed
data/  logs/  benchmarks/results/   ← runtime data, git-ignored
~/assistant_workspace/{.trash,generated_documents}/   ← assistant's own folder
```

Only create files when the current stage needs them.

## Development stages

Work one stage at a time. **Don't start a stage until the previous one is validated.**

| # | Stage | Status |
|---|---|---|
| 1 | Environment inspection | done |
| 2 | Ollama and model benchmark | done |
| 3 | LangGraph core: state, supervisor, SQLite memory, CLI | done (router eval 22/23) |
| 4 | File tools and security layer (permissions, approvals, audit) | done (file agent eval 12/12) |
| 5 | Documents: read/write PDF, DOCX, MD, TXT, XLSX | done (document eval 11/11, 8/9) |
| 6 | SearXNG (Docker) and research subgraph | done (research eval live 3/3, fixed 2/3; multi-step and document updates checked on the laptop) |
| 7 | Voice: faster-whisper and Piper, push-to-talk, then VAD | built (push-to-talk, live answers, auto-stop and hands-free); laptop check next |
| 8 | FastAPI web UI: chat, approvals, history, logs | done (laptop, real model: research + PDF + folder create/move with approvals; 3 faults fixed 15 Dec) |
| 9 | Docker Compose: app and SearXNG; Ollama stays on the host | built (image built and run in the cloud session); laptop check next |
| + | Additions: time+weather, progress notes, Excel edits, open tool, spelling tolerance | built (Dec 2026, 403 tests); laptop run 16 Dec found 6 faults, fixed; laptop recheck next |
| 10 | Evaluate OpenShell/NemoClaw sandboxing | |

## Working conventions

- **Environment:** a Python 3.12 venv in `.venv/`. Install with `pip install -r requirements.txt`.
  Later-stage dependencies are commented out in `requirements.txt` until that stage begins.
  Explain every new package: what it does, why we need it, and confirm it runs locally.
- **Tests:** `pytest`. Unit tests must not need Ollama or the internet (use fake or stub
  models). Mark real-model tests with `@pytest.mark.ollama`.
- **Code style:** type hints, small functions, `logging` (not `print`) in app code, and
  explicit error handling with clear messages for the user.
- **Config:** everything tunable (model name, paths, allowed roots, timeouts) lives in
  `app/config.py` / `.env`. Commit `.env.example`, never `.env`.
- **Commands for the user:** give small, sequential steps with a plain-English explanation.
  The user runs everything on their laptop; this repo is often edited from a cloud session,
  so the user runs `git pull` to get changes.
- **Approval required** before anything destructive or security-sensitive, both in the
  app's behaviour and when proposing changes to the user's system.
- **Git:** work happens on feature branches; `main` is updated only after a stage is validated.
