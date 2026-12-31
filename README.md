# Local AI Personal Assistant

A fully local, voice-enabled personal assistant built with **LangGraph** and **Ollama**.
No cloud LLMs and no paid APIs. Target hardware: 16 GB RAM, RTX 3050 with 4 GB VRAM, Ubuntu 24.04.

It does three things: **web research** (with sources), **documents** (PDF, Word, Excel,
Markdown, text) and **voice**. Every new document is saved in its type folder:

```
~/assistant_workspace/generated_documents/
├── pdfs/           research reports, notes as PDF
├── docs/           Word documents
├── spreadsheets/   Excel sheets
├── mds/            Markdown
└── texts/          plain text
```

It does not move, rename, delete, open or organize files and folders (since 16 Dec 2026): it
says so in one sentence instead.

## Status

| Stage | Description | Status |
|---|---|---|
| 1 | Environment inspection | ✅ done |
| 2 | Ollama install and model benchmark | ✅ done: `qwen3:4b-instruct-2507-q4_K_M` |
| 3 | LangGraph core (supervisor, memory) | ✅ done: router 22/23 on laptop |
| 4 | File tools and security layer | ✅ done; file agent removed 16 Dec 2026 (security layer kept) |
| 5 | Document read/write (PDF, DOCX, MD, TXT, XLSX) | ✅ done (document eval 11/11 and 8/9) |
| 6 | SearXNG web research | ✅ done |
| 7 | Voice (faster-whisper and Piper) | 🧪 built (push-to-talk, auto-stop, hands-free); laptop check next |
| 8 | Web UI (FastAPI) | ✅ done (laptop, real model) |
| 9 | Docker Compose | 🧪 built; laptop check next |
| + | Time and weather together, progress notes, Excel edits | 🧪 built (Dec 2026); laptop check next |
| + | Documents-only: type folders, no file/folder management | 🧪 built (16 Dec 2026); laptop check next |
| + | Web search only when needed (conversions and simple questions are not searched) | 🧪 built (17 Dec 2026); laptop check next |
| + | Writing in the chat: emails and letters written in full (also from Hinglish), files only when asked, "clear" | ✅ built (17 Dec 2026); laptop: an email written in the chat |
| + | Hindi and Telugu in PDFs and Word files (Noto fonts, letters joined correctly) | ✅ built (17 Dec 2026); laptop: Hindi PDF readable |
| + | Memory: facts you ask it to remember, search in old chats, delete a chat | 🧪 built (29 Dec 2026); laptop check next |
| + | Web page "Marigold": emails with fill-in blanks, documents, live steps, coloured code, light and dark | 🧪 built (31 Dec 2026); laptop check next |
| + | Telugu by a second local model (Gemma 4 E2B) | ✅ done: laptop 3/3, about 40 tokens/s, 95% on the graphics card |
| + | Structured answers: steps, tables, typeset formulas | 🧪 built (30 Dec 2026); laptop check next |
| + | Questions about pictures (Tesseract reads the text, Gemma 4 looks) | ✅ built (29 Dec 2026); laptop check 4/4, about 1 s per answer |
| 10 | OpenShell / NemoClaw sandboxing | ⏳ |

## Documentation

- [`docs/APPLICATION_FLOW.md`](docs/APPLICATION_FLOW.md): how the app works, step by step, with diagrams (also as [PDF](docs/APPLICATION_FLOW.pdf))
- [`docs/COMMANDS.md`](docs/COMMANDS.md): every command (running, web search, voice, memory, logs, tests), one line each (also as [PDF](docs/COMMANDS.pdf))
- [`CLAUDE.md`](CLAUDE.md): project rules and decisions

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sudo apt install fonts-noto-core   # Hindi/Telugu in PDFs (Ubuntu Desktop usually has it)
sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-tel   # reads the text in pictures
cp .env.example .env            # optional: change model, context size...
pytest                          # unit tests (no Ollama needed)
python -m app.main --debug      # chat in the terminal; --debug shows routing
```

Chat commands: `/new`, `/threads`, `/open 2`, `/delete`, `/memory`, `/folders`, `/audit`, `/help`, `/quit`.
Conversations are saved in `data/checkpoints.sqlite` and resume automatically (`--thread NAME` picks one).

It remembers what you ask it to remember, in every conversation: "remember that my manager is Ravi",
"what do you remember about me?", "forget my manager". Emails, letters and documents then use it. The
facts are in `data/memory.sqlite` on the laptop only and are never put into a web search. "What did we
discuss about X?" finds an old conversation. On the web page, point at a conversation to delete it.

To check the real router against Ollama (plus, by code: the fixed reply for file requests, plain
search requests, and conversions that must not be searched):

```bash
python -m benchmarks.router_eval
```

To check the real document agent (reads and writes in a throwaway sandbox; the files it
writes are copied to `benchmarks/results/document_eval/` so you can open them):

```bash
python -m benchmarks.document_agent_eval
```

New documents are saved in `~/assistant_workspace/generated_documents/<type folder>/`. An
existing file is never replaced: a clash gets ` (1)` added to the name. Documents made before
the type folders existed still work; to sort them in once (it asks y/n first):

```bash
python -m app.sort_documents
```

## Web page (Stage 8)

```bash
python -m app.web --open
```

The same assistant in your browser, on this laptop only: chat, your conversations by day, the
documents it made (open or download them), approvals and an activity list. An email comes as a letter
with the open details highlighted: fill them in and press Copy. The page's fonts are
[Anek](https://github.com/EkType/Anek) and, for code, [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono)
(both SIL Open Font License), included in the project.

## Telugu (optional second model)

The default model writes good English and usable Hindi, but not Telugu. A second local model, Gemma 4
E2B (Apache-2.0), is used only when you ask for Telugu:

```bash
ollama pull gemma4:e2b-it-qat            # 4.3 GB, once
python -m benchmarks.telugu_check        # three sample texts, speed, memory
```

Without it everything else works as before. `ASSISTANT_TELUGU_MODEL=` in `.env` switches it off.

## How answers look

A simple question gets one or two sentences. Longer answers are structured: headings, numbered steps, lists, tables, code
with its own Copy button, typeset formulas and a box with the result. Formulas are drawn by KaTeX (MIT licence), whose
files are part of this project (`app/api/static/katex/`), so nothing is loaded from the internet. The terminal, PDF and
Word show formulas as signs such as λ² and √.

## Pictures

Attach, paste or drop a photo or a screenshot on the web page and ask about it, or name one in Downloads or
Documents ("what is the total in Downloads/bill.jpg?"). Tesseract, a small program from Ubuntu's packages, reads
the letters and numbers; Gemma 4 (the model above) looks at the picture and answers. Code leaves out every
sentence with a number that isn't in the text, and the page shows the text so you can compare. "Make an
Excel sheet from this bill" works too. Everything stays on the laptop: pictures are kept in `data/pictures/` without the
place and date a photo carries, and are deleted with their conversation. Handwriting is not read well.

## Web search (SearXNG, Stage 6)

SearXNG runs in Docker and is reachable only from this laptop at `http://127.0.0.1:8888`.
Its secret key lives in `deploy/searxng/.env`, which is git-ignored. One-time setup:

```bash
cd deploy/searxng
printf 'SEARXNG_SECRET=%s\n' "$(openssl rand -hex 32)" > .env && chmod 600 .env
sudo docker compose up -d
```

Stop it with `sudo docker compose down` (in `deploy/searxng`).

Ask research questions in the chat ("What is the latest LTS release of Ubuntu?"): the assistant
searches, reads the top pages and answers with numbered sources. One message can also research
and save: "Find the latest Ubuntu LTS release and put it in a PDF" answers with sources, then
saves that answer (sources included) in `generated_documents/pdfs/`. To change a document later, say so:
"add this to the PDF" or "change the title of report.docx". The assistant shows what will
change and asks for approval; the old version goes to the trash. Asking for a "new PDF"
always makes a new file. To check it on the real model:

```bash
python -m benchmarks.research_eval
```

## Voice (Stage 7)

Speak instead of typing (English, Telugu, Hindi). Everything runs on the CPU; the models are
downloaded once into `data/voice_models/`:

```bash
sudo apt install libportaudio2
pip install -r requirements.txt
python -m app.voice.download
python -m benchmarks.voice_check
python -m app.main --voice
```

In the chat: press Enter on an empty line to talk, Enter again to stop. `/lang te` fixes the
language, `/voice off` goes back to typing, Ctrl+C stops the speech. Approvals are always typed.

## Stage 2 results (RTX 3050 4 GB, 16 GB RAM)

| Model | Tool pick | Tool+args | Router | tok/s | Latency | Output tokens/call | GPU% |
|---|---|---|---|---|---|---|---|
| `qwen3:4b` (thinking build) | 100% | 100% | 100% | 35.2 | 11.6 s | 398 | 86% |
| **`qwen3:4b-instruct-2507-q4_K_M`** | **100%** | **100%** | **100%** | **34.7** | **1.0 s** | **29** | 86% |

**Chosen default:** `qwen3:4b-instruct-2507-q4_K_M`. It is equally accurate and about 11× faster per call,
because the `qwen3:4b` tag reasons internally even with `think: false`.

## Stage 2: model benchmark

The benchmark needs Ollama running locally and uses only the Python standard library.

```bash
ollama pull qwen3:4b
python3 benchmarks/model_benchmark.py qwen3:4b
```

To compare several models (pull each one first):

```bash
python3 benchmarks/model_benchmark.py qwen3:4b qwen3:8b llama3.2:3b
```

For each model, the benchmark reports:

- **tool pick:** how often it chose the right tool
- **tool+args:** how often it chose the right tool with correct arguments
- **router:** accuracy of the structured-JSON intent classification
- **tok/s:** generation speed in tokens per second
- **GPU%:** how much of the model sits in VRAM rather than system RAM

Full results are saved to `benchmarks/results/`.
