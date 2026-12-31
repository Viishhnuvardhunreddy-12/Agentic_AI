# Command Reference: Local AI Personal Assistant

Every command used to run, check and maintain the assistant, with a short explanation.
The assistant does web research, documents (PDF, Word, Excel, Markdown, text) and voice. It
does not move, rename, delete, open or organize files and folders (since 16 Dec 2026).
Run them in a terminal on the laptop. Unless a section says otherwise, start in the project
folder with the virtual environment active (section 1).

## Contents

1. [Every time you start](#1-every-time-you-start)
2. [Ollama (the local model server)](#2-ollama-the-local-model-server)
3. [Running the assistant](#3-running-the-assistant)
4. [Commands inside the chat](#4-commands-inside-the-chat)
5. [Things you can ask (examples)](#5-things-you-can-ask-examples)
6. [Web search (SearXNG in Docker)](#6-web-search-searxng-in-docker)
7. [Voice](#7-voice)
8. [Previous conversations (memory)](#8-previous-conversations-memory)
9. [Logs: what the assistant did](#9-logs-what-the-assistant-did)
10. [Files the assistant made, and the trash](#10-files-the-assistant-made-and-the-trash)
11. [Tests and evaluations](#11-tests-and-evaluations)
12. [Checking the laptop's resources](#12-checking-the-laptops-resources)
13. [Getting updates (git)](#13-getting-updates-git)
14. [Settings (.env)](#14-settings-env)
15. [Quick troubleshooting](#15-quick-troubleshooting)
16. [Docker: web page and SearXNG together (Stage 9)](#16-docker-web-page-and-searxng-together-stage-9)

---

## 1. Every time you start

| Command | What it does |
|---|---|
| `cd ~/Agentic_AI` | Go to the project folder. All other commands are run from here. |
| `source .venv/bin/activate` | Turn on the project's Python environment. The prompt then starts with `(.venv)`. |
| `deactivate` | Turn the Python environment off again (when you're done). |
| `pip install -r requirements.txt` | Install or update the Python packages. Needed after a `git pull` that changed `requirements.txt`. |

## 2. Ollama (the local model server)

| Command | What it does |
|---|---|
| `systemctl status ollama` | Shows whether the Ollama service is running. Press `q` to leave. |
| `sudo systemctl restart ollama` | Restarts Ollama, e.g. after changing its settings or if it stops answering. |
| `ollama list` | Lists the models downloaded on this laptop and their sizes. |
| `ollama ps` | Shows the model loaded right now, how much memory it uses and the GPU/CPU split. |
| `ollama pull qwen3:4b-instruct-2507-q4_K_M` | Downloads the assistant's default model (only needed once). |
| `ollama stop qwen3:4b-instruct-2507-q4_K_M` | Unloads the model from memory now (it otherwise stays loaded for 30 minutes after the last question, `ASSISTANT_KEEP_ALIVE`), e.g. to free the GPU for something else. |
| `curl -s http://127.0.0.1:11434/api/tags` | Asks Ollama directly which models it has; a quick "is it alive?" check. |
| `ollama pull gemma4:e2b-it-qat` | One-time, optional: downloads the second model, used for Telugu and for pictures (4.3 GB). Not `gemma4:e2b`: that is 7.2 GB. |
| `sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-tel` | One-time: the small program that reads the text in pictures (English, Hindi, Telugu; about 5 MB). |
| `ollama rm gemma4:e2b-it-qat` | Removes it again and frees the disk space. |
| `journalctl -u ollama -n 50 --no-pager` | Shows Ollama's last 50 log lines, useful when a model fails to load. |

## 3. Running the assistant

| Command | What it does |
|---|---|
| `python -m app.main` | Starts the chat and continues your most recent conversation. |
| `python -m app.main --new` | Starts a brand-new conversation. |
| `python -m app.main --thread work` | Uses (or creates) a conversation named `work`. Good for keeping topics apart. |
| `python -m app.main --debug` | Also shows which agent handled each message (route and reason), and saves details such as the web text a research answer was based on in `logs/assistant.log`. After each answer it prints how long each step took, e.g. `[time: supervisor 0.9 s, chat 3.1 s; total 4.2 s]`. |
| `python -m app.main --voice` | Starts with voice on: press Enter on an empty line to speak. |
| `python -m app.main --thread work --debug --voice` | Options can be combined. |
| `Ctrl+C` (at the `you>` prompt) | Leaves the chat. The conversation is saved. |
| `python -m app.web` | Starts the web page instead of the terminal chat (Stage 8). It prints a link like `http://127.0.0.1:8765/?token=...`; open it in your browser on this laptop. The page has chat, Approve/Decline buttons for document changes, your earlier conversations by day, a **Documents** view (open or download what it made) and an **Activity** view (what it did, in plain words, and the app log). While it works you see each step, and Stop also ends it between steps. An email or letter shows its open details highlighted: type them in, then press Copy. `Ctrl+K` finds a conversation. **Save as PDF** and **Save as Word** below a long answer make the file for you. Light, dark or like the laptop: the switch at the bottom left. `Ctrl+C` in the terminal stops the server. |
| `python -m app.web --open` | Same, and opens the link in your browser for you. |
| `python -m app.web --port 8800` | Uses another port if 8765 is taken. |

## 4. Commands inside the chat

Type these at the `you>` prompt.

| Command | What it does |
|---|---|
| `/help` | Lists these commands. |
| `/new` | Starts a new conversation without leaving the app. Typing `clear`, `/clear`, `new chat` or `start over` does the same (also in the web page); the old conversation stays saved. |
| `/threads` | Lists saved conversations, newest first, with a number, title and date; the current one is marked with `*`. |
| `/open 2` | Goes back to conversation number 2 of the `/threads` list. Its name works too: `/open chat-1a2b3c4d`. |
| `/delete` | Deletes the conversation you are in, after you confirm with `y`. `/delete 2` deletes number 2 of the `/threads` list. Typing `delete this chat` does the same (also in the web page). It can't be undone; documents made in it are kept. |
| `/memory` | Shows what you asked the assistant to remember. |
| `/folders` | Shows where new documents are saved (pdfs, docs, spreadsheets, mds, texts) and the folders it may read documents from. |
| `/audit` | Shows the last 10 document and research events. |
| `/voice` | Turns voice on: Enter on an empty line starts recording; it stops by itself when you pause for a second (Enter also stops it). |
| `/handsfree` | After each answer it listens again by itself, no Enter needed. Press Enter to type instead. It pauses after 30 seconds without speech, or with Ctrl+C. `/handsfree off` turns it off. Approvals are still typed. |
| `/voice off` | Back to typing only. |
| `/lang` | Shows the speech language. `/lang auto` detects it; `/lang en`, `/lang te`, `/lang hi` fix it. |
| `/quit` | Leaves the chat (same as `/exit`). The conversation is saved. |
| `y` / `n` | Answer to an approval question (changing a document the assistant made). Only `y` or `n` count. |
| `Ctrl+C` (while it speaks) | Stops the spoken reply; the text stays on screen. |
| `Ctrl+C` (while recording) | Cancels the recording; nothing is sent. |
| `Ctrl+C` (while it is answering) | Stops that answer, and the model stops writing too (the graphics card is free again); the chat stays open (type `/quit` to leave). A chat answer appears, and is spoken, sentence by sentence while it is written. |
| (lines starting with `  ...`) | Progress notes while research or a document is worked on: "Searching the web for: ...", "Reading 4 pages: ...", "Writing the PDF document". Each reply appears as soon as its step is done. |

## 5. Things you can ask (examples)

| Example message | What happens |
|---|---|
| `What can you do?` | A normal chat answer from the local model. |
| `Summarize Downloads/report.pdf` / `Summarise report.pdf` | Reads the file and answers. A name without a folder is looked up in the documents folders, then in Downloads and Documents. Instructions hidden in the file are ignored. |
| `Write an email to my manager for 3 days of leave` / `email likho` / `leave application likh do` | Writes the whole text in the chat, ready to copy, with [placeholders] for details it can't know. No file is made: a file only when you ask for one ("...as a PDF", "save it in Word"). It can't send emails. |
| `hindi me likho` / `write it in Telugu` (after that) | The same text again in Hindi or Telugu. Right after a document was saved, it changes that document instead (after you approve). |
| `Remember that my name is Vishnu and my manager is Ravi` | Saves both facts for every later conversation; emails, letters and documents then use them. "Keep my name as ...", "save my name as ..." and "note down my ..." work too. Saying it again with a new value replaces the old one. Passwords, PINs and card numbers are refused. |
| `What is my name?` / `Change my manager to Kumar` | Answers from the saved facts, or asks you for the missing one and keeps your answer. A change replaces a fact that is already saved. |
| `Remember that` | Saves what you said in your message just before. The assistant tells you to say this when it hasn't saved something. |
| `What do you remember about me?` / `Forget my manager` / `Forget everything about me` | Lists the saved facts, removes one, or removes all (after you approve). |
| `What did we discuss about Nipah virus?` / `What did we talk about yesterday?` | Finds the old conversations, with the date and the start of the answer. In the terminal type the `/open ...` line it shows; the web page has a button. |
| `Write a one-page trip plan as a Word document` | Creates a new DOCX in `generated_documents/docs/`. |
| `Make an Excel sheet with 50 rows of dummy names and cities` | Creates an XLSX in `generated_documents/spreadsheets/` (made-up data only when you ask for dummy data). |
| `Put that into a PDF` | Saves the assistant's previous answer as a new PDF in `generated_documents/pdfs/`. |
| `Write a letter in Hindi to Rahul as a PDF` | A Hindi PDF in `generated_documents/pdfs/`, letters joined correctly (Noto fonts). Word files work too. Hindi is usable but worth checking before you send it. |
| `Write a letter to my friend in Telugu` / `translate it to Telugu` | Written by the second model, Gemma 4 (it takes a few seconds to load; the page says so). Without that model the default one tries, and the reply says how to install it. |
| `emi for 5 lakh loan at 9% for 3 years` / `1250 split by 3` / `2499 with 30% off` | Calculated exactly by the app; the answer shows the formula and the numbers. |
| `java code for bubble sort` / `now the same in c` / `make it faster` | Programs in any language, written in the chat. "The same" means the last program, whatever was discussed before it. |
| `fix this code: ...` / paste an error message | Says what is wrong and gives the corrected code. |
| Attach a picture: `give me the c code to draw this` | The same in C, C++, Java or for the browser (HTML). The program writes the drawing into `graph.svg`, which opens in the browser. Then `now in python` gives the other version. |
| Attach a picture: `give me the python code to draw this` | Writes a program that draws the graph in the picture. Also `write the HTML for this login page`. Then, for example, `make the lines thicker`. The assistant never runs the program; you do. |
| `Put this in a document and a PDF` / `save it as Word and PDF` | Saves the answer above word for word, once in each format you name. |
| `Translate this to English and save it as a PDF` | Writes the new text and saves it. |
| `Solve 2x^2 - 7x + 3 = 0 step by step` / `Explain Ohm's law` | A structured answer: numbered steps, typeset formulas and a box with the result. **Copy** puts formatted text on the clipboard, for example for Word. |
| `What is the difference between TCP and UDP?` | A table and one sentence on when to use which. |
| `How much did the milk cost?` with a picture (web page: **Picture** button, paste or drop) | Reads the text in the picture, looks at it and answers. Open "Text I read in the picture" below the answer to compare. More questions about it work without attaching it again. |
| `What is the total in Downloads/bill.jpg?` | The same for a picture in Downloads or Documents, also in the terminal. |
| `Make an Excel sheet from this bill` / `Save this as a Word document` (with a picture) | Makes the file from the text in the picture. Please check the numbers. |
| `Explain this` / `Solve this` (with a picture of a maths page) | One model copies the formulas, the other explains them step by step (a switch between the two takes a few seconds). Open "Text I read in the picture" to check the formulas. |
| `Extract the text from this picture` | Shows the text exactly as it was read, without a model. |
| `Move report.pdf to Downloads` / `Open my Downloads folder` / `Organize Downloads` | One short fixed reply: "I don't manage files or folders...", with where the documents are. Nothing is touched. |
| `Convert 74 Fahrenheit to Celsius` / `Give me the above temperature in Celsius` / `What is 15% of 240?` | Answered by the local model without a web search (since 17 Dec 2026; code decides, so it starts at once). Sums, unit conversions and questions about an earlier answer never search; "the above temperature" uses the number from the earlier answer. Say "search" or "look up" if you want the web. Money conversions still search, because exchange rates change. |
| `What is the time right now?` / `What's the date today?` | Answered instantly from the laptop clock (also in Hindi and Telugu). |
| `What time is it in Tokyo?` | Uses the time-zone database (offline, exact); unknown places are searched on the web. |
| `What is the time in Africa?` / `in USA?` | One short sentence with the main time zones (up to 4) and the date. |
| `What's the time and weather in Hyderabad?` | The time comes instantly from the laptop clock; then only the weather is searched on the web (also "हैदराबाद में समय और मौसम क्या है"). Without a city it asks for one. |
| `What is the latest LTS release of Ubuntu?` | Searches the web and answers with numbered sources. The web is searched only when the answer needs it (news, weather, prices, latest versions...) or when you ask for a search. |
| `Search ...` / `Look up ...` / `Google ...` / `Check online ...` | Always searches the web, even for a simple question. |
| `Find the latest Google AI model and put it in a PDF` | Researches, then saves the cited answer as a PDF (two replies). |
| `Research Nipah virus, put it in a PDF and save it in /reports` | Same; the PDF is saved in `generated_documents/pdfs/`, and the reply says it doesn't save into other folders. |
| `Add this to the above created PDF` | Updates that PDF after you approve; the old version goes to the trash. |
| `Change the title of that PDF to ...` | The model edits the document; you see the changes and approve. |
| `Put this in a new PDF` | Always makes a new file, even if one exists. |
| `Add a row to marks.xlsx: Anu, 70` | Spreadsheet edit: the approval lists every change ("Add row: Anu \| 70"); the old version goes to the trash. |
| `Change Ravi's marks to 90 in marks.xlsx` / `Delete Sita from the spreadsheet` | Changes or deletes rows after you approve. Formulas, formatting and other sheets stay. |
| `Add a column Grade to marks.xlsx` / `Rename the column Phone to Mobile` | Column changes, after you approve. |
| `Add these rows to the spreadsheet` | Adds the rows of a table from the previous answer (no model call). |
| `Add Anu to Downloads/marks.xlsx` | A spreadsheet the assistant didn't make is never changed: the edit is saved as `marks_edited.xlsx` in `generated_documents/spreadsheets/`. |
| `Open the excel file and assign Aarav marks as 96` | Changes that cell in the last spreadsheet, after you approve (a misspelt name like "arav" is matched to the closest row). |
| `You haven't entered marks, please fill them in between 50 and 100` | Fills the empty Marks column with made-up values, after you approve. |
| `What is in studnet_marks.xlsx?` | A misspelt document name is matched to the one clearly closest document; the reply says "I took 'studnet_marks.xlsx' to mean 'student_marks.xlsx'". |

## 6. Web search (SearXNG in Docker)

Run these from `~/Agentic_AI/deploy/searxng`. Docker needs `sudo` on this laptop.

| Command | What it does |
|---|---|
| `cd ~/Agentic_AI/deploy/searxng` | Go to the SearXNG folder. |
| `printf 'SEARXNG_SECRET=%s\n' "$(openssl rand -hex 32)" > .env && chmod 600 .env` | One-time setup: creates the private secret key file (git-ignored). |
| `sudo docker compose up -d` | Starts SearXNG in the background. It restarts by itself after a reboot. |
| `sudo docker compose ps` | Shows whether it's running (`Up`) and on `127.0.0.1:8888`. |
| `sudo docker compose logs --tail 50` | Shows SearXNG's last 50 log lines. |
| `sudo docker compose restart` | Restarts SearXNG, e.g. after changing `config/settings.yml`. |
| `sudo docker compose up -d` (again) | After a change to `docker-compose.yml`: recreates the container with the new setup. |
| `sudo docker compose down` | Stops SearXNG. Web research then fails with a clear message. |
| `sudo docker compose pull && sudo docker compose up -d` | Updates SearXNG to the newest image and restarts it. |
| `curl -s 'http://127.0.0.1:8888/search?q=ubuntu&format=json' \| head -c 300` | Test search without the assistant; prints the start of the JSON results. |
| `python -m benchmarks.search_check` | Waits for SearXNG to start (it needs a few seconds after `up -d`), lists the web engines switched on, runs a test search ("Nipah virus"; give another query in quotes) and names engines that didn't answer and why. |
| `ss -tlnp \| grep 8888` | Confirms SearXNG listens on `127.0.0.1` only (not reachable from other devices). |

## 7. Voice

| Command | What it does |
|---|---|
| `sudo apt install libportaudio2` | One-time: the system audio library Python needs for the microphone and speakers. |
| `python -m app.voice.download --list` | Lists the Piper voices available for English, Telugu and Hindi (to choose others, set `ASSISTANT_VOICE_TTS_VOICES` in `.env`). |
| `python -m app.voice.download` | One-time: downloads the speech models (small, and large-v3-turbo for Telugu/Hindi) and the voices into `data/voice_models/`. Already downloaded files are skipped. |
| `python -m app.voice.download --whisper medium` | Downloads another Whisper size (more accurate, slower, more memory). `large-v3-turbo` is the strongest for Telugu/Hindi (about 1.6 GB). |
| `python -m benchmarks.voice_check` | Tests mic, recognition and voices outside the chat, set up like the app (small detects the language; Telugu/Hindi written by turbo). Shows speed, memory and which model wrote the text. |
| `python -m benchmarks.voice_check --speak-only` | Only plays the sample sentence in each language. |
| `python -m benchmarks.voice_check --lang te` | Tests with the language fixed to Telugu (`en`, `hi` also work). |
| `python -m benchmarks.voice_check --model medium` | Tests a different Whisper size (download it first). |
| `python -m benchmarks.voice_check --model large-v3-turbo --lang te --skip-voices` | Tests the bigger "turbo" model on Telugu, without playing the sample voices. |
| `arecord -l` / `aplay -l` | Lists microphones / speakers the system sees. |
| `arecord -d 3 -f cd /tmp/mic_test.wav && aplay /tmp/mic_test.wav` | Records 3 seconds and plays it back: a quick microphone test. |
| `wpctl status` | Shows PipeWire's audio devices and which mic and speaker are the defaults. |

## 8. Previous conversations and saved facts (memory)

Conversations are saved in `data/checkpoints.sqlite`, and the facts you asked it to remember in
`data/memory.sqlite`. Both are on the laptop only, and neither is encrypted.

| Command | What it does |
|---|---|
| `/threads`, `/open 2`, `/delete 2` (in the chat) | List, open and delete saved conversations (section 4). |
| Web page | Point at a conversation in the list and press **Delete**; it asks first. |
| `python -m app.main --thread <name>` | Opens that conversation; its earlier messages are printed when it starts. |
| `python -c "from app.config import get_settings; from app.memory.checkpointer import list_threads; print(list_threads(get_settings().checkpoint_db))"` | Lists saved conversations without starting the chat. |
| `ls -lh data/` | Shows the databases and their size. |
| `cp data/checkpoints.sqlite ~/checkpoints-backup.sqlite` | Makes a backup copy of all conversations (close the assistant first). A conversation you delete later stays in this copy. |
| `cp data/memory.sqlite ~/memory-backup.sqlite` | Makes a backup copy of the saved facts. |

## 9. Logs: what the assistant did

| Command | What it does |
|---|---|
| `tail -n 50 logs/assistant.log` | The app's last 50 log lines: errors, model calls, timings. |
| `tail -f logs/assistant.log` | Follows the log live while you chat in another terminal (`Ctrl+C` to stop). |
| `grep -i error logs/assistant.log \| tail -n 20` | Only the recent errors. |
| `grep "model call" logs/assistant.log \| tail -n 10` | The last 10 model calls: load time, prompt and answer length in tokens, tokens per second, and `stopped: length` when an answer hit its length cap. Use it when an answer is slow. |
| `tail -n 20 logs/audit.jsonl` | The audit log: every document, research and voice operation, one per line. |
| `tail -n 5 logs/audit.jsonl \| python -m json.tool --json-lines` | The same, pretty-printed and easier to read. |
| `grep '"event": "approved"' logs/audit.jsonl \| tail -n 10` | Only the operations you approved (`rejected`, `denied`, `doc_replaced`, `research_search` work the same way). |
| `grep injection_removed logs/audit.jsonl` | Times when text aimed at an AI was removed from a file or web page. |
| `grep -E "memory_\|chat_deleted" logs/audit.jsonl \| tail -n 10` | When a fact was saved or forgotten and when a conversation was deleted. The log never contains the fact itself. |
| `grep doc_written logs/audit.jsonl \| tail -n 10` | The last documents the assistant wrote, with their folder. |

## 10. Files the assistant made, and the trash

| Command | What it does |
|---|---|
| `ls ~/assistant_workspace/generated_documents/` | Shows the type folders: `pdfs`, `docs`, `spreadsheets`, `mds`, `texts`. |
| `ls -lt ~/assistant_workspace/generated_documents/pdfs/` | Lists the PDFs the assistant created, newest first (same for the other folders). |
| `xdg-open ~/assistant_workspace/generated_documents/` | Opens the documents folder in the file manager (you open files yourself; the assistant doesn't). |
| `xdg-open ~/assistant_workspace/generated_documents/pdfs/"<name>.pdf"` | Opens one document. |
| `fc-list \| grep -i -E "devanagari\|telugu"` | Checks the fonts for Hindi and Telugu PDFs: lines with `NotoSansDevanagari` and `NotoSansTelugu` mean they are installed. |
| `sudo apt install fonts-noto-core` | One-time, only if the check above prints nothing: installs those fonts (Ubuntu Desktop usually has them already). |
| `python -m app.sort_documents` | One-time: moves documents made before 16 Dec 2026 (loose in `generated_documents/`) into their type folders. It lists them first and asks `y`/`n`; nothing is overwritten. |
| `ls -lt ~/assistant_workspace/.trash/` | Lists replaced document versions (names start with the date and time). |
| `mv ~/assistant_workspace/.trash/<file> ~/Downloads/` | Restores a file from the trash by hand. |

## 11. Tests and evaluations

Unit tests use fake models: no Ollama or internet needed. Evaluations use the real model.

| Command | What it does |
|---|---|
| `pytest` | Runs all unit tests; the last line shows how many passed (one dot per passed test above it). Don't add `-q`: the project already sets it, and a second `-q` hides that last line. |
| `pytest tests/test_voice.py` | Runs one test file only. |
| `pytest tests/test_web.py tests/test_web_format.py` | Checks the web page: security, documents, and how replies are shown. An `s` (skipped) in the second file means Node isn't installed; the app doesn't need it. |
| `pytest tests/test_pdf_indic.py` | Checks Hindi and Telugu documents: the right fonts, joined letters, every word reads back. An `s` (skipped) means the Noto fonts are missing. |
| `pytest tests/test_memory_requests.py tests/test_memory_store.py tests/test_memory_agent.py tests/test_conversations.py` | Checks the memory: what counts as "remember ...", that facts never reach a web search, and that a deleted conversation is really gone from the file. |
| `pytest tests/test_app_lines.py tests/test_letters.py tests/test_loops.py` | Checks that the model can't make up a "Saved ..." line, that letters saved as files look like letters, and that a text that repeats itself is stopped. |
| `python -m benchmarks.real_world` | Sends 299 real requests in 12 situations (after a graph picture, a bill, an email, a saved PDF ...) through the supervisor and lists the ones that go to the wrong part. A few minutes; add a situation, e.g. `bill`, for only that one. |
| `python -m benchmarks.router_eval` | Checks that the router sends 31 sample messages to the right agent (chat, research, document, multi_step; conversions and simple questions must NOT be searched, an email without a file is chat), and 22 messages that code decides (file requests get the fixed reply, "look up ..." is searched, conversions and "email likho" go to chat, "remember ..." goes to the memory). |
| `python -m benchmarks.document_agent_eval` | Checks document reading and writing, incl. hidden-instruction files. |
| `python -m benchmarks.doc_parse_probe` | Shows the raw JSON the model writes for document requests (diagnosis). |
| `python -m benchmarks.research_eval` | Checks research on fixed pages (with planted attacks) and live questions. |
| `python -m benchmarks.telugu_check` | Checks the Telugu model: three sample texts to read, its speed, how much of it fits on the graphics card and what switching models costs. |
| `python -m benchmarks.picture_check` | Checks questions about pictures: what the text reader finds, five answers with their times (the last one explains a page of maths), how much of the model fits on the graphics card. With your own: `python -m benchmarks.picture_check ~/Downloads/bill.jpg "what is the total?"` |
| `python -m benchmarks.voice_check` | Checks the microphone, recognition speed and voices. |
| `python3 benchmarks/model_benchmark.py qwen3:4b-instruct-2507-q4_K_M` | Compares models for tool use and speed; run before switching models. |

## 12. Checking the laptop's resources

| Command | What it does |
|---|---|
| `free -h` | Free memory (RAM) and swap. Watch the `available` column. |
| `nvidia-smi` | GPU memory use and which programs use the GPU (Ollama should be listed). |
| `ollama ps` | The loaded model and its GPU/CPU split. |
| `df -h ~` | Free disk space. |
| `htop` | Live CPU and memory per program (`q` to quit; install with `sudo apt install htop`). |

## 13. Getting updates (git)

| Command | What it does |
|---|---|
| `git pull` | Downloads the latest changes made in the cloud session. |
| `git status` | Shows the branch and whether you changed any files. |
| `git log --oneline -10` | The last 10 changes, one line each. |
| `git branch --show-current` | Shows the current branch (work happens on `claude/pensive-brahmagupta-lf8jlo`). |

## 14. Settings (.env)

Settings live in `~/Agentic_AI/.env` (private, never committed). `.env.example` lists them all.

| Command | What it does |
|---|---|
| `cp .env.example .env` | Creates your settings file from the example (only if you don't have one yet). |
| `nano .env` | Edits settings, e.g. `ASSISTANT_MODEL`, `ASSISTANT_EXTRA_ROOTS` (folders it may read documents from; `[]` = only its own folder), voice names. Old settings such as `ASSISTANT_OPEN_APPS` are ignored and can be deleted. Save: `Ctrl+O`, Enter; exit: `Ctrl+X`. |
| `grep ASSISTANT_ .env` | Shows the settings you have changed. |
| `python -c "from app.config import get_settings; print(get_settings().model_dump())"` | Prints every setting as the app sees it (useful to check a change took effect). |

## 15. Quick troubleshooting

| Problem | Command to check | Usual fix |
|---|---|---|
| "Is Ollama running?" | `systemctl status ollama` | `sudo systemctl restart ollama` |
| `git pull`: "unable to unlink old 'deploy/searxng/config/settings.yml': Permission denied" | `ls -l deploy/searxng/config` | `sudo chown -R "$USER:$USER" deploy/searxng/config`, then `git stash`, `git pull`, `git stash drop` |
| "Web search isn't reachable" | `cd deploy/searxng && sudo docker compose ps` | `sudo docker compose up -d` |
| "found nothing … didn't respond (duckduckgo: CAPTCHA …)" | `python -m benchmarks.search_check` | Wait a while (engines pause after a CAPTCHA), or `sudo docker compose restart` after a settings change. |
| Very slow answers | `ollama ps`, `free -h` | Close Chrome tabs; check the model is mostly on the GPU. |
| apt ends with "Errors were encountered while processing: linux-modules-nvidia-580-7.0.0-NN-generic" ("objtool: not found", "module.lds: No such file") | `dpkg -l | grep linux-modules-nvidia` (`iF` = setup failed) | `sudo apt install linux-headers-7.0.0-NN-generic` (the NN from the error). The NVIDIA package links its driver with two files from that kernel's headers but doesn't ask apt for them. Fixed this way on the laptop, 17 Dec 2026. |
| "The audio library is missing" | `dpkg -l libportaudio2` | `sudo apt install libportaudio2` |
| "Model isn't downloaded yet" (voice) | `ls data/voice_models/` | `python -m app.voice.download` |
| "I didn't hear anything" | `python -m benchmarks.voice_check` | Check the peak level; raise the mic volume in Settings, Sound. |
| An older version of a document | `ls -lt ~/assistant_workspace/.trash/` | Move it back with `mv`. |
| The reply says the text reader isn't installed, or numbers in a picture can't be checked | `tesseract --list-langs` (should list `eng`, `hin`, `tel`) | `sudo apt install tesseract-ocr tesseract-ocr-hin tesseract-ocr-tel` |
| Answers about a picture are wrong or parts are left out | Open "Text I read in the picture" below the answer | Take the photo again: straight from above, sharp, good light, the text filling the picture. Handwriting isn't read well. |
| Hindi or Telugu in a PDF shows as empty boxes (the reply also says so) | `fc-list \| grep -i -E "devanagari\|telugu"` | `sudo apt install fonts-noto-core`, then ask for the PDF again. |
| Hindi letters in a PDF don't join (broken conjuncts, ि after the letter) | `pip show uharfbuzz` | `pip install -r requirements.txt`, then ask for the PDF again. |
| "I can't find report.pdf" | `ls ~/assistant_workspace/generated_documents/*/` | Check the name, or give the folder: `Downloads/report.pdf`. |
| Something else failed | `tail -n 50 logs/assistant.log` | Send the error lines to Claude. |
| "I can't write .../logs/assistant.log" | `ls -l data logs` | `sudo chown -R "$USER:$USER" data logs` |
| "I don't manage files or folders" | (none) | Expected since 16 Dec 2026: move, rename, open or delete files yourself in the file manager. |
| "changed after I made the plan" (spreadsheet) | (none) | The file was edited while the approval waited; ask again. |
| "I took 'x' to mean 'y'" but y is wrong | (none) | Decline the approval and write the name exactly; two equally close names are never guessed, the assistant asks instead. |

## 16. Docker: web page and SearXNG together (Stage 9)

Optional: instead of `python -m app.web` you can run the web page in Docker, together with SearXNG. Ollama stays
on the laptop (it needs the GPU). Voice stays in the terminal chat (`python -m app.main --voice`), because the
container has no microphone or speakers. The container runs as your own user, sees only `assistant_workspace`,
`Downloads` and `Documents` from your home folder (the last two read-only), and its own files are read-only.

| Command | What it does |
|---|---|
| `sudo docker compose -f deploy/searxng/docker-compose.yml down` | One-time: stops the SearXNG you started on its own (Stage 6). It is part of the new stack now; two copies would clash. |
| `printf 'HOST_HOME=%s\nHOST_UID=%s\nHOST_GID=%s\n' "$HOME" "$(id -u)" "$(id -g)" > deploy/.env` | One-time: writes your home folder and user id into `deploy/.env` (git-ignored), so the container runs as you. Run it WITHOUT sudo, so it writes your own details. |
| `cat deploy/.env` | Check it: your home folder (e.g. `/home/viishhnu`) and your id (usually 1000). |
| `sudo docker compose -f deploy/compose.yaml up -d --build` | Builds the app image (the first time downloads Ubuntu and the Python packages, about 450 MB) and starts the web page and SearXNG. They start again after a reboot. |
| `sudo docker compose -f deploy/compose.yaml logs assistant \| grep token` | Shows the link to open (a new one after every restart). |
| `sudo docker compose -f deploy/compose.yaml ps` | Shows whether both containers are running. |
| `sudo docker compose -f deploy/compose.yaml logs --tail 30 assistant` | The app's last messages, e.g. why it stopped. |
| `sudo docker compose -f deploy/compose.yaml down` | Stops both. Conversations, logs and files stay on the laptop. |
| `sudo docker compose -f deploy/compose.yaml up -d --build` (after `git pull`) | Rebuilds with the new code. |

If the app container keeps restarting, Ollama is usually not running yet (`systemctl status ollama`) or a folder
is missing: `mkdir -p ~/assistant_workspace ~/Downloads ~/Documents`.
