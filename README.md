# Local AI Personal Assistant

A fully local, voice-enabled personal assistant built with **LangGraph** and **Ollama**.
No cloud LLMs and no paid APIs. Target hardware: 16 GB RAM, RTX 3050 with 4 GB VRAM, Ubuntu 24.04.

## Status

| Stage | Description | Status |
|---|---|---|
| 1 | Environment inspection | ✅ done |
| 2 | Ollama install and model benchmark | 🔄 in progress |
| 3 | LangGraph core (supervisor, memory) | ⏳ |
| 4 | File tools and security layer | ⏳ |
| 5 | Document read/write (PDF, DOCX, MD, XLSX) | ⏳ |
| 6 | SearXNG web research | ⏳ |
| 7 | Voice (faster-whisper and Piper) | ⏳ |
| 8 | Web UI (FastAPI) | ⏳ |
| 9 | Docker Compose | ⏳ |
| 10 | OpenShell / NemoClaw sandboxing | ⏳ |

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
