# The assistant's web UI in a container (Stage 9).  Build and run with deploy/compose.yaml.
#
# - Ubuntu 24.04 with its Python 3.12: the same OS and Python as the laptop.
# - Voice packages are left out: the microphone and speakers stay with the terminal chat on the
#   laptop (python -m app.main --voice).
# - Ollama is NOT in here: it stays on the laptop (the GPU), reached at 127.0.0.1:11434.
# - Runs as your own user id (set in deploy/.env), so files it creates in your folders are yours.
ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    XDG_CACHE_HOME=/tmp/cache \
    PATH=/opt/venv/bin:$PATH

# Fonts for PDFs, the same as on the laptop: DejaVu (English, accents) and Noto (Noto Sans
# Devanagari for Hindi, Noto Sans Telugu; fonts-noto-core, about 42 MB). Tesseract reads the text in
# pictures (English, Hindi, Telugu)
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv fonts-dejavu-core fonts-noto-core ca-certificates \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-tel \
 && rm -rf /var/lib/apt/lists/* \
 && python3 -m venv /opt/venv

WORKDIR /app
COPY requirements.txt .
RUN grep -v -E '^(faster-whisper|piper-tts|sounddevice|pytest)' requirements.txt > /tmp/requirements-web.txt \
 && pip install -r /tmp/requirements-web.txt \
 && rm /tmp/requirements-web.txt

COPY pyproject.toml .
COPY app ./app

# a user with no rights anywhere; compose replaces it with your own user id
USER 65534:65534
CMD ["python", "-m", "app.web"]
