"""Stage 9: the Docker files keep the security rules (no Docker needed to run these checks).

Checked for real in the cloud session: the image builds, the web UI runs in it as the user's id,
a PDF it writes belongs to the user and embeds DejaVu, paths outside the roots are refused, only
the three allowed folders are visible, the root filesystem is read-only, SearXNG answers.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text())
APP = COMPOSE["services"]["assistant"]


def test_the_app_runs_as_the_user_with_no_privileges():
    assert APP["user"].startswith("${HOST_UID") and "HOST_GID" in APP["user"]
    assert APP["read_only"] is True and APP["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in APP["security_opt"]
    assert "cap_add" not in APP and "privileged" not in APP
    assert APP["mem_limit"] and APP["pids_limit"]


def test_only_the_allowed_folders_are_mounted():
    targets = {v["target"] for v in APP["volumes"]}
    assert targets == {"/app/.env", "/app/data", "/app/logs", "${HOST_HOME}/assistant_workspace",
                       "${HOST_HOME}/Downloads", "${HOST_HOME}/Documents"}
    for v in APP["volumes"]:
        assert v["type"] == "bind" and v["bind"]["create_host_path"] is False  # no root-owned folders
    read_only = {v["target"] for v in APP["volumes"] if v.get("read_only")}
    # documents are only READ from Downloads and Documents (documents-only, Dec 2026)
    assert read_only == {"/app/.env", "${HOST_HOME}/Downloads", "${HOST_HOME}/Documents"}
    assert "/var/run/docker.sock" not in str(APP["volumes"])


def test_ollama_stays_on_the_laptop_and_the_ui_on_loopback():
    assert APP["network_mode"] == "host"  # reaches Ollama on 127.0.0.1 without opening Ollama up
    assert "ports" not in APP
    web = (ROOT / "app" / "web.py").read_text()
    assert 'host="127.0.0.1"' in web
    assert "ollama" not in str(COMPOSE["services"]).lower().replace("ollama on", "")
    assert COMPOSE["include"] == ["searxng/docker-compose.yml"]


def test_the_image_has_no_secrets_and_no_root_default():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "USER 65534:65534" in dockerfile and "ubuntu:24.04" in dockerfile
    assert "faster-whisper|piper-tts|sounddevice" in dockerfile  # voice stays on the laptop
    ignored = (ROOT / ".dockerignore").read_text().split()
    for item in (".env", "**/.env", ".git", ".venv", "data", "logs"):
        assert item in ignored


def test_deploy_env_is_git_ignored_and_has_an_example():
    import subprocess

    example = (ROOT / "deploy" / ".env.example").read_text()
    assert "HOST_HOME=" in example and "HOST_UID=" in example
    out = subprocess.run(["git", "check-ignore", "deploy/.env"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0


def test_the_image_can_write_hindi_and_telugu_pdfs():
    """Noto fonts (Devanagari, Telugu) and HarfBuzz shaping, as on the laptop."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "fonts-dejavu-core" in dockerfile and "fonts-noto-core" in dockerfile
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    assert any(line.startswith("uharfbuzz~=") for line in requirements)  # not left out of the image


def test_the_image_can_read_text_in_pictures():
    from app.tools.ocr import INSTALL
    dockerfile = (ROOT / "Dockerfile").read_text()
    packages = INSTALL.removeprefix("sudo apt install ").split()
    assert len(packages) == 3 and all(p in dockerfile for p in packages)
