"""PathGuard: the assistant can only reach allowed folders."""

from __future__ import annotations

import os

import pytest

from app.security.permissions import PathGuard, PermissionDenied


@pytest.fixture
def env(tmp_path):
    home = tmp_path / "home"
    ws, dl = home / "assistant_workspace", home / "Downloads"
    for d in (ws, dl, home / ".ssh", home / "Private"):
        d.mkdir(parents=True)
    (home / ".ssh" / "id_rsa").write_text("secret")
    (home / "Private" / "diary.txt").write_text("secret")
    return home, PathGuard(ws, [dl])


def test_relative_paths_go_to_workspace(env):
    home, g = env
    assert g.resolve("projects/demo") == home / "assistant_workspace" / "projects" / "demo"


@pytest.mark.parametrize("raw", ["Downloads/a.pdf", "downloads/a.pdf", str("{home}/Downloads/a.pdf")])
def test_root_names_map_to_roots(env, raw):
    home, g = env
    assert g.resolve(raw.format(home=home)) == home / "Downloads" / "a.pdf"


@pytest.mark.parametrize("raw", [
    "../Private/diary.txt",            # parent traversal
    "Downloads/../../Private",         # traversal via a root
    "{home}/Private/diary.txt",        # absolute, not allowed
    "/etc/passwd",
    "{home}/.ssh/id_rsa",
])
def test_escapes_are_blocked(env, raw):
    home, g = env
    with pytest.raises(PermissionDenied):
        g.resolve(raw.format(home=home))


def test_hidden_paths_inside_roots_are_blocked(env):
    home, g = env
    with pytest.raises(PermissionDenied, match="hidden"):
        g.resolve(".trash/x")
    with pytest.raises(PermissionDenied, match="hidden"):
        g.resolve("Downloads/.config/x")


def test_symlink_escape_is_blocked(env):
    home, g = env
    link = home / "Downloads" / "sneaky"
    os.symlink(home / "Private", link)
    with pytest.raises(PermissionDenied, match="outside"):
        g.resolve("Downloads/sneaky/diary.txt")


def test_whole_home_cannot_be_a_root(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(ValueError):
        PathGuard(tmp_path / "ws", [tmp_path])
    with pytest.raises(ValueError):
        PathGuard(tmp_path / "ws", ["/"])


def test_must_exist(env):
    _, g = env
    with pytest.raises(PermissionDenied, match="does not exist"):
        g.resolve("Downloads/missing.pdf", must_exist=True)


def test_empty_path_rejected(env):
    _, g = env
    with pytest.raises(PermissionDenied):
        g.resolve("  ")


@pytest.mark.parametrize("raw, where", [
    # seen on the laptop: the user writes folder names with a slash
    ("/Downloads", "Downloads"),
    ("/Downloads/a.pdf", "Downloads/a.pdf"),
    ("/assistant_workspace/gen_ai", "assistant_workspace/gen_ai"),
    ("/gen_ai", "assistant_workspace/gen_ai"),
])
def test_slash_folder_names_mean_the_folder(env, raw, where):
    home, g = env
    assert g.resolve(raw) == home / where


@pytest.mark.parametrize("raw", ["/etc/passwd", "/tmp/x", "/usr", "/.ssh/id_rsa", "/../etc/passwd",
                                 "/Downloads/../../Private/diary.txt"])
def test_real_system_paths_are_still_refused(env, raw):
    _, g = env
    with pytest.raises(PermissionDenied):
        g.resolve(raw)
