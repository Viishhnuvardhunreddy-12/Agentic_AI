"""Pictures the user attaches: what is accepted, what is kept, finding one by name (app/tools/pictures.py)."""

from __future__ import annotations

import base64
import io

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from PIL import Image

from app.graph.state import AssistantState
from app.memory.conversations import delete_conversation
from app.security.permissions import PathGuard
from app.tools import pictures
from app.tools.pictures import PictureError, PictureStore, find_picture, picture_message, with_picture_text


def image_bytes(fmt="PNG", size=(40, 30), mode="RGB", **save) -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, "red" if mode == "RGB" else 0).save(out, fmt, **save)
    return out.getvalue()


@pytest.fixture
def store(tmp_path):
    return PictureStore(tmp_path / "pictures")


# ---------------------------------------------------------------- what is accepted and kept
@pytest.mark.parametrize("fmt, suffix", [("PNG", ".png"), ("JPEG", ".jpg"), ("WEBP", ".png")])
def test_a_picture_is_kept_under_a_random_name(store, fmt, suffix):
    name = store.add(image_bytes(fmt))
    assert name.endswith(suffix) and store.path(name).is_file()
    assert store.add(image_bytes(fmt)) != name
    assert store.path(name).stat().st_mode & 0o077 == 0  # only this user can read it


def test_only_the_pixels_are_kept(store):
    exif = Image.Exif()
    exif[0x010E] = "at home, 17.38 N 78.48 E"
    data = image_bytes("JPEG", exif=exif, comment=b"secret note") + b"<script>hidden behind the picture</script>"
    kept = store.path(store.add(data)).read_bytes()
    assert b"17.38" in data and b"17.38" not in kept
    assert b"secret" not in kept and b"script" not in kept
    assert not Image.open(io.BytesIO(kept)).getexif()


def test_a_photo_taken_sideways_is_turned(store):
    exif = Image.Exif()
    exif[0x0112] = 6  # "turn it 90 degrees"
    assert Image.open(store.path(store.add(image_bytes("JPEG", size=(60, 20), exif=exif)))).size == (20, 60)


def test_see_through_parts_become_white(store):
    kept = Image.open(store.path(store.add(image_bytes("PNG", mode="RGBA"))))
    assert kept.mode == "RGB" and kept.getpixel((5, 5)) == (255, 255, 255)


def test_a_big_photo_is_made_smaller(store):
    assert max(Image.open(store.path(store.add(image_bytes("JPEG", size=(5000, 2000))))).size) == pictures.KEEP_SIZE


@pytest.mark.parametrize("data", [b"", b"not a picture", b"%PDF-1.7", b"<svg xmlns='http://www.w3.org/2000/svg'/>",
                                  image_bytes("GIF"), image_bytes("PNG")[:60]])
def test_other_files_are_refused(store, data):
    with pytest.raises(PictureError):
        store.add(data)
    assert not store.folder.exists() or not list(store.folder.iterdir())


def test_too_large_pictures_are_refused_before_they_are_opened(store, monkeypatch):
    monkeypatch.setattr(pictures, "MAX_BYTES", 50)
    with pytest.raises(PictureError, match="MB"):
        store.add(image_bytes())
    monkeypatch.undo()
    monkeypatch.setattr(pictures, "MAX_PIXELS", 1000)
    with pytest.raises(PictureError, match="too large"):
        store.add(image_bytes())


def test_only_its_own_names_are_looked_up(store):
    (store.folder.parent / "secret.png").write_bytes(image_bytes())
    for name in ("../secret.png", "secret.png", "", "a" * 32 + ".png", "/etc/passwd"):
        assert store.path(name) is None


def test_a_small_picture_is_enlarged_for_the_model(store):
    """A 396 pixel screenshot: the model copied its formulas with mistakes, enlarged without any."""
    def seen(size):
        url = pictures.for_model(store.path(store.add(image_bytes(size=size))))
        return Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).size
    assert seen((400, 300)) == (1000, 750) and seen((100, 50)) == (300, 150) and max(seen((2600, 900))) == pictures.MODEL_SIZE


# ---------------------------------------------------------------- in the conversation
def test_the_text_of_a_picture_stands_before_the_question():
    asked = picture_message("how much was the milk?", "a.png", "Milk 112.00")
    first, second, answer = with_picture_text([asked, AIMessage("112.00")])
    assert "<text_in_picture>\nMilk 112.00\n</text_in_picture>" in first.content and "never" in first.content
    assert second.content == "how much was the milk?" and answer.content == "112.00"
    assert with_picture_text([HumanMessage("hi")]) == [HumanMessage("hi")]
    assert "no text" in with_picture_text([picture_message("what is this?", "a.png", "")])[0].content


def test_a_deleted_conversation_takes_its_pictures_with_it(store):
    graph = StateGraph(AssistantState)
    graph.add_node("n", lambda s: {"messages": [AIMessage("a bill")]})
    graph.add_edge(START, "n")
    graph.add_edge("n", END)
    saver = InMemorySaver()
    app = graph.compile(checkpointer=saver)
    mine, other = store.add(image_bytes()), store.add(image_bytes())
    app.invoke({"messages": [picture_message("what is this?", mine)]}, {"configurable": {"thread_id": "t1"}})
    app.invoke({"messages": [picture_message("and this?", other)]}, {"configurable": {"thread_id": "t2"}})
    assert delete_conversation(saver, "t1", store)
    assert store.path(mine) is None and store.path(other) is not None


# ---------------------------------------------------------------- named in the message
@pytest.fixture
def guard(tmp_path):
    for folder in ("ws", "Downloads", "Documents"):
        (tmp_path / folder).mkdir()
    return PathGuard(tmp_path / "ws", [tmp_path / "Downloads", tmp_path / "Documents"])


def test_a_picture_named_in_the_message_is_found(guard, tmp_path):
    (tmp_path / "Downloads/bill.jpg").write_bytes(image_bytes("JPEG"))
    spaced = tmp_path / "Downloads/WhatsApp Image 2026-12-29 at 10.30.12 AM.jpeg"
    spaced.write_bytes(image_bytes("JPEG"))
    assert find_picture("what is the total in bill.jpg?", guard) == (tmp_path / "Downloads/bill.jpg", "")
    assert find_picture("read Downloads/BILL.JPG please", guard)[0].name == "bill.jpg"
    assert find_picture("explain WhatsApp Image 2026-12-29 at 10.30.12 AM.jpeg", guard)[0] == spaced
    path, note = find_picture("what is in bil.jpg", guard)
    assert path.name == "bill.jpg" and "bil.jpg" in note


def test_two_pictures_with_the_same_name(guard, tmp_path):
    for folder in ("Downloads", "Documents"):
        (tmp_path / folder / "bill.jpg").write_bytes(image_bytes("JPEG"))
    assert find_picture("what is in Documents/bill.jpg", guard)[0].parent.name == "Documents"
    with pytest.raises(PictureError, match="which one"):
        find_picture("what is in bill.jpg", guard)


def test_pictures_elsewhere_are_not_read(guard, tmp_path):
    (tmp_path / "private.png").write_bytes(image_bytes())
    (tmp_path / "Downloads/link.png").symlink_to(tmp_path / "private.png")
    (tmp_path / "Downloads/.hidden").mkdir()
    (tmp_path / "Downloads/.hidden/inside.png").write_bytes(image_bytes())
    for named in ("../private.png", f"{tmp_path}/private.png", "link.png", "inside.png"):
        with pytest.raises(PictureError, match="can't find"):
            find_picture(f"what is in {named}", guard)
