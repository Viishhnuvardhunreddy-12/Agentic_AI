"""The chat model must not promise to remember something that nobody saved (laptop, 29 Dec 2026)."""

from __future__ import annotations

import pytest

from app.memory.promises import promises_to_remember


@pytest.mark.parametrize("sentence", [
    "I’ll keep your name as **Viishhnu** and your manager/VP’s name as **Sujeeth** in any future communications.",
    "I'll remember that.", "I will remember your name.", "I've saved your name.", "I have noted that down.",
    "I'll make sure to remember this for next time.", "Your name has been saved.", "Noted, I'll use Viishhnu from now on.",
    "I'll use this in future emails.", "I'll keep that in mind for future conversations.",
    "मैं आपका नाम याद रखूँगा।", "Main aapka naam yaad rakhunga.",
])
def test_promises(sentence):
    assert promises_to_remember(sentence)


@pytest.mark.parametrize("sentence", [
    "Got it!", "Nice to meet you, Viishhnu!", "I'll keep it short.", "I can't remember things between chats.",
    "I don't know your name.", "To save a fact, say remember that.", "I will write the email now.",
    "Remember to save your work.", "You said your name is Viishhnu.", "I'm ready to help!",
    "The file will be saved in the pdfs folder.", "I haven't saved this.",
])
def test_not_promises(sentence):
    assert not promises_to_remember(sentence)
