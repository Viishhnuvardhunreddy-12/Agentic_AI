"""What a message asks of the memory: save, list, forget, search old chats (pure code, no model)."""

from __future__ import annotations

import pytest

from app.memory.memory_requests import Fact, is_secret, parse_facts, parse_memory_request


def ask(text: str):
    return parse_memory_request(text)


# ---------------------------------------------------------------- remember ...
@pytest.mark.parametrize("text, facts", [
    ("remember that my name is Vishnu", [("name", "Vishnu")]),
    ("Remember my manager is Ravi.", [("manager", "Ravi")]),
    ("please remember that my name is Vishnu and my manager is Ravi",
     [("name", "Vishnu"), ("manager", "Ravi")]),
    ("remember: my name is Vishnu, my manager is Ravi Kumar and my company is Zentree Labs",
     [("name", "Vishnu"), ("manager", "Ravi Kumar"), ("company", "Zentree Labs")]),
    ("can you remember my manager's name is Ravi", [("manager", "Ravi")]),
    ("remember that my name's Vishnu", [("name", "Vishnu")]),
    ("remember my favourite colour is blue", [("favourite colour", "blue")]),
    ("keep in mind that my working hours are 9 to 6", [("working hours", "9 to 6")]),
    ("don't forget that my sister's birthday is 5 May", [("sister's birthday", "5 May")]),
    ("remember that my dog is called Bruno", [("dog", "Bruno")]),
    ("remember this: I prefer short emails", [("", "I prefer short emails")]),
    ("remember that I live in Hyderabad and I work at Zentree",
     [("", "I live in Hyderabad"), ("", "I work at Zentree")]),   # each can be forgotten on its own
    ("remember that my name is Vishnu and I live in Hyderabad",
     [("name", "Vishnu"), ("", "I live in Hyderabad")]),
    ("remember that Ravi is on leave on Fridays", [("", "Ravi is on leave on Fridays")]),
    ("my name is Vishnu, remember that", [("name", "Vishnu")]),
    ("my manager is Ravi, please remember it.", [("manager", "Ravi")]),
    ("note that my manager is Ravi", [("manager", "Ravi")]),
    ("save my name as Vishnu", [("name", "Vishnu")]),
    ("remember my email is v@x.com and phone number is 9876543210",
     [("email", "v@x.com"), ("phone number", "9876543210")]),
    ("remember my skills are Python, SQL and Excel", [("skills", "Python, SQL and Excel")]),
    ("remember my birthday 5 May", [("", "my birthday 5 May")]),
    ("remember my name is Vishnu and use it in all my emails",
     [("name", "Vishnu"), ("", "use it in all my emails")]),
    # "on leave" is not who the manager is: keep the sentence, don't replace manager = Ravi
    ("remember that my manager is on leave this week", [("", "my manager is on leave this week")]),
    ("remember to always write my emails in English", [("", "always write my emails in English")]),
    ("remember to call me Vishnu", [("", "call me Vishnu")]),
    # Hindi and Telugu typed in English letters, and Hindi script
    ("yaad rakhna ki mera naam Vishnu hai", [("name", "Vishnu")]),
    ("yaad rakho mera naam Vishnu hai aur mera manager Ravi hai", [("name", "Vishnu"), ("manager", "Ravi")]),
    ("mere manager ka naam Ravi hai yaad rakhna", [("manager", "Ravi")]),
    ("याद रखना कि मेरा नाम विष्णु है", [("name", "विष्णु")]),
    ("gurtu pettuko na peru Vishnu", [("name", "Vishnu")]),
])
def test_remember(text, facts):
    got = ask(text)
    assert got is not None and got.action == "save"
    assert [(f.label, f.value) for f in got.facts] == facts


@pytest.mark.parametrize("text", ["remember that", "please remember this", "remember it", "yaad rakhna",
                                  "remember my name", "mera naam yaad rakhna"])
def test_remember_that_means_the_message_before(text):
    assert ask(text).action == "save_previous"


@pytest.mark.parametrize("text", [
    "do you remember my name?",                     # a question, answered by the chat model
    "I can't remember the capital of France",
    "what does 'remember' mean",
    "write a poem about remembering my mother",
    "make a note about solar panels",
    "note that down in a PDF",
    "my name is Vishnu",                              # said, but not asked to be remembered
    "remember the Titans movie review",
    "don't forget to add the sources",                # about the task at hand
    "remember to put a table in the PDF",
])
def test_not_a_save(text):
    assert ask(text) is None


@pytest.mark.parametrize("text", ["remember to call Ravi tomorrow at 5", "remind me to buy milk",
                                  "remind me about the meeting at 5"])
def test_reminders_are_not_saved_as_facts(text):
    assert ask(text).action == "reminder"


@pytest.mark.parametrize("text, secret", [
    ("my password is hunter2", True), ("my ATM pin is 1234", True), ("my OTP is 998877", True),
    ("my credit card number is 4111 1111 1111 1111", True), ("my api key is abc", True),
    ("my wifi password is x", True), ("my bank PIN number is 9", True),
    ("my pin code is 500081", False),                 # an Indian postal code
    ("my name is Vishnu", False), ("I prefer pinned tabs", False), ("my token of love is a ring", False),
])
def test_secrets_are_recognised(text, secret):
    assert is_secret(text) is secret


def test_a_statement_without_remember_can_be_read_as_facts():
    assert parse_facts("Hi, my name is Vishnu and my manager is Ravi") == [
        Fact("name", "Vishnu"), Fact("manager", "Ravi")]
    assert parse_facts("I am a data engineer") == [Fact("", "I am a data engineer")]
    assert parse_facts("what is the weather in Delhi") == []
    assert parse_facts("ok thanks") == []


# ---------------------------------------------------------------- what do you remember / forget
@pytest.mark.parametrize("text", [
    "what do you remember about me?", "what do you know about me", "What have you saved about me?",
    "show my saved facts", "list everything you remember about me", "what do you remember",
    "tell me what you remember about me", "show me what you remember",
    "tumhe mere bare me kya yaad hai", "mere baare mein kya yaad hai",
])
def test_list(text):
    assert ask(text).action == "list"


@pytest.mark.parametrize("text, what", [
    ("forget my manager's name", "manager"), ("forget my name", "name"),
    ("please forget my favourite colour.", "favourite colour"),
    ("forget that my manager is Ravi", "manager"),
    ("forget that I prefer short emails", "I prefer short emails"),
    ("stop remembering my address", "address"), ("mera naam bhool jao", "name"),
])
def test_forget_one(text, what):
    got = ask(text)
    assert got.action == "forget" and got.text == what


@pytest.mark.parametrize("text", ["forget everything about me", "forget everything you know about me",
                                  "forget all my facts", "forget everything", "clear your memory",
                                  "delete everything you remember about me", "sab bhool jao"])
def test_forget_all(text):
    assert ask(text).action == "forget_all"


@pytest.mark.parametrize("text", ["forget it", "forget that", "forget about it", "forget that, write an email instead",
                                  "I forgot my password, what now?", "how do I forget someone",
                                  "don't forget the title in the PDF",
                                  "forget my last message", "forget my previous question"])
def test_not_a_forget(text):
    got = ask(text)
    assert got is None or got.action not in ("forget", "forget_all")


# ---------------------------------------------------------------- old chats
@pytest.mark.parametrize("text, topic, when", [
    ("what did we discuss about Nipah virus?", "Nipah virus", ""),
    ("what did we talk about yesterday", "", "yesterday"),
    ("what did we discuss about gradient descent last week?", "gradient descent", "last week"),
    ("search my old chats for the leave email", "leave email", ""),
    ("search my chats about solar panels", "solar panels", ""),
    ("find the chat where we talked about vector databases", "vector databases", ""),
    ("find our conversation about Tirumala", "Tirumala", ""),
    ("which chat was about the CEO of NVIDIA", "CEO of NVIDIA", ""),
    ("when did we talk about transformers?", "transformers", ""),
    ("did we ever discuss pandas?", "pandas", ""),
    ("have we talked about Nipah before?", "Nipah", ""),
    ("do you remember what we discussed about Nipah virus?", "Nipah virus", ""),
    ("do you remember our chat about dogs", "dogs", ""),
    ("what did you tell me about SearXNG last time", "SearXNG", ""),
    ("remember when we talked about Nipah?", "Nipah", ""),
    ("remember that conversation about Nipah", "Nipah", ""),
    ("remind me what we discussed about Nipah", "Nipah", ""),
    ("humne Nipah ke bare me kya baat ki thi", "Nipah", ""),
    ("show my chats from last week", "", "last week"),
    ("show my old chats", "", ""),
    ("show me yesterday's chats", "", "yesterday"),
    ("search my chat history for nipah", "nipah", ""),
    ("search old chats for nipah", "nipah", ""),
    ("can you find what we discussed about nipah", "nipah", ""),
    ("what were we talking about yesterday", "", "yesterday"),
    ("what did i ask you yesterday", "", "yesterday"),
])
def test_search_old_chats(text, topic, when):
    got = ask(text)
    assert got is not None and got.action == "search"
    assert (got.text, got.when) == (topic, when)


@pytest.mark.parametrize("text", [
    "search for Nipah virus", "what is Nipah virus", "discuss the pros and cons of electric cars",
    "what did the CEO of NVIDIA say yesterday", "write an email about what we discussed with the client",
    "find a chat app for Linux", "what is a chat template in Ollama", "search the web for chat apps",
    "what did we discuss", "what did I ask you",       # this conversation: the chat model has it
    "what did you say", "summarise our conversation", "make a PDF of what we discussed",
])
def test_not_a_chat_search(text):
    assert ask(text) is None


@pytest.mark.parametrize("text", ["delete the chat about Nipah", "delete my old chats", "delete all my chats",
                                  "remove the conversation about dogs"])
def test_delete_a_chat_is_explained_not_done_by_the_model(text):
    assert ask(text).action == "delete_chat"


@pytest.mark.parametrize("text", ["save my essay as a PDF", "save my notes as notes.docx",
                                  "save that my way in a file"])
def test_saving_a_document_is_not_saving_a_fact(text):
    assert ask(text) is None


@pytest.mark.parametrize("text,action", [
    ("/memory", "list"),                # the terminal's commands, typed on the web page
    ("/delete 2", "delete_chat"),       # explained by code: the model must not claim it did it
    ("delete my last chat", "delete_chat"),
])
def test_commands_typed_on_the_web_page_are_answered_by_code(text, action):
    assert parse_memory_request(text).action == action


# ---------------------------------------------------------------- laptop, 29 Dec 2026
LAPTOP = "please keep my name as viishhnu and my manager/vice president name is sujeeth"


def _saved(text):
    request = parse_memory_request(text)
    return {f.label: f.value for f in request.facts} if request and request.action == "save" else request


def test_the_laptop_message_saves_both_names():
    """It went to the chat model, which said "I'll keep your name" and saved nothing."""
    assert _saved(LAPTOP) == {"name": "Viishhnu", "manager": "Sujeeth", "vice president": "Sujeeth"}


@pytest.mark.parametrize("text,expected", [
    ("keep my name as viishhnu", {"name": "Viishhnu"}),
    ("keep my manager name as sujeeth", {"manager": "Sujeeth"}),
    ("remember my name as viishhnu and my manager name is sujeeth", {"name": "Viishhnu", "manager": "Sujeeth"}),
    ("save my name viishhnu and manager name sujeeth", {"name": "Viishhnu", "manager": "Sujeeth"}),
    ("note down my name is viishhnu", {"name": "Viishhnu"}),
    ("Can you keep my name as Viishhnu for all future emails?", {"name": "Viishhnu"}),
    ("keep my name as viishhnu from now on", {"name": "Viishhnu"}),
    ("from now on my name is viishhnu", {"name": "Viishhnu"}),
    ("add my name as viishhnu to your memory", {"name": "Viishhnu"}),
    ("mera naam viishhnu yaad rakho", {"name": "Viishhnu"}),
    ("mera naam viishhnu hai yaad rakhna", {"name": "Viishhnu"}),
    ("remember my name viishhnu", {"name": "Viishhnu"}),
    ("keep my email as viishhnu@example.com", {"email": "viishhnu@example.com"}),
    ("my manager/vice president name is sujeeth, remember that",
     {"manager": "Sujeeth", "vice president": "Sujeeth"}),
])
def test_other_ways_to_say_keep_this(text, expected):
    assert _saved(text) == expected


@pytest.mark.parametrize("text", [
    "keep it short", "keep my email short", "keep my name out of the email", "keep my name private",
    "keep my name as the title", "keep my name as viishhnu in the email", "save my essay as essay.pdf",
    "write an email and keep my name as viishhnu", "add my name to the letter",
    "put my name at the end", "use my name in the email", "keep my notes as a pdf", "my name is viishhnu",
    "keep my meeting as planned", "set my name as the heading", "what is my name",
])
def test_these_are_not_a_request_to_remember(text):
    assert parse_memory_request(text) is None


@pytest.mark.parametrize("text", ["change my manager to sujeeth", "update my manager name to sujeeth",
                                  "set my manager as sujeeth", "add my manager name as sujeeth"])
def test_a_change_is_an_update_of_something_saved(text):
    request = parse_memory_request(text)
    assert request.action == "update" and request.facts[0].label == "manager"


@pytest.mark.parametrize("text", ["remember my name", "remember my manager name", "remember my name please"])
def test_a_name_without_the_name_still_points_back(text):
    assert parse_memory_request(text).action == "save_previous"


def test_facts_the_user_only_mentions():
    from app.memory.memory_requests import only_facts, stated_facts

    assert [f.label for f in stated_facts("my name is viishhnu, write a poem about it")] == ["name"]
    assert only_facts("My name is viishhnu and my manager is sujeeth.") and only_facts("call me viishhnu")
    for text in ("my name is viishhnu, what does it mean?", "write an email", "my head hurts",
                 "call me tomorrow", "hello", "my code is broken", "my internet is slow", "my head is hurting"):
        assert not only_facts(text), text
    assert only_facts("my wife name is priya")


@pytest.mark.parametrize("text", [
    "mera naam kya hai", "mera manager kaun hai", "मेरा नाम क्या है", "meri company kya hai", "na peru enti",
    "నా పేరు ఏమిటి", "my name is what", "my manager is who",
])
def test_a_question_is_never_a_fact(text):
    """"mera naam kya hai" (what is my name) was read as: my name is Kya."""
    from app.memory.memory_requests import only_facts, stated_facts

    assert not [f for f in stated_facts(text) if f.label] and not only_facts(text)
