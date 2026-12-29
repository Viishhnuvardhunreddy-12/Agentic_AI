# Long-term memory, chat search and chat delete (29 Dec 2026)

## Intent

The assistant forgets the user in every new conversation, so emails come out with
"[Your Name]" and "[Manager's name]" to fill in each time. The user asked for three things, all
stored in SQLite on the laptop:

1. **Saved facts:** "remember that my manager is Ravi", "what do you remember about me?",
   "forget my manager's name". Emails, letters and written documents use them.
2. **Search old chats:** "what did we discuss about Nipah virus?" finds the conversation.
3. **Delete a chat:** in the terminal and on the web page, after a confirmation.

## Non-goals

- No cloud database. Supabase was considered on 29 Dec: its cloud would send the chats to a
  server (breaks hard rule 1), and running it on the laptop means 11 containers and at least
  4 GB of memory on a laptop that often has 4-7 GB free.
- No guessing: the assistant never saves something because it "seems useful".
- No reminders or alarms ("remember to call Ravi at 5"): nothing here runs at a set time.
- No embeddings: a second model would compete for the 4 GB GPU.

## Approaches considered

| | Trade-off | |
|---|---|---|
| Code recognises "remember ...", "forget ...", "what did we discuss ..." | Exact, instant, testable; unusual wording is missed and goes to normal chat | **chosen** |
| The model decides what to save | Understands any wording, but a 4B model would also save guesses or text quoted from a web page | rejected |
| Facts and an index of all chats in one database | Faster search in thousands of chats, but a second copy of every chat that delete must also clean | rejected |

The old chats are searched directly in `data/checkpoints.sqlite`, so there is only one copy
and a deleted chat is really gone.

## Rules

- **Saving:** only from the user's own last message, only when it asks to remember. "Remember
  that" alone takes the user's previous message. Web pages, documents and the assistant's
  answers can never add a fact.
- `my X is Y` becomes the entry X = Y, and a new Y replaces the old one (the reply says what it
  was). Anything else is kept as the user's sentence.
- Passwords, PINs, card numbers, OTPs and API keys are refused: the file isn't encrypted.
- **Using:** the facts go into the system prompt of the chat model and of the document writer.
- **Never in web searches:** the research agent never gets the facts. It doesn't see "remember"
  turns or old-chat results either, and code removes a saved value from a search query unless the
  user wrote it in the conversation themselves.
- **Forgetting:** one entry is removed at once and the reply says what it was. "Forget
  everything about me" asks for approval first (`interrupt()`).
- **Search:** by code, no model: the best 3 conversations with date, question and the start of
  the answer. Misspelt words are matched to the closest word that occurs in the chats. Also by
  time: "what did we talk about yesterday?".
- **Delete:** always confirmed. The chat's rows are removed and SQLite overwrites them
  (`secure_delete`). Documents made in the chat stay. The activity log keeps its entries.
- The audit log records that a fact was saved, forgotten or a chat deleted, never the content.

## Changed after the first laptop run (29 Dec 2026)

The model promised to keep a name that wasn't saved. Promises are now removed by code
(`app/memory/promises.py`), more wordings are known, a missing fact is asked for, and code fills
"[Your Name]" in letters. Details: CLAUDE.md, "Laptop run (29 Dec 2026, 912 tests)".

## Parts

- `app/memory/memory_store.py`: the facts (`data/memory.sqlite`) and the text for the prompt.
- `app/memory/memory_requests.py`: what a message asks for (pure functions).
- `app/memory/conversations.py`: list, search and delete saved chats.
- `app/agents/memory_agent.py`: the graph node; asked first, before the clock and the router.
- Terminal: `/memory`, `/threads` with numbers and titles, `/open`, `/delete`.
- Web: a delete button per conversation with a confirmation, and an "Open this conversation"
  button in search results.
