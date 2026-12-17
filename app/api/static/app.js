"use strict";
// Local assistant web UI. Everything is inserted as text (textContent), never as HTML: replies
// can quote web pages and documents, which must not run code here.

const $ = (id) => document.getElementById(id);
const state = { thread: localStorage.getItem("thread") || "", busy: false, live: null, progress: null };

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || res.statusText);
  }
  return res;
}

// ---------------------------------------------------------------- rendering
const URL_RE = /(https?:\/\/[^\s)\]]+)/g;

function fillText(el, text) {
  // plain text with clickable http(s) links; nothing is parsed as HTML
  el.textContent = "";
  for (const part of text.split(URL_RE)) {
    if (/^https?:\/\//.test(part)) {
      const a = document.createElement("a");
      a.href = part;
      a.textContent = part;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      el.appendChild(a);
    } else if (part) {
      el.appendChild(document.createTextNode(part));
    }
  }
}

function addMessage(role, text) {
  const box = $("messages");
  box.querySelector(".empty")?.remove();
  const msg = document.createElement("div");
  msg.className = `msg ${role}`;
  if (role !== "note" && role !== "progress") {
    const who = document.createElement("span");
    who.className = "who";
    who.textContent = role === "user" ? "You" : "Assistant";
    msg.appendChild(who);
  }
  const body = document.createElement("div");
  fillText(body, text);
  msg.appendChild(body);
  box.appendChild(msg);
  box.scrollTop = box.scrollHeight;
  return body;
}

function showEmpty() {
  const p = document.createElement("p");
  p.className = "empty";
  p.textContent = "Ask a question, search the web, or make a PDF, Word, Excel or Markdown document. " +
    "Changes to a document I made always wait for your approval.";
  $("messages").appendChild(p);
}

function setBusy(busy, text = "") {
  state.busy = busy;
  $("send").disabled = busy || !$("approval").hidden;
  $("stop").hidden = !busy;
  $("new-thread").disabled = busy;
  $("status").textContent = text;
}

function showApproval(summary) {
  $("approval").hidden = summary === null || summary === undefined;
  $("approval-summary").textContent = summary || "";
  $("input").disabled = !$("approval").hidden;  // answer the plan first
  $("send").disabled = state.busy || !$("approval").hidden;
  if (!$("approval").hidden) $("approve").focus();
}

// ---------------------------------------------------------------- conversations
async function loadThreads() {
  const threads = await (await api("/api/threads")).json();
  const list = $("threads");
  list.textContent = "";
  for (const t of threads) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = t.title;
    b.title = `${t.title} (${t.messages} messages)`;
    if (t.id === state.thread) b.setAttribute("aria-current", "true");
    b.addEventListener("click", () => openThread(t.id));
    li.appendChild(b);
    list.appendChild(li);
  }
  return threads;
}

async function openThread(id) {
  if (state.busy) return;
  state.thread = id;
  localStorage.setItem("thread", id);
  const data = await (await api(`/api/threads/${encodeURIComponent(id)}`)).json();
  $("messages").textContent = "";
  if (!data.messages.length) showEmpty();
  for (const m of data.messages) addMessage(m.role, m.text);
  showApproval(data.pending);
  await loadThreads();
  showView("chat");
  $("input").focus();
}

async function newThread() {
  if (state.busy) return;
  const { id } = await (await api("/api/threads", { method: "POST" })).json();
  state.thread = id;
  localStorage.setItem("thread", id);
  $("messages").textContent = "";
  showEmpty();
  showApproval(null);
  await loadThreads();
  $("input").focus();
}

// ---------------------------------------------------------------- a turn (streamed)
async function readEvents(res, onEvent) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      if (chunk.startsWith("data: ")) onEvent(JSON.parse(chunk.slice(6)));
    }
  }
}

function handleEvent(ev) {
  switch (ev.type) {
    case "route":
      $("status").textContent = `Working (${ev.intent})...`;
      break;
    case "progress":
      // research and document steps: "Searching the web for ...", "Reading 4 pages: ..."
      if (!state.progress) state.progress = { el: addMessage("progress", ""), text: "" };
      state.progress.text += (state.progress.text ? "\n" : "") + ev.text;
      state.progress.el.textContent = state.progress.text;
      $("status").textContent = `${ev.text}...`;
      $("messages").scrollTop = $("messages").scrollHeight;
      break;
    case "part":
      state.progress = null;
      if (!state.live) state.live = { el: addMessage("assistant", ""), text: "" };
      state.live.text += ev.text;
      fillText(state.live.el, state.live.text);
      $("messages").scrollTop = $("messages").scrollHeight;
      break;
    case "reply_end":
      state.live = null;
      break;
    case "reply":
      state.live = null;
      state.progress = null;  // later notes (the weather search after the time) start a new block
      addMessage("assistant", ev.text);
      break;
    case "approval":
      showApproval(ev.summary);
      break;
    case "stopped":
      state.live = null;
      addMessage("note", "(stopped)");
      break;
    case "error":
      addMessage("note", ev.text);
      break;
    case "done":
      state.live = null;
      state.progress = null;
      setBusy(false, ev.steps ? `Took ${ev.seconds} s (${ev.steps})` : `Took ${ev.seconds} s`);
      break;
  }
}

async function runTurn(path, body) {
  setBusy(true, "Working...");
  try {
    const res = await api(path, { method: "POST", body: JSON.stringify(body) });
    await readEvents(res, handleEvent);
  } catch (err) {
    addMessage("note", `Couldn't send: ${err.message}`);
  } finally {
    state.live = null;
    if (state.busy) setBusy(false);
    loadThreads().catch(() => {});
  }
}

// Typed instead of pressing "New conversation" (seen on the laptop: "clear" went to the model).
// The same list as NEW_CONVERSATION_WORDS in app/main.py (a test keeps them equal).
const NEW_CONVERSATION_WORDS = [
  "/new", "/clear", "clear", "clear chat", "clear the chat", "clear conversation", "new chat",
  "new conversation", "start over", "start again", "reset", "reset chat", "chat clear karo",
  "clear karo",
];

function isNewConversationCommand(text) {
  return NEW_CONVERSATION_WORDS.includes(text.trim().toLowerCase().replace(/[.!]+$/, ""));
}

async function send(event) {
  event.preventDefault();
  const text = $("input").value.trim();
  if (!text || state.busy) return;
  if (isNewConversationCommand(text)) {
    $("input").value = "";
    await newThread();   // the old conversation stays in the list on the left
    return;
  }
  if (!state.thread) await newThread();
  $("input").value = "";
  addMessage("user", text);
  await runTurn(`/api/threads/${encodeURIComponent(state.thread)}/messages`, { text });
}

async function answerApproval(approved) {
  showApproval(null);
  addMessage("note", approved ? "(approved)" : "(declined)");
  await runTurn(`/api/threads/${encodeURIComponent(state.thread)}/approval`, { approved });
}

// ---------------------------------------------------------------- activity
function cell(row, text, cls) {
  const td = document.createElement("td");
  td.textContent = text;
  if (cls) td.className = cls;
  row.appendChild(td);
}

async function loadActivity() {
  const [events, log, info] = await Promise.all([
    api("/api/audit?limit=100").then((r) => r.json()),
    api("/api/log?lines=150").then((r) => r.json()),
    api("/api/info").then((r) => r.json()),
  ]);
  const body = $("audit");
  body.textContent = "";
  for (const e of events.reverse()) {
    const tr = document.createElement("tr");
    cell(tr, (e.ts || "").replace("T", " ").slice(0, 19), "time");
    cell(tr, e.event || "");
    const { ts, event, ...rest } = e;
    cell(tr, Object.entries(rest).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`).join("  ·  "));
    body.appendChild(tr);
  }
  if (!events.length) {
    const tr = document.createElement("tr");
    cell(tr, "");
    cell(tr, "No file or document activity yet.");
    cell(tr, "");
    body.appendChild(tr);
  }
  $("log").textContent = log.lines.join("\n") || "(empty)";
  const folders = $("folders");
  folders.textContent = "";
  const saved = document.createElement("li");
  saved.textContent = `New documents are saved in: ${info.documents} (pdfs, docs, spreadsheets, mds, texts)`;
  folders.appendChild(saved);
  for (const f of info.folders) {
    const li = document.createElement("li");
    li.textContent = `Reads documents from: ${f}`;
    folders.appendChild(li);
  }
}

function showView(name) {
  for (const tab of document.querySelectorAll(".tab")) {
    tab.setAttribute("aria-pressed", String(tab.dataset.view === name));
  }
  $("chat-view").hidden = name !== "chat";
  $("activity-view").hidden = name !== "activity";
  if (name === "activity") loadActivity().catch((e) => ($("log").textContent = e.message));
}

// ---------------------------------------------------------------- start
async function start() {
  $("composer").addEventListener("submit", send);
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) send(e);
  });
  $("stop").addEventListener("click", () => api("/api/stop", { method: "POST" }).catch(() => {}));
  $("new-thread").addEventListener("click", newThread);
  $("approve").addEventListener("click", () => answerApproval(true));
  $("decline").addEventListener("click", () => answerApproval(false));
  $("refresh").addEventListener("click", () => loadActivity());
  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => showView(tab.dataset.view));
  }
  const info = await (await api("/api/info")).json();
  $("model").textContent = `${info.model} · on this laptop`;
  const threads = await loadThreads();
  const known = threads.some((t) => t.id === state.thread);
  if (known) await openThread(state.thread);
  else if (threads.length) await openThread(threads[0].id);
  else await newThread();
}

start().catch((err) => {
  $("status").textContent = `Couldn't load: ${err.message}`;
});
