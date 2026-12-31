// Local assistant web UI: conversations, turns, approvals, documents and activity.
// Replies are inserted as text, never as HTML (render.js): they can quote web pages and
// documents, which must not run code here.
import { bloom } from "./bloom.js";
import { dateWords, dayGroup, describeEvent } from "./format.js";
import { announce, copyButton, documentIcon, h, icon, KIND_WORDS, openDocument, picture, pictureText, renderReply,
  renderSummary } from "./render.js";

const $ = (id) => document.getElementById(id);
const state = { thread: localStorage.getItem("thread") || "", threads: [], busy: false, turn: null,
  view: "chat", kind: "", events: "", deleting: "", picture: null, name: "" };
const VIEWS = ["chat", "documents", "activity"];

class Unreachable extends Error {}

async function api(path, options = {}) {
  let res;
  try {
    res = await fetch(path, { ...options, headers: { "Content-Type": "application/json", ...(options.headers || {}) } });
  } catch {
    connected(false);
    throw new Unreachable("The assistant isn't running. Start it again in the terminal and open the new link it prints.");
  }
  connected(res.status !== 401);
  if (res.status === 401) throw new Error("This page's link has expired. Open the new link printed in the terminal.");
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(typeof body.detail === "string" ? body.detail : "The assistant couldn't read that message.");
  }
  return res;
}

const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const getJson = async (path) => (await api(path)).json();
const chatUrl = (id, rest = "") => `/api/threads/${encodeURIComponent(id)}${rest}`;

function connected(yes) {
  $("place").dataset.off = String(!yes);
  $("place").querySelector("b").textContent = yes ? "On this laptop" : "Not connected";
}

// ---------------------------------------------------------------- the message list
const scroller = $("scroller");
let following = true;  // stay at the newest message until the user scrolls up

function follow() {
  if (following) scroller.scrollTop = scroller.scrollHeight;
}

new IntersectionObserver(([end]) => {
  if (state.view !== "chat") return;  // hidden: an answer may arrive meanwhile
  following = end.isIntersecting;
  $("latest").hidden = following;
}, { root: scroller, rootMargin: "0px 0px 96px 0px" }).observe($("end"));

function append(el) {
  leaveWelcome();
  $("messages").append(el);
  follow();
  return el;
}

const pictureUrl = (name) => `/api/pictures/${encodeURIComponent(name)}`;

/** `url`: the attached picture, one just chosen or one kept by the assistant. */
function addUserMessage(text, url = "") {
  return append(h("article", { class: "msg user" }, h("span", { class: "visually-hidden" }, "You: "),
    url && picture(url, follow), h("p", {}, text)));
}

const context = (live = false) => ({ live, onOpenChat: openFound, onChange: askForChange, exists: documentExists });

let library;  // the documents list, shared by all cards drawn at the same moment
async function documentExists(path) {
  const listed = async (list) => (await list).some((d) => d.path === path);
  if (library && await listed(library)) return true;
  const fresh = (library = getJson("/api/documents"));  // it may have been made just now
  setTimeout(() => { if (library === fresh) library = undefined; }, 2000);
  return listed(fresh);
}

function addReply(text, { live = false, read = "", plain = "" } = {}) {
  const body = h("div", { class: "prose" });
  const article = h("article", { class: "msg reply" }, h("span", { class: "visually-hidden" }, "Assistant: "), body);
  const reply = { article, body, text: "", plain };  // plain: with formulas as signs, for Copy
  fillReply(reply, text, live);
  if (read) body.after(pictureText(read));
  append(article);
  return reply;
}

function fillReply(reply, text, live) {
  reply.text = text;
  const blocks = renderReply(reply.body, text, context(live));
  reply.article.classList.toggle("live", live);
  reply.article.querySelector(".foot-row")?.remove();
  // letters have their own Copy button, and a file card or a found chat isn't text to copy
  const own = blocks.some((b) => ["letter", "document", "chat"].includes(b.type));
  if (live) return;
  // words the assistant already understands: they save this answer word for word
  const long = text.length > 500 || blocks.some((b) => ["h", "table", "answer", "sources"].includes(b.type));
  const save = !own && long && !blocks.some((b) => b.type === "code") && [["PDF", "a PDF"], ["Word", "a Word document"]].map(([kind, words]) =>
    h("button", { type: "button", class: "quiet save", onclick: () => state.busy || sendText(`Save this as ${words}`) }, icon("file"), `Save as ${kind}`));
  reply.article.append(h("div", { class: "foot-row" }, !own && copyButton(() => reply.plain || reply.text, { formatted: true }), save));
}

function addNotice(text, kind = "") {
  announce(text);
  return append(h("p", { class: "notice", "data-kind": kind }, kind === "error" && icon("alert"), h("span", {}, text)));
}

// ---------------------------------------------------------------- an empty conversation
const STARTERS = [
  { icon: "mail", kind: "mail", title: "Write an email", text: "Write a leave email to my manager for [3 days]" },
  { icon: "web", kind: "web", title: "Research and save", text: "Research [topic] and save it as a PDF" },
  { icon: "table", kind: "document", title: "Make a spreadsheet", text: "Make an Excel sheet with [what it should list]" },
  { icon: "file", kind: "file", title: "Read a document", text: "Summarise [file name] from Downloads" },
  { icon: "image", kind: "picture", title: "Ask about a picture", text: "Attach a bill, a table or a screenshot",
    action: () => $("file").click() },
  { icon: "code", kind: "code", title: "Write a program", text: "Write a Python program that [does what]" },
];

function greeting() {
  const hour = new Date().getHours();
  const words = hour >= 5 && hour < 12 ? "Good morning" : hour >= 12 && hour < 17 ? "Good afternoon" : "Good evening";
  return state.name ? `${words}, ${state.name}.` : `${words}.`;
}

/** An empty conversation: the message box stands in the middle, below the greeting. */
function showWelcome() {
  $("chat-view").classList.add("empty");
  $("flower").replaceChildren(bloom("big"));
  $("messages").replaceChildren(h("section", { class: "welcome" }, h("h2", {}, greeting(), " ", h("span", {}, "What do you need?")),
    h("p", { class: "muted" }, "Everything runs on this laptop. Only web searches go online.")));
  $("starters").replaceChildren(...STARTERS.map((s, i) => {
    const button = h("button", { type: "button", "data-kind": s.kind, onclick: s.action ?? (() => fillInput(s.text)) },
      h("span", { class: "sign" }, icon(s.icon)), h("strong", {}, s.title), h("span", { class: "words" }, ...withMarks(s.text)));
    button.style.setProperty("--i", i);
    return button;
  }));
}

/** The first message: the box glides to its place at the bottom. */
function leaveWelcome() {
  const view = $("chat-view");
  if (!view.classList.contains("empty")) return;
  const before = $("composer").getBoundingClientRect().top;
  view.classList.remove("empty");
  $("messages").querySelector(".welcome")?.remove();
  const by = before - $("composer").getBoundingClientRect().top;
  if (!calm() && by) $("composer").animate([{ translate: `0 ${by}px` }, { translate: "0 0" }], { duration: 420, easing: "cubic-bezier(0.2, 0, 0, 1)" });
}

function withMarks(text) {
  return text.split(/(\[[^\]]+\])/).map((part) => (part.startsWith("[") ? h("mark", {}, part.slice(1, -1)) : part));
}

/** Put a text into the message box and select its [blank], so typing replaces it. */
function fillInput(text) {
  showView("chat");
  const input = $("input");
  input.value = text;
  input.focus();
  selectBlank();
}

function selectBlank() {
  const input = $("input");
  const m = /\[[^\]]+\]/.exec(input.value);
  if (m) input.setSelectionRange(m.index, m.index + m[0].length);
  else input.setSelectionRange(input.value.length, input.value.length);
  return m;
}

const askForChange = (name) => fillInput(`In ${name}, change [what to change]`);
const STARTER_BLANKS = [...STARTERS.flatMap((s) => /\[[^\]]+\]/.exec(s.text) ?? []), "[what to change]"];

let hintTimer;
function hint(text) {
  const el = $("hint");
  clearTimeout(hintTimer);
  if (!el.normal) el.normal = [...el.childNodes];
  el.replaceChildren(h("mark", {}, text));
  announce(text);
  hintTimer = setTimeout(clearHint, 4000);
}

function clearHint() {
  if ($("hint").normal) $("hint").replaceChildren(...$("hint").normal);
}

// ---------------------------------------------------------------- conversations
async function loadThreads() {
  state.threads = await getJson("/api/threads");
  drawThreads();
  return state.threads;
}

function drawThreads() {
  const wanted = $("find").value.trim().toLowerCase();
  const shown = state.threads.filter((t) => t.title.toLowerCase().includes(wanted));
  const groups = new Map();
  for (const t of shown) {
    const day = dayGroup(t.updated);
    groups.set(day, [...(groups.get(day) ?? []), t]);
  }
  const parts = [...groups].map(([day, chats]) => h("section", {}, h("h2", {}, day), h("ul", {}, chats.map(threadRow))));
  if (wanted) {
    parts.push(h("button", { type: "button", class: "inside", disabled: state.busy, onclick: searchInside },
      icon("search"), h("span", {}, "Look inside old chats for ", h("strong", {}, $("find").value.trim()))));
  } else if (!shown.length) {
    parts.push(h("p", { class: "none" }, "Your conversations will be listed here."));
  }
  $("threads").replaceChildren(...parts);
  const current = state.threads.find((t) => t.id === state.thread);
  $("chat-title").textContent = current?.title ?? "New conversation";
  $("delete-this").hidden = !current;
  $("delete-this").disabled = state.busy;
}

function threadRow(t) {
  const current = t.id === state.thread && state.view === "chat";
  return h("li", {},
    h("button", { type: "button", class: "open", "aria-current": current && "true", disabled: state.busy && !(t.id === state.thread),
      title: `${t.title}\n${dateWords(t.updated)}, ${t.messages} messages`,
      onclick: () => (t.id === state.thread ? showView("chat") : openThread(t.id)) }, h("span", {}, t.title)),
    h("button", { type: "button", class: "delete", "aria-label": `Delete “${t.title}”`, disabled: state.busy,
      onclick: () => askDelete(t.id, t.title) }, icon("trash")));
}

async function openThread(id) {
  if (state.busy) return;
  const data = await getJson(chatUrl(id));
  state.thread = id;
  localStorage.setItem("thread", id);
  showView("chat", () => {
    $("messages").replaceChildren();
    $("chat-view").classList.remove("empty");
    if (!data.messages.length) showWelcome();
    for (const m of data.messages) {
      if (m.role === "user") addUserMessage(m.text, m.picture && pictureUrl(m.picture));
      else addReply(m.text, { read: m.picture_text, plain: m.plain });
    }
    showApproval(data.pending);
    following = true;
    follow();
  });
  await loadThreads();
  $("threads").querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
  if (data.pending === null) $("input").focus();
}

async function openFound(id) {
  // from a search result or a typed "/open ...": it may have been deleted since
  if (state.busy) return;
  try {
    const { messages } = await getJson(chatUrl(id));
    if (messages.length) await openThread(id);
    else addNotice("That conversation no longer exists.");
  } catch (err) {
    addNotice(err.message, "error");
  }
}

async function newThread() {
  if (state.busy) return;
  const { id } = await (await api("/api/threads", { method: "POST" })).json();
  state.thread = id;
  localStorage.setItem("thread", id);
  showView("chat", () => {
    showWelcome();
    showApproval(null);
  });
  drawThreads();
  $("input").focus();
}

async function searchInside() {
  const words = $("find").value.trim();
  if (!words || state.busy) return;
  $("find").value = "";
  await newThread();
  await sendText(`What did we discuss about ${words}?`);
}

function askDelete(id, title) {
  if (state.busy) return;
  state.deleting = id;
  $("delete-name").textContent = title;
  $("delete-dialog").showModal();
}

async function onDeleteDialogClosed() {
  const dialog = $("delete-dialog");
  const choice = dialog.returnValue;
  dialog.returnValue = "";  // Esc sets no value: an old "delete" must not count next time
  const id = state.deleting;
  state.deleting = "";
  if (choice !== "delete" || !id) return;
  try {
    await api(chatUrl(id), { method: "DELETE" });
  } catch (err) {
    addNotice(`Couldn't delete it. ${err.message}`, "error");
    return;
  }
  announce("Deleted.");
  const threads = await loadThreads();
  if (id === state.thread) {
    if (threads.length) await openThread(threads[0].id);
    else await newThread();
  }
  $("input").focus();  // the Delete button that had the focus is gone
}

// ---------------------------------------------------------------- the trail: what it is doing now
const ROUTE_WORDS = { chat: "Writing", picture: "Looking at the picture", research: "Looking it up on the web", document: "Working on the document",
  multi_step: "Researching, then writing the document", clock: "Checking the clock", memory: "Checking my memory" };

const seconds = (ms) => (ms < 10_000 ? (ms / 1000).toFixed(1) : Math.round(ms / 1000));

function startTrail(words = "Thinking") {
  const now = h("span", { class: "now" }, h("mark", {}, words));
  const time = h("time", {});
  const list = h("ol");
  const el = append(h("details", { class: "trail working", open: true }, h("summary", {}, bloom(), icon("chevron"), now, time), list));
  // the summary can't be folded while the steps are still coming in
  el.querySelector("summary").addEventListener("click", (e) => el.classList.contains("working") && e.preventDefault());
  const started = performance.now();
  const tick = () => {
    const ms = performance.now() - started;
    if (ms > 1500) time.textContent = `${Math.round(ms / 1000)} s`;
  };
  return { el, now, time, list, started, steps: 0, timer: setInterval(tick, 500) };
}

function addStep(text) {
  const trail = (state.turn.trail ??= startTrail());
  trail.list.lastElementChild?.classList.remove("current");
  trail.list.append(h("li", { class: "current" }, h("span", {}, text)));
  trail.steps += 1;
  follow();
}

/** The answer is here: fold the steps into one line, or remove a trail that had none. */
function settleTrail() {
  const trail = state.turn?.trail;
  if (!trail) return;
  state.turn.trail = null;
  clearInterval(trail.timer);
  if (!trail.steps) {
    trail.el.remove();
    return;
  }
  trail.list.lastElementChild.classList.remove("current");
  trail.el.classList.remove("working");
  trail.el.querySelector(".bloom").remove();  // the answer below has its own
  trail.el.open = false;
  state.turn.folded = trail.now;
  trail.time.textContent = "";
  trail.now.textContent = `${trail.steps} ${trail.steps === 1 ? "step" : "steps"} in ${seconds(performance.now() - trail.started)} s`;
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

function finishLive() {
  const { live } = state.turn;
  if (!live) return;
  fillReply(live, live.text, false);  // now with its blanks, Copy button and cards
  state.turn.live = null;
  state.turn.last = live;
  follow();
}

function handleEvent(ev) {
  const { turn } = state;
  switch (ev.type) {
    case "route":
      if (turn.trail && !turn.trail.steps) turn.trail.now.replaceChildren(h("mark", {}, ROUTE_WORDS[ev.intent] ?? "Working on it"));
      break;
    case "progress":
      addStep(ev.text);
      break;
    case "part":
      settleTrail();
      if (turn.live) fillReply(turn.live, turn.live.text + ev.text, true);
      else turn.live = addReply(ev.text, { live: true });
      follow();
      break;
    case "reply_end":
      if (turn.live) turn.live.plain = ev.plain;
      finishLive();
      if (ev.picture_text) turn.last.body.after(pictureText(ev.picture_text));
      showNamedPicture(ev.picture);
      follow();
      break;
    case "reply":
      finishLive();
      settleTrail();
      turn.last = addReply(ev.text, { read: ev.picture_text, plain: ev.plain });
      showNamedPicture(ev.picture);
      // a second step may follow (the time, then the weather): show that it is still working
      setTimeout(() => {
        if (state.turn === turn && !turn.over && !turn.trail && !turn.live) turn.trail = startTrail("Working on the next part");
      }, 400);
      break;
    case "approval":
      turn.over = true;
      settleTrail();
      showApproval(ev.summary);
      break;
    case "stopped":
      turn.over = true;
      finishLive();
      settleTrail();
      addNotice("Stopped.");
      break;
    case "error":
      turn.over = true;
      settleTrail();
      addNotice(ev.text, "error");
      break;
    case "done":
      turn.over = true;
      finishLive();
      settleTrail();
      if (turn.last) {
        if (turn.folded) turn.folded.title = ev.steps;  // its line already says how long it took
        else if (ev.seconds >= 0.5) turn.last.article.querySelector(".foot-row")?.append(h("small", { title: ev.steps }, `${ev.seconds} s`));
        announce("The answer is ready.");
        follow();
      }
      break;
  }
}

/** "What is in Downloads/bill.jpg?": the picture the assistant found belongs to the question. */
function showNamedPicture(name) {
  const asked = [...$("messages").querySelectorAll(".msg.user")].at(-1);
  if (state.turn.names && name && asked && !asked.querySelector(".picture")) {
    asked.querySelector("p").before(picture(pictureUrl(name), follow));
  }
}

function setBusy(busy) {
  state.busy = busy;
  $("send").hidden = busy;
  $("stop").hidden = !busy;
  $("stop").disabled = false;
  $("stop").querySelector("span").textContent = "Stop";
  $("new-thread").disabled = busy;
  document.title = busy ? "Working… · Local assistant" : "Local assistant";
  drawThreads();
}

/** True when the message reached the assistant. */
async function runTurn(path, body, { names = false } = {}) {
  let sent = false;
  following = true;
  setBusy(true);
  state.turn = { trail: startTrail(), folded: null, live: null, last: null, over: false, names };
  announce("Working on it.");
  try {
    const res = await api(path, { method: "POST", body: JSON.stringify(body) });
    sent = true;
    await readEvents(res, handleEvent);
  } catch (err) {
    state.turn.over = true;
    finishLive();
    settleTrail();
    addNotice(sent && !(err instanceof Unreachable) ? "The connection was lost before the answer was complete." : err.message, "error");
  } finally {
    const { last } = state.turn;
    state.turn = null;
    setBusy(false);
    if (last && document.hidden) document.title = "Answer ready · Local assistant";
    loadThreads().catch(() => {});
    if (state.view === "chat" && $("approval").hidden) $("input").focus();
  }
  return sent;
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && !state.busy) document.title = "Local assistant";
});

// Typed instead of pressing "New conversation" (seen on the laptop: "clear" went to the model).
// The same list as NEW_CONVERSATION_WORDS in app/main.py (a test keeps them equal).
const NEW_CONVERSATION_WORDS = [
  "/new", "/clear", "clear", "clear chat", "clear the chat", "clear conversation", "new chat",
  "new conversation", "start over", "start again", "reset", "reset chat", "chat clear karo",
  "clear karo",
];

// Typed instead of pressing Delete. The same list as DELETE_CHAT_WORDS in app/main.py (a test
// keeps them equal).
const DELETE_CHAT_WORDS = [
  "/delete", "delete chat", "delete this chat", "delete the chat", "delete conversation",
  "delete this conversation", "delete the conversation", "remove this chat",
  "remove this conversation", "chat delete karo",
];

function deleteThisConversation() {
  const current = state.threads.find((t) => t.id === state.thread);
  if (current) askDelete(current.id, current.title);
  else hint("This conversation is empty: there is nothing to delete.");
}

async function send(event) {
  event.preventDefault();
  const input = $("input");
  const text = input.value.trim() || (state.picture ? "What is in this picture?" : "");
  if (!text || state.busy) return;
  const blank = STARTER_BLANKS.find((b) => text.includes(b));
  if (blank) {
    selectBlank();
    hint(`Type over “${blank.slice(1, -1)}” first`);
    return;
  }
  const command = text.toLowerCase().replace(/[.!]+$/, "");
  const open = /^\/open ([A-Za-z0-9_-]{1,64})$/.exec(text);
  input.value = "";
  if (state.picture) await sendText(text, state.picture);
  else if (NEW_CONVERSATION_WORDS.includes(command)) await newThread();  // the old one stays in the list
  else if (DELETE_CHAT_WORDS.includes(command)) deleteThisConversation();
  else if (open) await openFound(open[1]);
  else await sendText(text);
}

async function sendText(text, attached = null) {
  const body = { text };
  if (attached) {
    try {
      body.picture = await inBase64(attached.file);
    } catch {  // moved or deleted since it was chosen
      detach();
      hint("I can't open that picture any more. Please attach it again");
      $("input").value ||= text;
      return;
    }
    detach({ keep: true });
  }
  if (!state.thread) await newThread();
  if (!state.threads.some((t) => t.id === state.thread)) {  // in the list from the first message on
    state.threads.unshift({ id: state.thread, title: text, messages: 1, updated: new Date().toISOString() });
  }
  const mine = addUserMessage(text, attached?.url);
  if (await runTurn(chatUrl(state.thread, "/messages"), body, { names: !attached && /\.(png|jpe?g|webp)\b/i.test(text) })) return;
  // it never arrived: give the words back
  mine.remove();
  if (!$("messages").querySelector(".msg")) state.threads = state.threads.filter((t) => t.id !== state.thread);
  drawThreads();
  $("input").value ||= text;
  if (attached && !state.picture) attach(attached.file);
}

// ---------------------------------------------------------------- a picture to ask about
const PICTURE_TYPES = ["image/png", "image/jpeg", "image/webp"];
const PICTURE_LIMIT_MB = 15;  // MAX_BYTES in app/tools/pictures.py (a test keeps them equal)
const QUESTION = $("input").placeholder;

function inBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(",") + 1));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function attach(file) {
  if (!file) return;
  if (!PICTURE_TYPES.includes(file.type)) {
    hint("I can read PNG, JPG and WebP pictures");
    return;
  }
  if (file.size > PICTURE_LIMIT_MB * 2 ** 20) {
    hint(`That picture is larger than ${PICTURE_LIMIT_MB} MB`);
    return;
  }
  detach();
  state.picture = { file, url: URL.createObjectURL(file) };
  $("attached-image").src = state.picture.url;
  $("attached-name").textContent = file.name;
  $("attached").hidden = false;
  $("input").placeholder = "What do you want to know about it?";
  clearHint();
  announce(`Picture attached: ${file.name}`);
  showView("chat");
  $("input").focus();
}

/** `keep`: its address is still used, in the message that was just sent. */
function detach({ keep = false } = {}) {
  if (state.picture && !keep) URL.revokeObjectURL(state.picture.url);
  state.picture = null;
  $("attached").hidden = true;
  $("attached-image").removeAttribute("src");
  $("input").placeholder = QUESTION;
  $("file").value = "";  // so the same file can be chosen again
}

const pictureIn = (data) => [...(data?.files ?? [])].find((f) => f.type.startsWith("image/"));

let dropTimer;
function listenForPictures() {
  $("attach").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", () => attach($("file").files[0]));
  $("detach").addEventListener("click", () => {
    detach();
    announce("Picture removed.");
    $("attach").focus();
  });
  $("input").addEventListener("paste", (e) => {
    const file = pictureIn(e.clipboardData);
    if (!file || e.clipboardData.types.includes("text/plain")) return;  // cells copied from Excel are text
    e.preventDefault();
    attach(file);
  });
  // a file dropped anywhere must not open in place of this page
  window.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    $("composer").classList.add("dropping");
    clearTimeout(dropTimer);
    dropTimer = setTimeout(() => $("composer").classList.remove("dropping"), 200);
  });
  window.addEventListener("drop", (e) => {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    if ($("composer").hidden) return;  // an approval is waiting
    showView("chat");
    attach(pictureIn(e.dataTransfer) ?? e.dataTransfer.files[0]);
  });
}

// ---------------------------------------------------------------- approvals
function showApproval(summary) {
  const waiting = summary !== null && summary !== undefined;
  $("approval").hidden = !waiting;
  $("composer").hidden = waiting;  // answer the plan first
  renderSummary($("approval-summary"), summary || "");
  if (!waiting) return;
  announce("Needs your approval.");
  // focus the question, not a button: a key pressed too early must not approve anything
  $("approval").focus();
  follow();
}

async function answerApproval(approved) {
  showApproval(null);
  addNotice(approved ? "You approved it." : "You declined it.");
  await runTurn(chatUrl(state.thread, "/approval"), { approved });
}

// ---------------------------------------------------------------- documents
async function loadDocuments() {
  const [docs, info] = await Promise.all([getJson("/api/documents"), getJson("/api/info")]);
  // a long path may break after a slash
  $("documents-place").replaceChildren("Saved in ", ...info.documents.split("/").flatMap((part, i) => (i ? ["/", h("wbr"), part] : [part])));
  const others = info.folders.filter((f) => !info.documents.startsWith(f));
  $("reads").textContent = others.length
    ? `I can also read documents in ${others.join(" and ")}. I never change those.` : "";
  const counts = countOf(docs, (d) => d.type);
  if (!counts.has(state.kind)) state.kind = "";
  drawKinds($("kinds"), counts, state.kind, KIND_WORDS, async (kind) => {
    state.kind = kind;
    await loadDocuments();
  });
  const shown = docs.filter((d) => !state.kind || d.type === state.kind);
  $("documents").replaceChildren(...shown.map((d) => h("li", {}, h("div", { class: "desk" }, documentIcon(d.type)),
    h("div", { class: "doc-words" }, h("strong", { title: d.name }, d.name),
      h("small", {}, `${KIND_WORDS[d.type] ?? d.type}, ${d.size}, ${dateWords(d.modified)}`)),
    h("div", { class: "row" }, openDocument(d.type, d.path, d.name),
      h("button", { type: "button", class: "quiet", "aria-label": `Change it: ${d.name}`, onclick: () => askForChange(d.name) },
        icon("pen"), "Change it")))));
  if (!docs.length) {
    $("documents").replaceChildren(h("li", { class: "nothing" }, h("div", { class: "fan" }, ["docx", "pdf", "xlsx"].map(documentIcon)),
      h("p", {}, "Documents you ask for are kept here."),
      h("button", { type: "button", class: "solid", onclick: () => fillInput(STARTERS[1].text) }, "Make the first one")));
  }
}

// ---------------------------------------------------------------- activity
const EVENT_ICONS = { document: "file", picture: "image", web: "web", memory: "bookmark", approval: "check", safety: "shield", other: "clock" };
const EVENT_WORDS = { document: "Documents", web: "Web", picture: "Pictures", memory: "Memory", approval: "Approvals", safety: "Safety", other: "Other" };

/** Pills to show one kind only. `counts`: kind -> how many. */
function drawKinds(el, counts, chosen, words, onChoose) {
  const pill = (kind, label, n) => h("button", { type: "button", "aria-pressed": String(chosen === kind), onclick: async () => {
    await onChoose(kind);
    el.querySelector('[aria-pressed="true"]').focus();
  } }, label, h("small", {}, String(n)));
  el.hidden = counts.size < 2;
  el.replaceChildren(pill("", "All", [...counts.values()].reduce((a, b) => a + b, 0)),
    ...[...counts].sort().map(([kind, n]) => pill(kind, words[kind] ?? kind, n)));
}

function countOf(list, kindOf) {
  const counts = new Map();
  for (const x of list) counts.set(kindOf(x), (counts.get(kindOf(x)) ?? 0) + 1);
  return counts;
}

async function loadActivity() {
  const [entries, log] = await Promise.all([getJson("/api/audit?limit=100"), getJson("/api/log?lines=150")]);
  const events = entries.reverse().map((e) => ({ ...describeEvent(e), ts: e.ts, declined: e.event === "rejected" }));
  const counts = countOf(events, (e) => e.kind);
  if (!counts.has(state.events)) state.events = "";
  drawKinds($("events"), counts, state.events, EVENT_WORDS, async (kind) => {
    state.events = kind;
    await loadActivity();
  });
  const groups = new Map();
  for (const e of events.filter((x) => !state.events || x.kind === state.events)) {
    const day = dayGroup(e.ts);
    groups.set(day, [...(groups.get(day) ?? []), e]);
  }
  $("audit").replaceChildren(...[...groups].map(([day, list]) => h("section", {}, h("h2", {}, day),
    h("ol", {}, list.map(({ title, detail, kind, ts, declined }) => h("li", {}, h("span", { class: "sign", "data-kind": kind }, icon(declined ? "close" : EVENT_ICONS[kind])),
      h("p", {}, h("strong", {}, title), detail && h("span", {}, detail)),
      h("time", { datetime: ts, title: dateWords(ts) }, dateWords(ts).split(", ").at(-1))))))));
  if (!events.length) $("audit").replaceChildren(h("p", { class: "nothing" }, "Nothing yet. Searches, documents and approvals will be listed here."));
  $("log").textContent = log.lines.join("\n") || "The log is empty.";
}

// ---------------------------------------------------------------- views
function showView(name, update = () => {}) {
  const changed = state.view !== name;
  if ($("sidebar").matches(":popover-open")) $("sidebar").hidePopover();
  state.view = name;
  for (const v of VIEWS) $(`${v}-view`).hidden = v !== name;
  for (const b of document.querySelectorAll("[data-view]")) {
    if (b.dataset.view === name) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  update();
  drawThreads();
  if (changed && name !== "chat") {
    $(`${name}-title`).focus();
    const load = name === "documents" ? loadDocuments : loadActivity;
    load().catch((err) => addNotice(err.message, "error"));
  } else if (changed) {
    follow();
  }
}

// ---------------------------------------------------------------- start
function listen() {
  $("composer").addEventListener("submit", send);
  $("input").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.shiftKey) return;
    e.preventDefault();
    if (e.isComposing || e.keyCode === 229) return;  // Enter that picks a word while typing Hindi or Telugu
    $("composer").requestSubmit();
  });
  $("input").addEventListener("input", clearHint);
  listenForPictures();
  $("stop").addEventListener("click", () => {
    // research can only stop at its next step, so say that the press was noticed
    $("stop").disabled = true;
    $("stop").querySelector("span").textContent = "Stopping…";
    api("/api/stop", { method: "POST" }).catch(() => {});
  });
  $("new-thread").addEventListener("click", newThread);
  $("delete-this").addEventListener("click", deleteThisConversation);
  $("delete-dialog").addEventListener("close", onDeleteDialogClosed);
  $("approve").addEventListener("click", () => answerApproval(true));
  $("decline").addEventListener("click", () => answerApproval(false));
  $("refresh").addEventListener("click", loadActivity);
  $("latest").addEventListener("click", () => {
    scroller.scrollTo({ top: scroller.scrollHeight,
      behavior: calm() ? "instant" : "smooth" });
  });
  for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => showView(b.dataset.view));
  $("find").addEventListener("input", drawThreads);
  $("find").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return;
    $("threads").querySelector("button:enabled")?.click();  // the first match, or "Look inside old chats"
  });
  document.addEventListener("keydown", (e) => {
    if (!(e.ctrlKey || e.metaKey) || e.key.toLowerCase() !== "k") return;
    e.preventDefault();
    if (getComputedStyle($("sidebar")).display === "none") $("sidebar").showPopover();
    $("find").focus();
    $("find").select();
  });
}

// ---------------------------------------------------------------- colours and the sidebar (theme.js applies them)
function listenForLooks() {
  const remember = (name, value) => {
    if (value) localStorage.setItem(name, value);
    else localStorage.removeItem(name);
    dispatchEvent(new Event("look"));
  };
  const saved = localStorage.getItem("theme") ?? "";
  for (const input of $("theme").querySelectorAll("input")) {
    input.checked = input.value === saved;
    input.addEventListener("change", () => remember("theme", input.value));
  }
  const fold = $("fold");
  const tell = () => {
    const words = localStorage.getItem("cover") === "folded" ? "Keep the sidebar open" : "Hide the sidebar";
    fold.title = words;
    fold.setAttribute("aria-label", words);
  };
  fold.addEventListener("click", () => {
    if ($("sidebar").matches(":popover-open")) $("sidebar").hidePopover();
    remember("cover", localStorage.getItem("cover") === "folded" ? "" : "folded");
    tell();
    if (document.documentElement.dataset.cover === "beside") fold.focus();
    else document.querySelector(`#${state.view}-view .menu`).focus();  // it opens the sidebar again
  });
  tell();
  matchMedia("(max-width: 56rem)").addEventListener("change", () => $("sidebar").matches(":popover-open") && $("sidebar").hidePopover());
}

async function start() {
  listen();
  listenForLooks();
  const info = await getJson("/api/info");
  state.name = info.name;
  $("model").textContent = info.model;
  $("model").title = info.model;
  const threads = await loadThreads();
  const known = threads.some((t) => t.id === state.thread);
  if (known) await openThread(state.thread);
  else if (threads.length) await openThread(threads[0].id);
  else await newThread();
}

start().catch((err) => {
  $("messages").replaceChildren(h("p", { class: "notice", "data-kind": "error" }, icon("alert"), h("span", {}, err.message)));
});
