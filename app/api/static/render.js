// Builds the page from a reply's blocks (format.js). Everything is inserted as text, never as
// HTML: replies can quote web pages and documents, which must not run code here.
import { fillBlanks, highlight, parseInline, parseReply, parseSummary, withoutMarks } from "./format.js";

export const KIND_WORDS = { pdf: "PDF", docx: "Word", xlsx: "Excel", md: "Markdown", txt: "Text", csv: "CSV" };

/** An element: h("button", { class: "x", onclick: f, "aria-label": "y" }, "text", child). */
export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) el.addEventListener(name.slice(2), value);
    else el.setAttribute(name, value === true ? "" : value);
  }
  el.append(...children.flat().filter((c) => c || c === 0));
  return el;
}

const SVG = "http://www.w3.org/2000/svg";
export function icon(name) {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

export function newTabLink(url, props, ...children) {
  const a = h("a", props, ...children);
  a.href = url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  return a;
}

export function announce(text) {
  const status = document.getElementById("status");
  // the same words twice in a row would not be read out again
  status.textContent = status.textContent === text ? `${text}\u00A0` : text;
}

// ---------------------------------------------------------------- formulas
/** A typeset formula. KaTeX (app/api/static/katex) builds its elements itself; no links, no HTML from the text. */
function math(tex, display) {
  const el = h(display ? "div" : "span", { class: display ? "math block" : "math", "data-tex": tex });
  try {
    window.katex.render(tex, el, { displayMode: display, throwOnError: true, strict: "ignore", trust: false, maxSize: 20, maxExpand: 200 });
  } catch {  // not proper LaTeX: better its text than nothing
    el.classList.add("raw");
    el.replaceChildren(h("code", {}, tex));
  }
  if (display) {
    el.tabIndex = 0;  // a long formula scrolls
    el.setAttribute("role", "group");
    el.setAttribute("aria-label", "Formula");
  }
  return el;
}

// Selecting an answer and pressing Ctrl+C: a typeset formula would come out as loose letters
document.addEventListener("copy", (e) => {
  const selection = document.getSelection();
  if (selection.isCollapsed || !e.clipboardData) return;
  const part = selection.getRangeAt(0).cloneContents();
  if (!part.querySelector(".math")) return;
  const holder = h("div", {}, part);
  for (const el of holder.querySelectorAll(".math")) el.replaceWith(el.classList.contains("block") ? `\n${el.dataset.tex}\n` : el.dataset.tex);
  for (const el of holder.querySelectorAll(".step-number")) el.replaceWith(`${el.textContent}: `);
  for (const el of holder.querySelectorAll("p, h2, h3, h4, li, tr, article")) el.append("\n");
  e.clipboardData.setData("text/plain", holder.textContent.replace(/\n{3,}/g, "\n\n").trim());
  e.preventDefault();
});

// ---------------------------------------------------------------- copy
const timers = new WeakMap();

/** `text` as formatted text (Word, an email) and as plain text. `plain`: the reply with formulas as signs. */
export async function copyFormatted(plain) {
  const holder = h("div");
  renderReply(holder, plain, { copying: true });
  for (const el of holder.querySelectorAll("[class], [tabindex], [role]")) for (const a of ["class", "tabindex", "role", "aria-label"]) el.removeAttribute(a);
  for (const p of holder.querySelectorAll("p, li")) {  // Word and mail programs need <br> for a line break
    for (const node of [...p.childNodes].filter((n) => n.nodeType === Node.TEXT_NODE && n.data.includes("\n"))) {
      node.replaceWith(...node.data.split("\n").flatMap((line, i) => (i ? [h("br"), line] : [line])));
    }
  }
  const html = new XMLSerializer().serializeToString(holder);
  await navigator.clipboard.write([new ClipboardItem({ "text/plain": new Blob([withoutMarks(plain)], { type: "text/plain" }),
    "text/html": new Blob([html], { type: "text/html" }) })]);
}

export function copyButton(getText, { label = "Copy", solid = false, formatted = false, after = () => "" } = {}) {
  const words = h("span", {}, label);
  const button = h("button", { type: "button", class: solid ? "solid copy" : "quiet copy" }, icon("copy"), words);
  button.addEventListener("click", async () => {
    let done = "Copied";
    try {
      if (formatted && window.ClipboardItem) await copyFormatted(getText());
      else await navigator.clipboard.writeText(getText());
      done += after();
    } catch {
      done = "Copying didn't work";
    }
    clearTimeout(timers.get(button));
    button.querySelector("use").setAttribute("href", done.startsWith("Copied") ? "#i-check" : "#i-alert");
    words.textContent = done;
    announce(done);
    timers.set(button, setTimeout(() => {
      button.querySelector("use").setAttribute("href", "#i-copy");
      words.textContent = label;
    }, 2200));
  });
  return button;
}

// ---------------------------------------------------------------- inside a line
function inline(text, ctx) {
  return parseInline(text, { blanks: Boolean(ctx.blank) }).map((part) => {
    switch (part.type) {
      case "b": return h("strong", {}, inline(part.text, ctx));
      case "i": return h("em", {}, inline(part.text, ctx));
      case "math": return math(part.tex, part.display);
      case "code": return h("code", {}, part.text);
      case "link": return newTabLink(part.url, {}, part.url);
      case "blank": return ctx.blank(part.label);
      case "cite": {
        const source = ctx.sources?.find((s) => s.n === part.n);
        if (!source) return `[${part.n}]`;
        // pointing at the number lights up the source's card below the answer
        const point = (on) => (e) => e.currentTarget.closest(".prose")?.querySelector(`.sources li[data-n="${part.n}"]`)?.classList.toggle("pointed", on);
        return newTabLink(source.url, { class: "cite", title: `${source.title}, ${source.site}`, "aria-label": `Source ${part.n}: ${source.title}`,
          onpointerenter: point(true), onpointerleave: point(false), onfocus: point(true), onblur: point(false) }, String(part.n));
      }
      default: return part.text;
    }
  });
}

// ---------------------------------------------------------------- blocks
const words = (text, ctx) => (text ? inline(text, ctx) : []);
const items = (list, ctx) => list.map((item) => h("li", {}, item.blocks.length && item.text ? h("p", {}, words(item.text, ctx)) : words(item.text, ctx),
  item.blocks.map((b) => block(b, ctx))));

/** Levels start at h2: the page's own title is the h1. "Step 2: Solve it" gets its number in front. */
function heading({ level, step, number, text }, ctx) {
  const n = step ?? number;
  if (n === undefined) return h(`h${level}`, {}, inline(text, ctx));
  if (ctx.copying) return h(`h${level}`, {}, step ? `Step ${n}: ` : `${n}. `, inline(text, ctx));
  return h(`h${level}`, { class: "step" }, h("span", { class: "step-number" }, step && h("span", { class: "visually-hidden" }, "Step "), String(n)),
    h("span", {}, inline(text, ctx)));
}

function code({ lang, text }, ctx) {
  const inside = ctx.copying ? [text] : highlight(text, lang).map(({ type, text: part }) => (type ? h("span", { class: `tok-${type}` }, part) : part));
  const pre = h("pre", { tabindex: "0", "aria-label": lang ? `Code, ${lang}` : "Code" }, h("code", {}, inside));
  if (ctx.copying) return pre;
  return h("div", { class: "code" }, h("div", { class: "code-head" }, h("span", {}, lang || "Code"), !ctx.live && copyButton(() => text)), pre);
}

function answer({ label, text, blocks }, ctx) {
  if (ctx.copying) return h("p", {}, h("strong", {}, `${label}: `), words(text, ctx));
  return h("div", { class: "answer", role: "group", "aria-label": label }, h("small", {}, label), text && h("p", {}, inline(text, ctx)),
    blocks.map((b) => block(b, ctx)));
}

const NUMBER = /^[-+−]?\s?[₹$€£]?\s?\d[\d.,\s]*\s?(%|°?[A-Za-z]{0,4})$/;

function table({ head, rows }, ctx) {
  // columns of numbers stand on the right, so that their digits line up
  const isNumber = head.map((_, i) => rows.some((r) => r[i]) && rows.every((r) => !r[i] || NUMBER.test(withoutMarks(r[i]).trim())));
  const row = (cells, tag) => h("tr", {}, cells.map((c, i) => h(c ? tag : "td", { class: isNumber[i] && "number" }, inline(c, ctx))));
  return h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Table" },
    h("table", {}, h("thead", {}, row(head, "th")), h("tbody", {}, rows.map((r) => row(r, "td")))));
}

function sources({ items }) {
  return h("section", { class: "sources" }, h("h2", {}, "Sources"),
    h("ol", {}, items.map((s) => h("li", { "data-n": s.n }, h("span", { class: "cite", "aria-hidden": "true" }, String(s.n)),
      h("span", {}, newTabLink(s.url, {}, s.title || s.site),
        h("small", {}, [s.site, s.when].filter(Boolean).join(", ")))))));
}

export function documentIcon(kind) {
  return h("span", { class: "doc-icon", "data-kind": kind, "aria-hidden": "true" }, h("b", {}, kind));
}

export function documentUrl(path) {
  return `/api/documents/${path.split("/").map(encodeURIComponent).join("/")}`;
}

/** Open for what a browser can show, Download for Word and Excel. */
export function openDocument(kind, path, name) {
  const shown = ["pdf", "md", "txt"].includes(kind);
  const words = shown ? "Open" : "Download";
  return newTabLink(documentUrl(path), { class: "button", "aria-label": `${words} ${name}` },
    icon(shown ? "open" : "download"), words);
}

function savedDocument({ verb, name, kind, size, shown, path }, ctx) {
  const folder = shown.split("/").at(-2);
  const words = h("small", { title: shown }, `${verb} in ${folder}, ${KIND_WORDS[kind] ?? kind}, ${size}`);
  const actions = h("div", { class: "row" }, openDocument(kind, path, name),
    ctx.onChange && h("button", { type: "button", class: "quiet", "aria-label": `Change it: ${name}`, onclick: () => ctx.onChange(name) },
      icon("pen"), "Change it"));
  const card = h("div", { class: "doc-card", role: "group", "aria-label": `${verb} ${name}` }, documentIcon(kind),
    h("div", { class: "doc-words" }, h("strong", {}, name), words), actions);
  // the text alone is no proof: a file can be gone, and a model once made up a "Saved ..." line
  ctx.exists?.(path).then((there) => {
    if (there) return;
    card.classList.add("missing");
    words.textContent = "This file isn't in the documents folder.";
    actions.remove();
  }, () => {});
  return card;
}

function foundChat({ title, date, answer, id }, ctx) {
  return h("section", { class: "found" },
    title && h("p", { class: "found-title" }, h("strong", {}, title), h("small", {}, date)),
    answer && h("p", {}, answer),
    h("button", { type: "button", onclick: () => ctx.onOpenChat(id) }, icon("chevron"), "Open this conversation"));
}

// ---------------------------------------------------------------- pictures
/** A picture in a message; it opens in a new tab. `shown` is called when its size is known. */
export function picture(url, shown = () => {}) {
  const image = h("img", { alt: "The picture you attached" });
  image.addEventListener("load", shown);
  image.src = url;
  return newTabLink(url, { class: "picture", title: "Open the picture" }, image);
}

/** The text that was read in a picture, folded: to compare the answer with. */
export function pictureText(text) {
  const shown = /\$/.test(text) ? h("div", { class: "prose" }) : h("pre", { tabindex: "0", "aria-label": "Text in the picture" }, text);
  if (shown.className) renderReply(shown, text, {});  // a page of maths
  return h("details", { class: "read" }, h("summary", {}, icon("chevron"), "Text I read in the picture"),
    h("div", {}, shown, copyButton(() => text, { label: "Copy text" })));
}

// ---------------------------------------------------------------- letters
const filled = new Map();  // what the user typed into a letter's blanks, while this page is open

function letter({ subject, body, blanks, text }, ctx) {
  const values = filled.get(text) ?? {};
  filled.set(text, values);
  const inputs = [];
  const left = () => blanks.filter((b) => !values[b]?.trim()).length;
  const status = h("p", { class: "letter-status" });
  const tell = () => {
    const n = left();
    status.replaceChildren(...(n ? [h("mark", {}, n === 1 ? "1 blank" : `${n} blanks`), " to fill in, right in the text"]
      : blanks.length ? [icon("check"), "Filled in and ready to copy"] : ["Ready to copy"]));
  };
  const copy = copyButton(() => fillBlanks(text, values), { label: "Copy", solid: true,
    after: () => (left() ? `, ${left() === 1 ? "1 blank" : `${left()} blanks`} left` : "") });

  const blank = (label) => {
    if (ctx.live) return h("mark", {}, `[${label}]`);
    const input = h("input", { class: "blank", type: "text", placeholder: label, "aria-label": `Fill in: ${label}`,
      size: Math.max(4, label.length), autocomplete: "off", spellcheck: "false" });
    input.value = values[label] ?? "";
    input.style.setProperty("--n", inputs.length);
    input.addEventListener("input", () => {
      values[label] = input.value;
      for (const [other, name] of inputs) {  // the same blank can appear twice, e.g. [Your Name]
        if (name === label && other !== input) other.value = input.value;
      }
      tell();
    });
    input.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return;
      e.preventDefault();
      const next = inputs.slice(inputs.findIndex(([el]) => el === input) + 1).find(([el]) => !el.value.trim());
      (next?.[0] ?? copy).focus();
    });
    inputs.push([input, label]);
    return input;
  };

  const inner = { ...ctx, blank };
  tell();
  return h("div", { class: "letter", role: "group", "aria-label": "Draft to copy" },
    subject && h("p", { class: "letter-subject" }, h("small", {}, "Subject"), h("strong", {}, inline(subject, inner))),
    h("div", { class: "letter-body" }, body.map((b) => block(b, inner))),
    !ctx.live && h("div", { class: "letter-foot" }, status, copy));
}

function block(b, ctx) {
  switch (b.type) {
    case "h": return heading(b, ctx);
    case "ul": return h("ul", {}, items(b.items, ctx));
    case "ol": return h("ol", { start: b.start }, items(b.items, ctx));
    case "code": return code(b, ctx);
    case "math": return math(b.tex, true);
    case "answer": return answer(b, ctx);
    case "quote": return h("blockquote", {}, b.blocks.map((x) => block(x, ctx)));
    case "table": return table(b, ctx);
    case "note": return h("p", { class: "aside" }, b.caution && icon("alert"), h("span", {}, inline(b.text, ctx)));
    case "sources": return sources(b);
    case "document": return savedDocument(b, ctx);
    case "chat": return foundChat(b, ctx);
    case "letter": return letter(b, ctx);
    default: return h("p", {}, inline(b.text, ctx));
  }
}

/** Fill `el` with what an approval asks. */
export function renderSummary(el, text) {
  el.replaceChildren(...parseSummary(text).map(({ type, text: words }) => {
    if (type === "add") return h("ins", {}, h("b", {}, "New"), h("span", {}, words));
    if (type === "remove") return h("del", {}, h("b", {}, "Old"), h("span", {}, words));
    if (type === "warning") return h("p", { class: "warning" }, icon("alert"), h("strong", {}, words));
    return h("p", {}, words);
  }));
}

/** Fill `el` with a reply. ctx: live (still being written), onOpenChat(id), onChange(document name). */
export function renderReply(el, text, ctx) {
  const blocks = parseReply(text);
  const cited = blocks.find((b) => b.type === "sources")?.items;
  el.replaceChildren(...blocks.map((b) => block(b, { ...ctx, sources: cited })));
  return blocks;
}
