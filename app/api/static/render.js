// Builds the page from a reply's blocks (format.js). Everything is inserted as text, never as
// HTML: replies can quote web pages and documents, which must not run code here.
import { fillBlanks, parseInline, parseReply, parseSummary } from "./format.js";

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

// ---------------------------------------------------------------- copy
const timers = new WeakMap();

export function copyButton(getText, { label = "Copy", solid = false, after = () => "" } = {}) {
  const words = h("span", {}, label);
  const button = h("button", { type: "button", class: solid ? "solid copy" : "quiet copy" }, icon("copy"), words);
  button.addEventListener("click", async () => {
    let done = "Copied";
    try {
      await navigator.clipboard.writeText(getText());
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
      case "b": return h("strong", {}, part.text);
      case "code": return h("code", {}, part.text);
      case "link": return newTabLink(part.url, {}, part.url);
      case "blank": return ctx.blank(part.label);
      case "cite": {
        const source = ctx.sources?.find((s) => s.n === part.n);
        return source ? newTabLink(source.url, { class: "cite", title: `${source.title}, ${source.site}`,
          "aria-label": `Source ${part.n}: ${source.title}` }, String(part.n)) : `[${part.n}]`;
      }
      default: return part.text;
    }
  });
}

// ---------------------------------------------------------------- blocks
function table({ head, rows }, ctx) {
  const row = (cells, tag) => h("tr", {}, cells.map((c) => h(tag, {}, inline(c, ctx))));
  return h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Table" },
    h("table", {}, h("thead", {}, row(head, "th")), h("tbody", {}, rows.map((r) => row(r, "td")))));
}

function sources({ items }) {
  return h("section", { class: "sources" }, h("h2", {}, "Sources"),
    h("ol", {}, items.map((s) => h("li", {}, h("span", { class: "cite", "aria-hidden": "true" }, String(s.n)),
      h("span", {}, newTabLink(s.url, {}, s.title || s.site),
        h("small", {}, [s.site, s.when].filter(Boolean).join(", ")))))));
}

export function documentIcon(kind) {
  return h("span", { class: "doc-icon", "data-kind": kind, "aria-hidden": "true" }, kind);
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
  return h("details", { class: "read" }, h("summary", {}, icon("chevron"), "Text I read in the picture"),
    h("div", {}, h("pre", { tabindex: "0", "aria-label": "Text in the picture" }, text), copyButton(() => text, { label: "Copy text" })));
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
    case "h": return h("h2", {}, inline(b.text, ctx));
    case "ul": return h("ul", {}, b.items.map((t) => h("li", {}, inline(t, ctx))));
    case "ol": return h("ol", { start: b.start }, b.items.map((t) => h("li", {}, inline(t, ctx))));
    case "code": return h("pre", { tabindex: "0" }, h("code", {}, b.text));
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
