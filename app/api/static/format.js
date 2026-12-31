// How a reply is read: plain text in, a list of blocks out. No DOM here (render.js builds the
// page from the blocks, as text, never as HTML), so tests/test_web_format.py can run it in Node.

// ---------------------------------------------------------------- inside a line
const INLINE = new RegExp([
  /`([^`\n]+)`/, /\$\$([^$]+)\$\$/, /\\\[(.+?)\\\]/, /\\\((.+?)\\\)/, /(?<!\$)\$(?!\$)([^$\n]+?)\$(?![\d$])/,
  /\*\*((?:[^*\n]|\*(?!\*))+)\*\*/, /(?<![\w*])\*(?![\s*])([^*\n]+?)(?<!\s)\*(?![\w*])/,
  /(https?:\/\/[^\s<>"]+)/, /\[(\d{1,2})\]/, /\[([^\[\]\n]{2,60})\](?!\()/,
].map((r) => r.source).join("|"), "g");

/** Between two $ signs: a formula, or money ("$5 and the other $10")? The same rule as is_formula in plain_math.py. */
function isFormula(inside) {
  if (/^\s/.test(inside) !== /\s$/.test(inside)) return /[\\^_=]/.test(inside);
  inside = inside.trim();
  return /[\\^_={}<>]|^\p{L}'?$|^[A-Za-z0-9]+\s*[-+*/]\s*[A-Za-z0-9]+$|^[A-Za-z]\([^)]*\)$|^-?\d+(?:\.\d+)?$|^\(.*\)$/u.test(inside);
}

function trimUrl(url) {
  // "https://a.example/x_(1)," -> without the comma; a closing bracket only when it was opened
  for (;;) {
    const last = url.at(-1);
    const unopened = (last === ")" && !url.includes("(")) || (last === "]" && !url.includes("["));
    if (!unopened && !".,;:!?'\"".includes(last)) return url;
    url = url.slice(0, -1);
  }
}

/** Text, **bold**, *italic*, `code`, formulas, web links, [1] citations and, in letters, [blanks to fill in]. */
export function parseInline(text, { blanks = false } = {}) {
  const parts = [];
  let done = 0;
  const add = (from, part, length) => {
    if (from > done) parts.push({ type: "text", text: text.slice(done, from) });
    parts.push(part);
    done = from + length;
  };
  for (const m of text.matchAll(INLINE)) {
    const [whole, code, block, block2, formula, dollars, bold, italic, link, cite, blank] = m;
    if (code) add(m.index, { type: "code", text: code }, whole.length);
    else if (block ?? block2) add(m.index, { type: "math", tex: tidyTex(block ?? block2), display: true }, whole.length);
    else if (formula) add(m.index, { type: "math", tex: formula.trim(), display: false }, whole.length);
    else if (dollars) {
      if (isFormula(dollars)) add(m.index, { type: "math", tex: dollars.trim(), display: false }, whole.length);
    } else if (bold) add(m.index, { type: "b", text: bold }, whole.length);
    else if (italic) add(m.index, { type: "i", text: italic }, whole.length);
    else if (cite) add(m.index, { type: "cite", n: Number(cite) }, whole.length);
    else if (link) {
      const url = trimUrl(link);
      add(m.index, { type: "link", url }, url.length);
    } else if (blank && blanks) add(m.index, { type: "blank", label: blank }, whole.length);
  }
  if (done < text.length) parts.push({ type: "text", text: text.slice(done) });
  return parts;
}

/** The lines of a calculation are meant as lines, but LaTeX puts them all in one. */
function tidyTex(tex) {
  tex = tex.trim();
  if (/\\begin\{(?:aligned|align|gathered|cases|array|split)/.test(tex)) return tex;
  const outside = tex.replace(/\\begin\{(\w+\*?)\}[\s\S]*?\\end\{\1\}/g, "");
  if (outside.includes("&")) return `\\begin{aligned}\n${tex}\n\\end{aligned}`;
  if (outside.includes("\\\\")) return `\\begin{gathered}\n${tex}\n\\end{gathered}`;
  const lines = tex.split("\n").map((l) => l.trim()).filter(Boolean);
  const whole = (l) => /=|\\(?:Rightarrow|implies|approx|to|rightarrow|le|ge|leq|geq|neq)\b|[<>⇒≈≤≥→]/.test(l) && !/[=+\-*/({,]$/.test(l)
    && !/\\(?:begin|end)\{/.test(l);
  return lines.length > 1 && lines.every(whole) ? inLine(lines) : tex;
}

/** Where a formula has its "=", outside of brackets such as \\sum_{i=1}; -1 for none. */
function equalsAt(tex) {
  for (let i = 0, depth = 0; i < tex.length; i += 1) {
    if (tex[i] === "{") depth += 1;
    else if (tex[i] === "}") depth -= 1;
    else if (tex[i] === "=" && !depth && tex[i - 1] !== "\\") return i;
  }
  return -1;
}

/** The lines of one calculation below each other, in line at the "=". */
function inLine(lines) {
  const at = lines.map(equalsAt);
  const kind = at.every((i) => i >= 0) ? "aligned" : "gathered";
  const shown = kind === "aligned" ? lines.map((l, i) => `${l.slice(0, at[i])}&${l.slice(at[i])}`) : lines;
  return `\\begin{${kind}}\n${shown.join(" \\\\[0.4em]\n")}\n\\end{${kind}}`;
}

/** Formulas right below each other are one calculation: "$$x = 6/2$$ $$x = 3$$". */
function joinFormulas(blocks) {
  const out = [];
  const simple = (b) => b?.type === "math" && !/\\begin\{|\\\\/.test(b.tex) && equalsAt(b.tex) >= 0;
  for (let i = 0; i < blocks.length; ) {
    let end = i;
    while (simple(blocks[end])) end += 1;
    if (end - i > 1) out.push({ type: "math", tex: inLine(blocks.slice(i, end).map((b) => b.tex)) });
    else out.push(blocks[i]);
    i = Math.max(end, i + 1);
  }
  return out;
}

/** A reply as plain text, for pasting where nothing can be formatted. */
export function withoutMarks(text) {
  return text.replace(/^[ \t]*#{1,6}[ \t]+/gm, "").replace(/\*\*([^*\n]+)\*\*/g, "$1").replace(/`([^`\n]+)`/g, "$1")
    .replace(/(?<![\w*])\*(?![\s*])([^*\n]+?)(?<!\s)\*(?![\w*])/g, "$1").replace(/^```.*\n?/gm, "");
}

// ---------------------------------------------------------------- paragraphs, lists, tables
const LIST = { ul: /^\s*[-*•]\s+(\S.*)$/, ol: /^\s*(\d{1,3})[.)]\s+(\S.*)$/ };
const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
const isRule = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line ?? "") && line.includes("|");

const RULE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;  // a line across the page: it only separates

function foundChat(lines) {
  // a search result: 1. "title" (15 December 2026) / My answer: ... / /open chat-1a2b3c4d
  const open = /^\/open ([A-Za-z0-9_-]{1,64})$/.exec(lines.at(-1));
  if (!open) return null;
  const head = /^\d+\. "(.*)" \((\d{1,2} [^)]+)\)$/.exec(lines[0]);
  const answer = lines.find((l) => l.startsWith("My answer: ")) ?? "";
  return { type: "chat", title: head?.[1] ?? "", date: head?.[2] ?? "", answer: answer.slice(11), id: open[1] };
}

const STEP = /^\**\s*Step (\d{1,2})\s*[:.)\u2013-]\s*(.+?)\s*:?\s*\**\s*:?$/i;
const ANSWER = /^\*\*((?:final\s+)?(?:answer|result)|उत्तर|సమాధానం|జవాబు)\s*:?\s*\*\*\s*(:?)\s*/i;
const indentOf = (line) => /^\s*/.exec(line.replace(/\t/g, "    "))[0].length;

function heading(text, level) {
  text = text.replace(/\*\*/g, "").replace(/\s+#+$/, "").replace(/\s*:\s*$/, "").trim();  // a heading is bold already
  const step = STEP.exec(text);
  if (step) return { type: "h", level, step: Number(step[1]), text: step[2] };
  const number = /^(\d{1,2})[.)]\s+(\S.*)$/.exec(text);
  return number ? { type: "h", level, number: Number(number[1]), text: number[2] } : { type: "h", level, text };
}

/** The lines from `i` up to the end of a formula, or null when it has no end. */
function mathBlock(lines, i) {
  const open = /^\s*(\$\$|\\\[)/.exec(lines[i])?.[1];
  if (!open) return null;
  const close = open === "$$" ? "$$" : "\\]";
  let tex = lines[i].trim().slice(2);
  for (let end = i; ; ) {
    const at = tex.indexOf(close);
    if (at >= 0) return { tex: tidyTex(tex.slice(0, at)), rest: tex.slice(at + 2).trim(), end: end + 1 };
    end += 1;
    if (end >= lines.length) return null;
    tex += `\n${lines[end]}`;
  }
}

/** A list with everything that belongs to its items: more lines, formulas, lists inside the list. */
function list(lines, i, kind) {
  const base = indentOf(lines[i]);
  const block = { type: kind, ...(kind === "ol" && { start: Number(LIST.ol.exec(lines[i])[1]) }), items: [] };
  const isItem = (line) => LIST[kind].test(line) && indentOf(line) <= base + 1;
  while (i < lines.length && isItem(lines[i])) {
    const content = [LIST[kind].exec(lines[i]).at(-1)];
    for (i += 1; i < lines.length && !isItem(lines[i]); i += 1) {
      const line = lines[i];
      if (line.trim()) {
        // after an empty line, or for another kind of block, only what is indented belongs to the item
        const after = !lines[i - 1].trim();
        const other = LIST.ul.test(line) || LIST.ol.test(line) || /^\s*(?:#{1,6}\s|```|\$\$|\\\[|\|)/.test(line);
        if ((after || other) && indentOf(line) <= base) break;
      } else {
        const next = lines.slice(i).find((l) => l.trim());
        if (!next || (indentOf(next) <= base && !isItem(next))) break;
      }
      content.push(line);
    }
    const depth = Math.min(...content.slice(1).filter((l) => l.trim()).map(indentOf), 9);
    const blocks = parseBlocks([content[0], ...content.slice(1).map((l) => l.replace(/\t/g, "    ").slice(Math.min(depth, indentOf(l))))].join("\n"));
    const first = blocks[0]?.type === "p" ? blocks.shift().text : "";
    block.items.push({ text: first, blocks });
  }
  return [block, i];
}

function parseBlocks(text) {
  const lines = text.split("\n");
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim() || RULE.test(line)) { i += 1; continue; }
    const fence = /^\s*```\s*([\w+#.-]*)/.exec(line);
    if (fence) {
      const code = [];
      const depth = indentOf(line);
      for (i += 1; i < lines.length && !/^\s*```/.test(lines[i]); i += 1) code.push(lines[i].slice(Math.min(depth, indentOf(lines[i]))));
      i += 1;
      blocks.push({ type: "code", lang: fence[1], text: code.join("\n") });
      continue;
    }
    const math = mathBlock(lines, i);
    if (math) {
      blocks.push({ type: "math", tex: math.tex });
      i = math.end;
      if (math.rest) lines.splice(i, 0, math.rest);
      continue;
    }
    if (/^\s*(?:\$\$|\\\[)\s*$/.test(line)) { i += 1; continue; }  // a formula that was cut off: its text stays
    const head = /^\s{0,3}(#{1,6})\s+(\S.*)$/.exec(line);
    if (head) { blocks.push(heading(head[2].trim(), Math.min(4, Math.max(2, head[1].length)))); i += 1; continue; }
    if (line.includes("|") && isRule(lines[i + 1])) {
      const rows = [];
      const head = cells(line);
      for (i += 2; i < lines.length && lines[i].includes("|"); i += 1) rows.push(cells(lines[i]));
      blocks.push({ type: "table", head, rows });
      continue;
    }
    if (/^\s*>\s?/.test(line)) {
      const quote = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i += 1) quote.push(lines[i].replace(/^\s*>\s?/, ""));
      blocks.push({ type: "quote", blocks: parseBlocks(quote.join("\n")) });
      continue;
    }
    let end = i;
    while (end < lines.length && lines[end].trim()) end += 1;
    const chat = foundChat(lines.slice(i, end).map((l) => l.trim()));
    if (chat) { blocks.push(chat); i = end; continue; }
    const kind = LIST.ol.test(line) ? "ol" : LIST.ul.test(line) ? "ul" : "";
    if (kind) {
      const [block, next] = list(lines, i, kind);
      blocks.push(block);
      i = next;
      continue;
    }
    // a line that is only bold, or "Step 2: Solve it", is a heading
    if ((/^\s*\*\*[^*]{2,90}\*\*:?\s*$/.test(line) && !ANSWER.test(line.trim())) || (STEP.test(line.trim()) && line.trim().length <= 90 && !/[.!?]$/.test(line.trim()))) {
      blocks.push(heading(line.trim().replace(/:$/, ""), STEP.test(line.trim()) ? 2 : 3));
      i += 1;
      continue;
    }
    const start = i;
    const special = (l) => LIST.ul.test(l) || LIST.ol.test(l) || /^\s{0,3}#{1,6}\s+\S/.test(l) || /^\s*(?:```|\$\$|\\\[|>)/.test(l) || ANSWER.test(l.trim())
      || (STEP.test(l.trim()) && l.trim().length <= 90 && !/[.!?]$/.test(l.trim()));
    for (i += 1; i < end && !special(lines[i]) && !isRule(lines[i + 1]); i += 1);
    const said = lines.slice(start, i).map((l) => l.replace(/\s+$/, "")).join("\n").trim();
    const formulas = said.split("\n").map((l) => /^\$([^$]+)\$$/.exec(l.trim())?.[1].trim());
    if (formulas.every((f) => f && isFormula(f) && equalsAt(f) >= 0)) {
      blocks.push({ type: "math", tex: formulas.length > 1 ? inLine(formulas) : formulas[0] });
      continue;
    }
    const answer = ANSWER.exec(said);
    const worked = blocks.some((b) => ["h", "math", "ol", "table"].includes(b.type));  // one fact needs no box
    if (answer && worked && (answer[2] || /:\s*\*\*/.test(answer[0]))) {
      const label = answer[1].charAt(0).toUpperCase() + answer[1].slice(1).toLowerCase();
      const block = { type: "answer", label, text: said.slice(answer[0].length), blocks: [] };
      while (i < lines.length && !lines[i].trim()) i += 1;
      const result = mathBlock(lines, i);
      if (result && !block.text) {
        block.blocks.push({ type: "math", tex: result.tex });
        i = result.end;
      }
      blocks.push(block);
      continue;
    }
    blocks.push({ type: "p", text: said });
  }
  return joinFormulas(blocks);
}

// ---------------------------------------------------------------- letters
const SUBJECT = /^\**(?:Subject|विषय|విషయం)\**\s*:\**\s*(.+?)\**$/im;
const GREETING = new RegExp("^(?:To,?|(?:Dear|Respected|Hi|Hello)\\b[^\\n]*[,:]|(?:आदरणीय|प्रिय|महोदय|श्रीमान|माननीय|"
  + "ప్రియమైన|గౌరవనీయ)[^\\n]*)$", "m");
const BLANK = /\[(?!\d+\])([^\[\]\n]{2,60})\](?!\()/g;

function parseLetter(text) {
  const subject = SUBJECT.exec(text);
  const greeting = GREETING.exec(text);
  const blanksIn = (part) => [...new Set([...part.matchAll(BLANK)].map((m) => m[1]))];
  if (!subject && !(greeting && blanksIn(text).length)) return null;
  const start = Math.min(subject?.index ?? Infinity, greeting?.index ?? Infinity);
  // "--- letter --- You can replace [Name] with ...": the advice is not part of the letter
  const [letter, ...after] = text.slice(start).split(/\n\s*(?:-{3,}|\*{3,})\s*(?:\n|$)|\n\s*\n(?=[*_(]*Note:)/).map((part) => part.trim());
  const first = subject?.index === start;  // "To, ... Subject: ..." keeps its own order
  const body = first ? letter.slice(subject[0].length) : letter;
  if (!body.trim()) return null;
  return [...parseBlocks(text.slice(0, start)),
    { type: "letter", subject: first ? subject[1] : "", body: parseBlocks(body), blanks: blanksIn(letter), text: letter },
    ...parseBlocks(after.join("\n\n"))];
}

/** The letter for copying, without Markdown stars: blanks the user filled in are replaced, the
 *  others stay as [they were]. */
export function fillBlanks(text, values) {
  return text.replace(/\*\*([^*\n]+)\*\*/g, "$1").replace(BLANK, (whole, label) => values[label]?.trim() || whole);
}

// ---------------------------------------------------------------- the assistant's fixed texts
const SAVED = /^(Saved|Updated) (.+?) \((PDF|DOCX|XLSX|MD|TXT), ([\d.]+ [KMGT]?B)\)\.\s*([\s\S]*)$/;
const SOURCE = /^\[(\d+)\] (.*?)(?: \(([^()]*\d{4}[^()]*)\))? - (https?:\/\/\S+)$/;
const NOTE = /^\(([\s\S]+)\)$/;

function parseSaved(text) {
  const m = SAVED.exec(text);
  if (!m) return null;
  const [, verb, shown, kind, size, rest] = m;
  const place = /(?:^|\/)((?:pdfs|docs|spreadsheets|mds|texts)\/[^/]+)$/.exec(shown);
  const name = shown.split("/").at(-1);
  return [{ type: "document", verb, name, kind: kind.toLowerCase(), size, shown, path: place?.[1] ?? name },
    ...(rest.trim() ? [{ type: "note", text: rest.trim() }] : [])];
}

function siteOf(url) {
  try { return new URL(url).hostname.replace(/^www\./, ""); } catch { return ""; }
}

function parseSources(text) {
  const items = [], notes = [];
  for (const line of text.split("\n").map((l) => l.trim()).filter(Boolean)) {
    const m = SOURCE.exec(line);
    if (m) items.push({ n: Number(m[1]), title: m[2], when: m[3] ?? "", url: m[4], site: siteOf(m[4]) });
    else notes.push({ type: "note", caution: true, text: NOTE.exec(line)?.[1] ?? line });
  }
  return [...(items.length ? [{ type: "sources", items }] : []), ...notes];
}

// The app's notes below an answer about a picture (NOTE_STARTS in app/tools/pictures.py)
const PICTURE_NOTE = /^\((?:I can't check a program in|This program has a mistake|I can't find this in the program|The program got too long|I left out a part|The text in this picture is|Please compare the formulas|I can't check names|I used only the text|This picture contains|To make a file of this)[\s\S]*\)$/;

/** The blocks of one reply, in order. */
export function parseReply(text) {
  text = text.trim();
  const saved = parseSaved(text);
  if (saved) return saved;
  const notes = [];
  for (let parts = text.split("\n\n"); parts.length > 1 && PICTURE_NOTE.test(parts.at(-1)); parts = text.split("\n\n")) {
    notes.unshift({ type: "note", caution: true, text: parts.at(-1).slice(1, -1) });
    text = parts.slice(0, -1).join("\n\n").trim();
  }
  const [, main, sources] = /^([\s\S]*?)(?:^|\n)Sources:\n([\s\S]+)$/.exec(text) ?? [null, text, ""];
  return [...(parseLetter(main) ?? parseBlocks(main)), ...parseSources(sources), ...notes];
}

/** What an approval asks: the lines that go and come (describe_update in document_agent.py), the
 *  rest as text. "+" and "-" only count under the preview heading: other approvals have lists. */
export function parseSummary(text) {
  let preview = false;
  return text.split("\n").filter((l) => l.trim()).map((line) => {
    if (/^\s*Preview of the changes/.test(line)) {
      preview = true;
      return { type: "text", text: "What changes:" };
    }
    const change = preview && /^ {4}([+-])(.*)$/.exec(line);
    if (change) return { type: change[1] === "+" ? "add" : "remove", text: change[2].replace(/^#{1,6}\s+/, "") };
    const warning = /^\s*WARNING: (.*)$/.exec(line);
    if (warning) return { type: "warning", text: warning[1].charAt(0).toUpperCase() + warning[1].slice(1) };
    return { type: "text", text: line.trim() };
  });
}

// ---------------------------------------------------------------- dates
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
  "October", "November", "December"];
const midnight = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate());

/** "Today", "Yesterday", "This week", "December", "November 2025". */
export function dayGroup(iso, now = undefined) {
  const day = midnight(new Date(iso));
  const today = midnight(now ? new Date(now) : new Date());
  const days = Math.round((today - day) / 86_400_000);
  if (days <= 0) return "Today";
  if (days === 1) return "Yesterday";
  if (days < 7) return "This week";
  const month = MONTHS[day.getMonth()];
  return day.getFullYear() === today.getFullYear() ? month : `${month} ${day.getFullYear()}`;
}

/** "Today, 14:05" or "15 Dec 2026, 14:05". */
export function dateWords(iso, now = undefined) {
  const d = new Date(iso);
  const time = `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  const group = dayGroup(iso, now);
  const day = ["Today", "Yesterday"].includes(group) ? group
    : `${d.getDate()} ${MONTHS[d.getMonth()].slice(0, 3)} ${d.getFullYear()}`;
  return `${day}, ${time}`;
}

// ---------------------------------------------------------------- the activity list
const fileName = (e) => String(e.path ?? "").split("/").at(-1);
const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
/** "update ~/assistant_workspace/generated_documents/docs/report.docx" -> "report.docx" */
const planned = (title) => (/^update .*\//.test(title ?? "") ? title.split("/").at(-1) : title);

const EVENTS = {
  approved: ["You approved a change", (e) => planned(e.title), "approval"],
  rejected: ["You declined a change", (e) => planned(e.title) ?? (e.tool === "memory_forget_all" ? "Forget everything" : ""), "approval"],
  denied: ["Refused by the safety rules", (e) => e.reason, "safety"],
  injection_removed: ["Removed text aimed at an AI", (e) => `${count(e.count ?? 1, "sentence")} from ${fileName(e) || "a web page"}`, "safety"],
  unsupported_removed: ["Left out unsupported statements", (e) => `${count(e.count ?? 1, "date or number", "dates or numbers")} found in no source`, "safety"],
  doc_written: ["Saved a new document", fileName, "document"],
  doc_replaced: ["Replaced a document", (e) => `${fileName(e)}, the old version is in the trash`, "document"],
  doc_read: ["Read a document", fileName, "document"],
  doc_opened: ["You opened a document", fileName, "document"],
  doc_sorted: ["Moved a document into its folder", (e) => String(e.dst ?? "").split("/").at(-1), "document"],
  doc_request: ["Understood a document request", (e) => [e.action, e.format].filter(Boolean).join(", "), "document"],
  doc_update_planned: ["Prepared a change for your approval", fileName, "document"],
  doc_handoff: ["Answered in the chat instead of a file", () => "", "document"],
  picture_read: ["Looked at a picture", (e) => (e.words ? `${count(e.words, "word")} of text in it` : "No text found in it"), "picture"],
  research_search: ["Searched the web", (e) => `“${e.query}”, ${count(e.results ?? 0, "result")}`, "web"],
  research_fetch: ["Read a web page", (e) => siteOf(e.url) + (e.ok === false ? `: ${e.error}` : ""), "web"],
  research_answer: ["Answered from the web", (e) => count(e.sources ?? 0, "source"), "web"],
  research_failed: ["Web search failed", (e) => e.error, "web"],
  multi_step_plan: ["Planned the steps", (e) => [e.steps].flat().filter(Boolean).join(", then "), "document"],
  clock: ["Answered from the clock", (e) => e.place, "other"],
  memory_saved: ["Saved a fact you asked for", (e) => count(e.count ?? 1, "fact"), "memory"],
  memory_forgotten: ["Forgot saved facts", (e) => count(e.count ?? 1, "fact"), "memory"],
  memory_refused: ["Didn't save a password or code", () => "", "safety"],
  chat_search: ["Searched your old conversations", (e) => `${e.found ?? 0} found`, "memory"],
  chat_deleted: ["Deleted a conversation", () => "", "memory"],
  voice_input: ["Heard a spoken message", (e) => `${e.seconds ?? "?"} seconds`, "other"],
};

/** One audit entry in plain words. A new event name still reads well: "New thing", a: 1. */
export function describeEvent(e) {
  const [title, detail, kind] = EVENTS[e.event] ?? [];
  if (title) return { title, detail: String(detail(e) ?? ""), kind, known: true };
  const words = String(e.event ?? "").replaceAll("_", " ");
  const rest = Object.entries(e).filter(([k]) => !["ts", "event", "thread_id"].includes(k))
    .map(([k, v]) => `${k.replaceAll("_", " ")}: ${typeof v === "object" ? JSON.stringify(v) : v}`);
  return { title: words.charAt(0).toUpperCase() + words.slice(1), detail: rest.join(", "), kind: "other", known: false };
}

// ---------------------------------------------------------------- code in colours
const C_WORDS = `abstract as async await auto bool boolean break byte case catch chan char class const constexpr continue debugger default defer
  delete do double else enum export extends extern false final finally float fn for foreach from func function go goto if impl implements import in
  inline instanceof int interface internal is let long loop make map match mod module mut namespace new nil null nullptr object of operator
  out override package private protected pub public range readonly ref register return select self short signed sizeof static struct super
  switch synchronized template this throw throws trait transient true try type typedef typeof undefined union unsafe unsigned use using val var
  virtual void volatile when where while yield`;
const PYTHON_WORDS = `and as assert async await break case class continue def del elif else except False finally for from global if import in is
  lambda match None nonlocal not or pass raise return self True try while with yield`;
const SHELL_WORDS = `if then else elif fi for while until do done case esac function in return exit export local readonly sudo echo cd source set unset`;
const SQL_WORDS = `select from where and or not in is null as on join left right inner outer full cross group by order having limit offset insert into
  values update set delete create table view index drop alter add primary key foreign references unique default distinct union all case when
  then else end exists between like asc desc with count sum avg min max int integer varchar text date`;
const listOf = (words) => new Set(words.split(/\s+/));

const END = "(?![^])";  // the end of the whole text: a comment or a string that is still being written
const HASH = /(?<=^|[\s;)])#.*/.source;
const TEXT = /"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/.source;
const BLOCK = `/\\*[^]*?(?:\\*/|${END})`;
const FAMILIES = {
  c: { comment: `//.*|${BLOCK}`, string: `${TEXT}|${/`(?:\\.|[^`\\])*`/.source}`, words: listOf(C_WORDS), first: /^[ \t]*#[ \t]*[a-z]+/.source },
  python: { comment: HASH, string: `"""[^]*?(?:"""|${END})|'''[^]*?(?:'''|${END})|${TEXT}`, words: listOf(PYTHON_WORDS), first: /^[ \t]*@[\w.]+/.source },
  shell: { comment: HASH, string: TEXT, words: listOf(SHELL_WORDS), first: /\$\{?\w+\}?/.source },
  sql: { comment: `--.*|${BLOCK}`, string: TEXT, words: listOf(SQL_WORDS), anyCase: true },
  html: { comment: `<!--[^]*?(?:-->|${END})`, string: TEXT, words: new Set(), first: /<\/?[A-Za-z][\w:-]*|\/?>/.source },
};
const A_NUMBER = /\b(?:0[xX][\da-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)[uUlLfFn]*\b/.source;
for (const f of Object.values(FAMILIES)) {
  f.pattern = new RegExp([`(?<comment>${f.comment})`, `(?<string>${f.string})`, f.first && `(?<first>${f.first})`, `(?<number>${A_NUMBER})`,
    /(?<word>[A-Za-z_$][\w$]*)/.source].filter(Boolean).join("|"), "gm");
}
const FAMILY_OF = { python: "python", py: "python", bash: "shell", sh: "shell", shell: "shell", zsh: "shell", console: "shell", yaml: "shell", yml: "shell",
  toml: "shell", ini: "shell", dockerfile: "shell", ruby: "shell", r: "shell", perl: "shell", sql: "sql", html: "html", xml: "html", svg: "html" };
const LONGEST = 40_000;  // longer code stays in one colour: it must not slow the page down

/** Code -> [{type, text}] with the types comment, string, number, keyword, name, type and "" (the rest). Together the parts are
 *  the code, character by character. */
export function highlight(code, lang = "") {
  const known = lang.trim().toLowerCase();
  const family = FAMILIES[FAMILY_OF[known] ?? (known || /[{;]\s*$/m.test(code) ? "c" : "python")];
  if (code.length > LONGEST || ["text", "txt", "plaintext", "output"].includes(known)) return code ? [{ type: "", text: code }] : [];
  const parts = [];
  const add = (type, text) => {
    if (!text) return;
    if (parts.at(-1)?.type === type) parts.at(-1).text += text;
    else parts.push({ type, text });
  };
  let at = 0;
  for (const m of code.matchAll(family.pattern)) {
    add("", code.slice(at, m.index));
    at = m.index + m[0].length;
    const { word, first } = m.groups;
    if (word === undefined) add(first ? "keyword" : ["comment", "string", "number"].find((t) => m.groups[t] !== undefined), m[0]);
    else if (family.words.has(family.anyCase ? word.toLowerCase() : word)) add("keyword", word);
    else if (/^\s*\(/.test(code.slice(at, at + 3)) || (family === FAMILIES.html && code[at] === "=")) add("name", word);
    else if (/^[A-Z]\w*[a-z]/.test(word) && family !== FAMILIES.html) add("type", word);
    else add("", word);
  }
  add("", code.slice(at));
  return parts;
}
