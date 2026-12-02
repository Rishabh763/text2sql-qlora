// In-browser Text-to-SQL demo: wllama (llama.cpp in WebAssembly) + sql.js (SQLite in WebAssembly).
// The prompt and schema text mirror src/text2sql/data/prompt.py and schema.py so the model sees
// the same format it was trained on.
import { Wllama } from "https://cdn.jsdelivr.net/npm/@wllama/wllama@3.6.1/esm/index.js";

const MODEL_URL =
  "https://huggingface.co/Rishabh763/text2sql-qwen2.5-coder-1.5b-spider-gguf/resolve/main/" +
  "text2sql-qwen2.5-coder-1.5b-Q4_K_M.gguf";
const WLLAMA_WASM = "https://cdn.jsdelivr.net/npm/@wllama/wllama@3.6.1/esm/wasm/wllama.wasm";
const SQLJS_BASE = "https://cdnjs.cloudflare.com/ajax/libs/sql.js/1.10.3/";

const SYSTEM_PROMPT =
  "You are a SQLite expert. Given a database schema and a question, " +
  "output exactly one SQLite query and nothing else.";
const MAX_NEW_TOKENS = 256;
const MAX_SCHEMA_TOKENS = 1400;
const SAMPLE_ROWS = 3;
const MAX_VALUE_CHARS = 200;
const SHORT_VALUE_CHARS = 24;
const MAX_ROWS = 500;
const QUERY_TIMEOUT_MS = 5000;
const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
const MAX_QUESTION_CHARS = 1000;
const MAX_ERROR_CHARS = 500;
const MAX_HINT_CHARS = 4000;
const SAMPLE_EXAMPLES = [
  "Which 5 customers spent the most in total?",
  "Which artist has the most albums?",
  "How many customers are there in each country?",
  "What are the 10 longest tracks?",
];

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- SQL text helpers (sqltext.py)

const CLOSERS = { "'": "'", '"': '"', "`": "`", "[": "]" };

function* segments(sql) {
  let i = 0, start = 0;
  const n = sql.length;
  while (i < n) {
    const ch = sql[i];
    let end = null, kind = "";
    if (ch in CLOSERS) {
      const close = sql.indexOf(CLOSERS[ch], i + 1);
      end = close < 0 ? n : close + 1; kind = "quoted";
    } else if (sql.startsWith("--", i)) {
      const close = sql.indexOf("\n", i);
      end = close < 0 ? n : close; kind = "comment";
    } else if (sql.startsWith("/*", i)) {
      const close = sql.indexOf("*/", i + 2);
      end = close < 0 ? n : close + 2; kind = "comment";
    }
    if (end === null) { i += 1; continue; }
    if (start < i) yield ["code", sql.slice(start, i)];
    yield [kind, sql.slice(i, end)];
    i = start = end;
  }
  if (start < n) yield ["code", sql.slice(start)];
}

function stripComments(sql) {
  let out = "";
  for (const [kind, text] of segments(sql)) out += kind === "comment" ? " " : text;
  return out;
}

// Returns [firstStatement, restAfterIt].
function splitFirstStatement(sql) {
  let out = [];
  let consumed = 0;
  for (const [kind, text] of segments(sql)) {
    if (kind === "code" && text.includes(";")) {
      const parts = text.split(";");
      const rest = parts.pop();
      let offset = 0;
      for (const part of parts) {
        offset += part.length + 1;
        const candidate = [...out, part].join("").trim();
        if (stripComments(candidate).trim()) {
          return [candidate, sql.slice(consumed + offset)];
        }
        out = [];
      }
      out.push(rest);
    } else {
      out.push(text);
    }
    consumed += text.length;
  }
  return [out.join("").trim(), ""];
}

const FENCE = /```[ \t]*(?:sqlite3?|sql)?[ \t]*\r?\n?([\s\S]*?)(?:```|$)/i;
const SQL_HEAD = /^\s*(?:SELECT|WITH|VALUES|INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER|PRAGMA|ATTACH|DETACH|EXPLAIN|VACUUM|\(|;|--|\/\*)/i;
const START = /^[ \t]*(?:SELECT|WITH)\b/im;
const LABEL = /^\s*(?:SQL(?:ite)?(?:\s+query)?|Query|Answer)\s*:\s*/i;

function cleanSql(output) {
  let text = output.trim();
  const fence = FENCE.exec(text);
  if (fence && fence[1].trim()) text = fence[1];
  text = text.replace(LABEL, "");
  if (!SQL_HEAD.test(text)) {
    const m = START.exec(text);
    if (m) text = text.slice(m.index);
  }
  return splitFirstStatement(text)[0];
}

const withSemicolon = (sql) => sql.trim().replace(/[;\s]+$/, "") + ";";

// ---------------------------------------------------------------- guard (lexical, plus query_only)

const FORBIDDEN = /\b(ATTACH|DETACH|PRAGMA|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|VACUUM|REINDEX|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|load_extension|readfile|writefile|sqlite_dbpage|dbstat)\b/i;

class GuardError extends Error {}

function guardSql(sql) {
  if (!sql.trim()) throw new GuardError("the model returned no SQL");
  if (sql.includes("\0")) throw new GuardError("NUL bytes are not allowed");
  const [first, rest] = splitFirstStatement(sql);
  if (stripComments(rest).replace(/;/g, "").trim()) {
    throw new GuardError("exactly one statement is allowed");
  }
  const code = [...segments(first)].filter(([k]) => k === "code").map(([, t]) => t).join(" ");
  if (!/^\s*(SELECT|WITH|\()/i.test(stripComments(first))) {
    throw new GuardError("only SELECT queries are allowed");
  }
  const bad = FORBIDDEN.exec(code);
  if (bad) throw new GuardError(`${bad[1].toUpperCase()} is not allowed`);
  return first;
}

// ---------------------------------------------------------------- SQLite worker (sql.js)

const WORKER_SOURCE = `
importScripts(${JSON.stringify(SQLJS_BASE + "sql-wasm.js")});
let db = null;
const ready = initSqlJs({ locateFile: (f) => ${JSON.stringify(SQLJS_BASE)} + f });
function quote(name) { return '"' + String(name).replace(/"/g, '""') + '"'; }
onmessage = async (event) => {
  const { id, op } = event.data;
  try {
    const SQL = await ready;
    if (op === "open") {
      if (db) db.close();
      db = new SQL.Database(new Uint8Array(event.data.bytes));
      db.exec("PRAGMA trusted_schema = OFF");
      db.exec("PRAGMA query_only = ON");
      postMessage({ id, ok: true });
    } else if (op === "query") {
      const stmt = db.prepare(event.data.sql);
      const rows = [];
      let truncated = false;
      try {
        while (stmt.step()) {
          if (rows.length >= event.data.maxRows) { truncated = true; break; }
          rows.push(stmt.get());
        }
        postMessage({ id, ok: true, columns: stmt.getColumnNames(), rows, truncated });
      } finally { stmt.free(); }
    } else if (op === "fromTables") {
      const tmp = new SQL.Database();
      for (const t of event.data.tables) {
        const cols = t.columns.map((c) => quote(c.name) + " " + c.type).join(", ");
        tmp.exec("CREATE TABLE " + quote(t.name) + " (" + cols + ")");
        const marks = t.columns.map(() => "?").join(", ");
        const ins = tmp.prepare("INSERT INTO " + quote(t.name) + " VALUES (" + marks + ")");
        tmp.exec("BEGIN");
        for (const row of t.rows) ins.run(row);
        tmp.exec("COMMIT");
        ins.free();
      }
      const bytes = tmp.export();
      tmp.close();
      postMessage({ id, ok: true, bytes }, [bytes.buffer]);
    }
  } catch (err) {
    postMessage({ id, ok: false, error: String((err && err.message) || err) });
  }
};`;

class SqlRunner {
  constructor() { this.bytes = null; this.nextId = 1; this.spawn(); }

  spawn() {
    const url = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: "text/javascript" }));
    this.worker = new Worker(url);
    this.pending = new Map();
    this.worker.onmessage = (e) => {
      const p = this.pending.get(e.data.id);
      if (!p) return;
      this.pending.delete(e.data.id);
      clearTimeout(p.timer);
      e.data.ok ? p.resolve(e.data) : p.reject(new Error(e.data.error));
    };
  }

  call(message, timeoutMs = 0, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const entry = { resolve, reject, timer: null };
      if (timeoutMs) {
        entry.timer = setTimeout(async () => {
          this.pending.delete(id);
          this.worker.terminate();          // the only way to stop a runaway query
          this.spawn();
          if (this.bytes) await this.call({ op: "open", bytes: this.bytes.slice() }).catch(() => {});
          const err = new Error(`query timed out after ${timeoutMs / 1000} s`);
          err.timeout = true;
          reject(err);
        }, timeoutMs);
      }
      this.pending.set(id, entry);
      this.worker.postMessage({ id, ...message }, transfer);
    });
  }

  async open(bytes) {
    this.bytes = bytes;
    await this.call({ op: "open", bytes: bytes.slice() });
  }

  query(sql, maxRows = MAX_ROWS, timeoutMs = QUERY_TIMEOUT_MS) {
    return this.call({ op: "query", sql, maxRows }, timeoutMs);
  }

  async fromTables(tables) {
    const res = await this.call({ op: "fromTables", tables });
    return res.bytes;
  }
}

// ---------------------------------------------------------------- schema text (schema.py)

const quoteIdent = (name) => '"' + String(name).replace(/"/g, '""') + '"';

function compactDdl(ddl) {
  const lines = stripComments(ddl).split(/\r?\n/).map((ln) => ln.replace(/[ \t]+/g, " ").trim());
  return lines.filter(Boolean).join("\n").replace(/;+$/, "") + ";";
}

// Python's repr/str of a float: shortest round-trip digits, ".0" on integral values, and
// exponent notation outside 1e-4 <= |x| < 1e16 with a sign and at least two exponent digits.
function pyFloat(x) {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const [mantissa, expText] = x.toExponential().split("e");
  const exp = Number(expText);
  if (exp >= -4 && exp < 16) {
    const s = x.toFixed(Math.max(0, mantissa.replace(/^-?\d\.?/, "").length - exp));
    return /[.]/.test(s) ? s : s + ".0";
  }
  const sign = exp < 0 ? "-" : "+";
  return `${mantissa}e${sign}${String(Math.abs(exp)).padStart(2, "0")}`;
}

function formatValue(value, limit) {
  if (value === null || value === undefined) return "NULL";
  if (value instanceof Uint8Array) return "<blob>";
  const text = String(value).replace(/\s+/g, " ").replace(/\*\//g, "* /");
  return text.length <= limit ? text : text.slice(0, limit - 3) + "...";
}

async function readTables(runner) {
  const res = await runner.query(
    "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL " +
      "AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY rowid", 10000, 30000);
  const tables = [];
  for (const [name, ddl] of res.rows) {
    let columns = [], rows = [];
    try {
      // typeof() tells REAL from INTEGER, so 4.0 prints as "4.0" like Python's str(), not "4".
      const table = quoteIdent(name);
      columns = (await runner.query(`SELECT * FROM ${table} LIMIT 0`, 0, 30000)).columns;
      const types = columns.map((_, i) => `typeof(${quoteIdent(columns[i])})`).join(", ");
      const sample = await runner.query(
        `SELECT ${types}, * FROM ${table} LIMIT ${SAMPLE_ROWS}`, SAMPLE_ROWS, 30000);
      const n = columns.length;
      rows = sample.rows.map((row) => row.slice(n).map((v, i) =>
        row[i] === "real" && typeof v === "number" ? pyFloat(v) : v));
    } catch (err) {
      console.warn("no sample rows for", name, err);
    }
    tables.push({ name, ddl: compactDdl(ddl), columns, rows });
  }
  return tables;
}

const LONG_LITERAL = new RegExp(`'(?:[^']|''){${SHORT_VALUE_CHARS},}'`, "g");

function render(tables, nRows, valueChars, shortenDdl = false) {
  return tables.map(({ name, ddl, columns, rows }) => {
    let block = shortenDdl
      ? ddl.replace(LONG_LITERAL, (m) => m.slice(0, SHORT_VALUE_CHARS - 4) + "...'")
      : ddl;
    const shown = rows.slice(0, nRows);
    if (shown.length) {
      const lines = [columns.map((c) => c.replace(/\*\//g, "* /")).join(" | ")];
      for (const row of shown) lines.push(row.map((v) => formatValue(v, valueChars)).join(" | "));
      const safe = name.replace(/\*\//g, "* /");
      block += "\n" + [`/* ${shown.length} sample row(s) from ${safe}:`, ...lines, "*/"].join("\n");
    }
    return block;
  }).join("\n\n");
}

// Without the tokenizer, over-estimate at 3 characters per token (as schema.py does).
const countTokens = (text) => Math.floor((text.length + 2) / 3);

function serializeSchema(tables, maxTokens = MAX_SCHEMA_TOKENS) {
  let text = render(tables, SAMPLE_ROWS, MAX_VALUE_CHARS);
  const steps = [];
  for (let n = SAMPLE_ROWS - 1; n >= 1; n--) steps.push([n, MAX_VALUE_CHARS, false]);
  steps.push([Math.min(1, SAMPLE_ROWS), SHORT_VALUE_CHARS, false], [0, 0, false], [0, 0, true]);
  for (const step of steps) {
    if (countTokens(text) <= maxTokens) break;
    text = render(tables, ...step);
  }
  return text;
}

// ---------------------------------------------------------------- CSV upload (db_loader.py)

const KEYWORDS = new Set(("abort action add after all alter analyze and as asc attach autoincrement " +
  "before begin between by cascade case cast check collate column commit conflict constraint create " +
  "cross current_date current_time current_timestamp database default deferrable deferred delete desc " +
  "detach distinct drop each else end escape except exclusive exists explain fail for foreign from full " +
  "glob group having if ignore immediate in index indexed initially inner insert instead intersect into " +
  "is isnull join key left like limit match natural no not notnull null of offset on or order outer plan " +
  "pragma primary query raise recursive references regexp reindex release rename replace restrict right " +
  "rollback row savepoint select set table temp temporary then to transaction trigger union unique " +
  "update using vacuum values view virtual when where with without").split(" "));

function sanitizeIdentifier(name, fallback) {
  let text = String(name).toLowerCase().replace(/[^0-9a-z]+/g, "_").replace(/^_+|_+$/g, "")
    .slice(0, 60).replace(/_+$/, "");
  if (!text) text = fallback;
  if (/^[0-9]/.test(text) || text.startsWith("sqlite")) {
    text = fallback.startsWith("table") ? `t_${text}` : `c_${text}`;
  }
  return KEYWORDS.has(text) ? `${text}_` : text;
}

function uniqueNames(names, fallback) {
  const used = new Set();
  return names.map((name, i) => {
    const base = sanitizeIdentifier(name, `${fallback}_${i + 1}`);
    let candidate = base, n = 2;
    while (used.has(candidate)) candidate = `${base.replace(/_+$/, "")}_${n++}`;
    used.add(candidate);
    return candidate;
  });
}

const INT_RE = /^[+-]?\d+$/;
const NUM_RE = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

function csvToTable(fileName, text, tableName) {
  const parsed = Papa.parse(text.replace(/^﻿/, ""), { skipEmptyLines: true });
  if (!parsed.data.length) throw new Error(`${fileName}: the file is empty`);
  const header = parsed.data[0];
  const body = parsed.data.slice(1);
  const names = uniqueNames(header, "column");
  const types = names.map((_, j) => {
    let allInt = true, allNum = true, any = false;
    for (const row of body) {
      const v = (row[j] ?? "").trim();
      if (!v) continue;
      any = true;
      if (!INT_RE.test(v) || !Number.isSafeInteger(Number(v))) allInt = false;
      if (!NUM_RE.test(v)) { allNum = false; break; }
    }
    return !any ? "TEXT" : allInt ? "INTEGER" : allNum ? "REAL" : "TEXT";
  });
  const rows = body.map((row) => names.map((_, j) => {
    const v = (row[j] ?? "").trim();
    if (!v) return null;
    return types[j] === "TEXT" ? row[j] : Number(v);
  }));
  return { name: tableName, columns: names.map((n, j) => ({ name: n, type: types[j] })), rows };
}

// ---------------------------------------------------------------- model

let wllama = null;
let busy = false;
function chatMessages(schema, question) {
  return [
    { role: "system", content: SYSTEM_PROMPT },
    { role: "user", content: `### Schema\n${schema}\n### Question\n${question}` },
  ];
}

async function generate(messages) {
  const res = await wllama.createChatCompletion({
    messages,
    max_tokens: MAX_NEW_TOKENS,
    temperature: 0, temp: 0, top_k: 1, top_p: 1, min_p: 0, penalty_repeat: 1.0,
  });
  return res.choices[0].message.content || "";
}

async function loadModel() {
  const btn = $("load-btn"), status = $("model-status"), bar = $("model-progress");
  btn.disabled = true;
  bar.hidden = false;
  status.textContent = "Downloading…";
  const progressCallback = ({ loaded, total }) => {
    if (total) {
      bar.value = Math.round((loaded / total) * 100);
      status.textContent = `Downloading… ${(loaded / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`;
    }
  };
  try {
    // WebGPU when the browser has it (about 10x faster than WebAssembly on CPU here), else CPU.
    // Different backends round differently, so greedy decoding can produce a different query
    // for the same question on different devices.
    wllama = new Wllama({ default: WLLAMA_WASM });
    try {
      await wllama.loadModelFromUrl(MODEL_URL, { n_ctx: 4096, progressCallback });
    } catch (gpuErr) {
      console.warn("load failed, retrying on CPU only", gpuErr);
      status.textContent = "Retrying on CPU…";
      await wllama.exit().catch(() => {});
      wllama = new Wllama({ default: WLLAMA_WASM });
      await wllama.loadModelFromUrl(MODEL_URL, { n_ctx: 4096, n_gpu_layers: 0, progressCallback });
    }
    bar.hidden = true;
    const threads = wllama.isMultithread() ? `${wllama.getNumThreads()} threads` : "1 thread";
    const mode = wllama.isSupportWebGPU() ? `WebGPU, ${threads}` : `CPU only, ${threads}, slow`;
    status.innerHTML = `<span class="ok">Model ready</span> (${mode})`;
    updateAskButton();
  } catch (err) {
    console.error(err);
    wllama = null;
    bar.hidden = true;
    status.innerHTML = "";
    const e = document.createElement("span");
    e.className = "error";
    e.textContent = `Could not load the model: ${err.message || err}`;
    status.appendChild(e);
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------- database selection

const runner = new SqlRunner();
let schemaText = null;
let schemaHint = ""; // "table(col, ...)" per line, for retries after "no such table/column"

async function useDatabase(bytes, label) {
  const status = $("db-status");
  status.textContent = "Reading schema…";
  schemaText = null;
  updateAskButton();
  await runner.open(bytes);
  const tables = await readTables(runner);
  if (!tables.length) throw new Error("the database contains no tables");
  const schema = serializeSchema(tables);
  if (countTokens(schema) > 2 * MAX_SCHEMA_TOKENS) {
    throw new Error("this database schema is too large for the model");
  }
  schemaText = schema;
  schemaHint = tables.map((t) => `${t.name}(${t.columns.join(", ")})`).join("\n");
  $("schema").textContent = serializeSchema(tables, 4000);
  status.textContent = `${label}: ${tables.length} table(s).`;
  updateAskButton();
}

function showExamples(list) {
  const box = $("examples");
  box.innerHTML = "";
  for (const q of list) {
    const b = document.createElement("button");
    b.textContent = q;
    b.onclick = () => { $("question").value = q; };
    box.appendChild(b);
  }
}

async function useSample() {
  try {
    const res = await fetch("chinook.sqlite");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await useDatabase(new Uint8Array(await res.arrayBuffer()), "Chinook sample");
    showExamples(SAMPLE_EXAMPLES);
  } catch (err) {
    showDbError(err);
  }
}

function showDbError(err) {
  const status = $("db-status");
  status.innerHTML = "";
  const e = document.createElement("span");
  e.className = "error";
  e.textContent = String(err.message || err);
  status.appendChild(e);
}

async function useUpload(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  try {
    const total = files.reduce((s, f) => s + f.size, 0);
    if (total > MAX_UPLOAD_BYTES) throw new Error("the upload is larger than 50 MB");
    if (files.some((f) => f.size === 0)) throw new Error("one of the files is empty");
    const csvs = files.filter((f) => /\.csv$/i.test(f.name));
    if (csvs.length === files.length) {
      const names = uniqueNames(csvs.map((f) => f.name.replace(/\.[^.]+$/, "")), "table");
      const tables = [];
      for (let i = 0; i < csvs.length; i++) {
        tables.push(csvToTable(csvs[i].name, await csvs[i].text(), names[i]));
      }
      await useDatabase(await runner.fromTables(tables), `${csvs.length} CSV file(s)`);
    } else if (files.length === 1) {
      const bytes = new Uint8Array(await files[0].arrayBuffer());
      const magic = new TextDecoder().decode(bytes.slice(0, 16));
      if (magic !== "SQLite format 3\0") throw new Error("not a SQLite 3 database (bad file header)");
      await useDatabase(bytes, files[0].name);
    } else {
      throw new Error("upload one SQLite file, or only CSV files");
    }
    showExamples([]);
  } catch (err) {
    showDbError(err);
  }
}

// ---------------------------------------------------------------- ask

function updateAskButton() {
  $("ask-btn").disabled = busy || !wllama || !schemaText;
  const hint = !wllama ? "Load the model first." : !schemaText ? "Pick a database first." : "";
  if (!busy) $("ask-status").textContent = hint;
}

// Mirrors correction_messages() in src/text2sql/infer/self_correct.py.
function correctionText(error) {
  const names = /no such (table|column)/i.test(error) && schemaHint
    ? `The database has only these tables and columns:\n${schemaHint.slice(0, MAX_HINT_CHARS)}\n`
    : "";
  return `The query failed with this SQLite error:\n${error.slice(0, MAX_ERROR_CHARS)}\n` +
    names + "Output exactly one corrected SQLite query and nothing else.";
}

async function attempt(sql) {
  const safe = guardSql(sql);
  const res = await runner.query(safe);
  return { safe, ...res };
}

async function ask() {
  const question = $("question").value.trim();
  if (!question || question.length > MAX_QUESTION_CHARS) {
    $("ask-status").textContent = `Question must be 1 to ${MAX_QUESTION_CHARS} characters.`;
    return;
  }
  busy = true;
  updateAskButton();
  const status = $("ask-status");
  status.textContent = "Writing SQL…";
  $("result-section").hidden = true;
  const start = performance.now();
  const messages = chatMessages(schemaText, question);
  let sql = "";
  let corrected = false;
  try {
    sql = cleanSql(await generate(messages));
    let result;
    try {
      status.textContent = "Running…";
      result = await attempt(sql);
    } catch (first) {
      if (first instanceof GuardError || first.timeout) throw first;
      status.textContent = "SQL failed, asking the model to fix it…";
      const retry = [
        ...messages,
        { role: "assistant", content: withSemicolon(sql) },
        { role: "user", content: correctionText(String(first.message)) },
      ];
      sql = cleanSql(await generate(retry));
      corrected = true;
      result = await attempt(sql);
    }
    showResult(result.safe, result, corrected, performance.now() - start);
  } catch (err) {
    showFailure(sql, err, corrected, performance.now() - start);
  } finally {
    busy = false;
    status.textContent = "";
    updateAskButton();
  }
}

function showResult(sql, { columns, rows, truncated }, corrected, ms) {
  $("result-section").hidden = false;
  $("sql").textContent = sql;
  $("result-error").hidden = true;
  const notes = [`${rows.length}${truncated ? "+" : ""} row(s)`, `${(ms / 1000).toFixed(1)} s`];
  if (truncated) notes.push(`showing the first ${MAX_ROWS}`);
  if (corrected) notes.push("fixed after one SQL error");
  $("result-meta").textContent = notes.join(" · ");
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  for (const c of columns) { const th = document.createElement("th"); th.textContent = c; head.appendChild(th); }
  const body = table.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const v of row) {
      const td = tr.insertCell();
      if (typeof v === "number") td.className = "num";
      td.textContent = v === null ? "NULL" : v instanceof Uint8Array ? "<blob>" : String(v);
    }
  }
  const wrap = $("table-wrap");
  wrap.innerHTML = "";
  wrap.hidden = false;
  wrap.appendChild(table);
}

function showFailure(sql, err, corrected, ms) {
  $("result-section").hidden = false;
  $("sql").textContent = sql || "(no SQL)";
  $("result-meta").textContent = `${(ms / 1000).toFixed(1)} s` + (corrected ? " · failed again after one retry" : "");
  const e = $("result-error");
  e.hidden = false;
  e.textContent = String(err.message || err);
  $("table-wrap").hidden = true;
}

// ---------------------------------------------------------------- wire up

$("load-btn").onclick = loadModel;
$("sample-btn").onclick = useSample;
$("file-input").onchange = (e) => useUpload(e.target.files);
$("ask-btn").onclick = ask;
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && !$("ask-btn").disabled) ask();
});
updateAskButton();
useSample();

// Test hooks (used by the local check script; harmless in production).
window.__t2s = { correctionText, cleanSql, guardSql, serializeSchema, readTables, runner, csvToTable, uniqueNames };
