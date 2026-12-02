---
title: Text-to-SQL QLoRA
emoji: 🗃️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: Ask questions about a SQLite database or CSVs, in-browser
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Text-to-SQL QLoRA demo (runs in your browser)

Qwen2.5-Coder-1.5B-Instruct fine-tuned with QLoRA on Spider, as a Q4_K_M GGUF. The model runs in the
browser with [wllama](https://github.com/ngxson/wllama) (llama.cpp compiled to WebAssembly, WebGPU
when available), and SQLite runs with [sql.js](https://github.com/sql-js/sql.js). There is no server:
uploads never leave the visitor's computer.

The prompt and schema text match training (`src/text2sql/data/prompt.py`, `schema.py`). The schema
budget uses a 3-characters-per-token estimate instead of the tokenizer, so wide schemas may lose
sample rows sooner than in the Python service.

Generated SQL must be one SELECT (or WITH), the database is opened with `PRAGMA query_only = ON`,
results are capped at 500 rows, and a query is stopped after 5 seconds. One retry with the SQLite
error message (self-correction), as in the Python service.

Sample data: Chinook (MIT).
