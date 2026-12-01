---
title: Text-to-SQL QLoRA
emoji: 🗃️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Ask questions about a SQLite database or CSV files
---

# Text-to-SQL QLoRA demo

Qwen2.5-Coder fine-tuned with QLoRA on Spider, running as a Q4_K_M GGUF on CPU.

Space variables: `MODEL_REPO` (a Hub repo with the GGUF) and `MODEL_FILE` (its file name).
Add an `HF_TOKEN` secret only if that repo is private.

Uploads live in a temporary per-session folder, are opened read-only, and are deleted after an
hour of inactivity. Generated SQL is limited to one SELECT, 500 rows and 5 seconds.
