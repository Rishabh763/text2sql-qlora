"""Gradio demo. Runs on a free Hugging Face CPU Space with a GGUF model.

Local run::

    MODEL_PATH=model.gguf python app/gradio_app.py

On a Space this file is ``app.py`` (see ``scripts/deploy_space.py``). The model comes from
``MODEL_PATH`` or from ``MODEL_REPO`` + ``MODEL_FILE``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "src", HERE.parent / "src"):
    if (candidate / "text2sql").is_dir():
        sys.path.insert(0, str(candidate))
sys.path.insert(0, str(HERE))

from samples.download_chinook import ensure_chinook  # noqa: E402

from text2sql.serve.db_loader import MAX_UPLOAD_BYTES, SessionStore, UploadError  # noqa: E402
from text2sql.serve.service import (  # noqa: E402
    MAX_QUESTION_CHARS,
    QueryError,
    QueryService,
    load_default_service,
)
from text2sql.utils import get_logger  # noqa: E402

logger = get_logger("gradio_app")

SAMPLE = "Chinook (digital music store)"
EXAMPLES = [
    "How many tracks are there in each genre?",
    "Which 5 customers spent the most in total?",
    "List the albums by AC/DC.",
    "What is the average track length in minutes per media type?",
]
INTRO = (
    "# Text-to-SQL with QLoRA\n"
    "Ask a question in English about the sample database, or upload a SQLite file or CSVs "
    "(50 MB total). Generated SQL is restricted to one read-only SELECT, 500 rows and "
    "5 seconds. The model can be wrong, so check the SQL before relying on an answer."
)


def build_app(service: QueryService, store: SessionStore, sample_db: Path) -> gr.Blocks:
    """Create the interface."""

    def current_db(session_id: str | None) -> Path:
        if session_id is None:
            return sample_db
        session = store.get(session_id)
        if session is None:
            raise gr.Error("Your upload expired. Please upload it again.")
        return session.db_path

    def on_upload(paths: list[str] | None, old: str | None) -> tuple[str | None, str, str]:
        if old:
            store.delete(old)
        if not paths:
            return None, service.schema_preview(sample_db), f"Using **{SAMPLE}**."
        try:
            session = store.create([(Path(p).name, Path(p)) for p in paths])
        except UploadError as exc:
            schema = service.schema_preview(sample_db)
            return None, schema, f"Upload rejected: {exc}. Using **{SAMPLE}**."
        names = ", ".join(Path(p).name for p in paths)
        return session.session_id, service.schema_preview(session.db_path), f"Using **{names}**."

    def on_sample(old: str | None) -> tuple[None, None, str, str]:
        if old:
            store.delete(old)
        return None, None, service.schema_preview(sample_db), f"Using **{SAMPLE}**."

    def on_ask(question: str, session_id: str | None) -> tuple[str, Any, str]:
        try:
            answer = service.answer(current_db(session_id), question or "")
        except QueryError as exc:
            labels = {"blocked": "Blocked by the SQL guard", "timeout": "Timed out"}
            label = labels.get(exc.kind, "Could not answer")
            return exc.sql, pd.DataFrame(), f"**{label}:** {exc}"
        frame = pd.DataFrame(answer.rows, columns=answer.columns, dtype=object)
        note = f"{len(answer.rows)} row(s) in {answer.latency_ms / 1000:.2f} s"
        if answer.corrected:
            note += " (after one self-correction)"
        return answer.sql, frame, note

    with gr.Blocks(title="Text-to-SQL QLoRA") as demo:
        session_id = gr.State(
            None, time_to_live=3600, delete_callback=lambda s: s and store.delete(s)
        )
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(
                    label="Upload one .sqlite/.db file, or one or more .csv files",
                    file_count="multiple",
                    file_types=[".sqlite", ".sqlite3", ".db", ".csv"],
                    type="filepath",
                )
                sample_button = gr.Button(f"Use sample: {SAMPLE}", size="sm")
                status = gr.Markdown(f"Using **{SAMPLE}**.")
                with gr.Accordion("Schema", open=False):
                    schema = gr.Code(
                        value=service.schema_preview(sample_db),
                        language="sql",
                        show_label=False,
                        interactive=False,
                        max_lines=30,
                    )
            with gr.Column(scale=2):
                question = gr.Textbox(
                    label="Question",
                    placeholder=EXAMPLES[0],
                    max_length=MAX_QUESTION_CHARS,
                    lines=1,
                    max_lines=3,
                )
                ask = gr.Button("Generate SQL and run", variant="primary")
                gr.Examples(EXAMPLES, inputs=question, label="Examples for the sample database")
                sql = gr.Code(label="Generated SQL", language="sql", interactive=False)
                info = gr.Markdown()
                table = gr.Dataframe(label="Results", interactive=False, wrap=True)

        upload.change(on_upload, [upload, session_id], [session_id, schema, status])
        sample_button.click(on_sample, session_id, [session_id, upload, schema, status])
        gr.on(
            [ask.click, question.submit],
            on_ask,
            [question, session_id],
            [sql, table, info],
            concurrency_limit=1,
        )
    return demo


def main() -> None:
    """Launch the demo."""
    demo = build_app(load_default_service(), SessionStore(), ensure_chinook())
    # The host comes from GRADIO_SERVER_NAME (set by Spaces), else Gradio's local default.
    demo.queue(max_size=20).launch(max_file_size=MAX_UPLOAD_BYTES)


if __name__ == "__main__":
    main()
