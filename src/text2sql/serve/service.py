"""Question -> guarded SQL -> rows, shared by the API and the Gradio app."""

from __future__ import annotations

import base64
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from text2sql.data.prompt import build_messages
from text2sql.data.schema import schema_hint, serialize_schema
from text2sql.eval.execute import ExecutorPool
from text2sql.infer.generate import Generator, LlamaCppGenerator
from text2sql.infer.self_correct import Correction, self_correct
from text2sql.serve.guard import MAX_ROWS, GuardError, guard_sql
from text2sql.sqltext import clean_sql
from text2sql.utils import get_logger

logger = get_logger(__name__)

QUERY_TIMEOUT = 5.0
MAX_SCHEMA_TOKENS = 1400
MAX_QUESTION_CHARS = 1000


@dataclass(frozen=True)
class QueryAnswer:
    """A successful answer."""

    sql: str
    columns: list[str]
    rows: list[list[Any]]
    latency_ms: float
    corrected: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form."""
        return asdict(self)


class QueryError(RuntimeError):
    """The question could not be answered; carries the offending SQL for display."""

    def __init__(self, message: str, sql: str = "", kind: str = "sql") -> None:
        super().__init__(message)
        self.sql = sql
        self.kind = kind


def json_value(value: Any) -> Any:
    """Make one cell JSON-safe (blobs as base64, non-finite floats as null)."""
    if isinstance(value, bytes):
        return "base64:" + base64.b64encode(value[:1024]).decode("ascii")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, int) and abs(value) > 2**53:
        return str(value)  # JavaScript clients would silently round it
    return value


class QueryService:
    """Generates, guards, executes, and retries once on SQL errors."""

    def __init__(
        self, generator: Generator, pool_size: int = 2, timeout: float = QUERY_TIMEOUT
    ) -> None:
        self._generator = generator
        self._pool = ExecutorPool(pool_size)
        self._timeout = timeout

    def schema_preview(self, db_path: Path) -> str:
        """Schema with sample rows, as shown to users."""
        return serialize_schema(db_path, max_tokens=4000)

    def _prompt_schema(self, db_path: Path) -> str:
        tokenizer = self._generator if hasattr(self._generator, "encode") else None
        schema = serialize_schema(db_path, max_tokens=MAX_SCHEMA_TOKENS, tokenizer=tokenizer)
        if tokenizer is not None and len(tokenizer.encode(schema)) > 2 * MAX_SCHEMA_TOKENS:
            raise QueryError("this database schema is too large for the model", kind="input")
        return schema

    def _attempt(self, db_path: Path, sql: str) -> tuple[str, list[str], list[tuple[Any, ...]]]:
        """Guard and run one query; raise ``QueryError`` (retryable kind ``sql``) on failure."""
        try:
            safe = guard_sql(sql)
        except GuardError as exc:
            kind = "sql" if exc.retryable else "blocked"
            raise QueryError(str(exc), sql, kind) from exc
        result = self._pool.run(
            db_path, safe, timeout=self._timeout, max_rows=MAX_ROWS, truncate=True
        )
        if not result.ok:
            kind = "timeout" if result.error_type == "timeout" else "sql"
            raise QueryError(result.error or "query failed", sql, kind)
        return safe, result.columns, result.rows

    def answer(self, db_path: Path, question: str) -> QueryAnswer:
        """Answer one question about one database."""
        start = time.perf_counter()
        question = question.strip()
        if not question or len(question) > MAX_QUESTION_CHARS:
            raise QueryError(f"question must be 1 to {MAX_QUESTION_CHARS} characters", kind="input")
        messages = build_messages(self._prompt_schema(db_path), question)
        sql = clean_sql(self._generator.generate([messages])[0][0])
        corrected = False
        try:
            safe, columns, rows = self._attempt(db_path, sql)
        except QueryError as first:
            if first.kind != "sql":
                raise
            logger.info("retrying after SQL error: %s", first)
            hint = schema_hint(db_path)
            sql = self_correct(self._generator, [Correction(messages, sql, str(first), hint)])[0]
            corrected = True
            safe, columns, rows = self._attempt(db_path, sql)
        return QueryAnswer(
            sql=safe,
            columns=columns,
            rows=[[json_value(v) for v in row] for row in rows],
            latency_ms=round(1000 * (time.perf_counter() - start), 1),
            corrected=corrected,
        )

    def close(self) -> None:
        """Stop worker processes."""
        self._pool.close()


def resolve_model_path() -> Path:
    """Find the GGUF model: ``MODEL_PATH``, else download ``MODEL_REPO``/``MODEL_FILE``."""
    local = os.environ.get("MODEL_PATH")
    if local:
        return Path(local)
    repo, filename = os.environ.get("MODEL_REPO"), os.environ.get("MODEL_FILE")
    if not repo or not filename:
        raise RuntimeError("set MODEL_PATH, or both MODEL_REPO and MODEL_FILE")
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, filename=filename, token=os.environ.get("HF_TOKEN")))


def load_default_service() -> QueryService:
    """Build the service from environment variables (GGUF on CPU)."""
    threads = int(os.environ.get("N_THREADS", "0")) or None
    return QueryService(LlamaCppGenerator(resolve_model_path(), n_threads=threads))
