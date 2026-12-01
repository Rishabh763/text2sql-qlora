"""FastAPI service: upload a database, then ask questions about it.

Run with ``uvicorn text2sql.serve.api:app``. The model comes from ``MODEL_PATH`` or
``MODEL_REPO`` + ``MODEL_FILE`` and is loaded at start-up.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from text2sql.serve.db_loader import MAX_CSV_FILES, SessionStore, UploadError
from text2sql.serve.service import (
    MAX_QUESTION_CHARS,
    QueryError,
    QueryService,
    load_default_service,
)
from text2sql.utils import get_logger

logger = get_logger(__name__)

_CHUNK = 1024 * 1024
_MULTIPART_OVERHEAD = 64 * 1024
_STATUS = {"input": 422, "blocked": 403, "timeout": 408, "sql": 422}


class UploadResponse(BaseModel):
    """Result of an upload."""

    session_id: str
    schema_preview: str


class QueryRequest(BaseModel):
    """A question about an uploaded database."""

    session_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class QueryResponse(BaseModel):
    """A successful answer."""

    sql: str
    columns: list[str]
    rows: list[list[Any]]
    latency_ms: float
    corrected: bool


def _save(upload: UploadFile, target: Path, budget: int) -> int:
    """Copy an upload to disk, enforcing the remaining byte budget while streaming."""
    written = 0
    with open(target, "wb") as out:
        while chunk := upload.file.read(_CHUNK):
            written += len(chunk)
            if written > budget:
                raise HTTPException(413, "upload too large")
            out.write(chunk)
    return written


def create_app(
    service_factory: Callable[[], QueryService] = load_default_service,
    store: SessionStore | None = None,
) -> FastAPI:
    """Build the app; tests inject a service with a mocked model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = store or SessionStore()
        app.state.service = service_factory()
        yield
        app.state.service.close()
        app.state.store.close()

    app = FastAPI(title="text2sql-qlora", lifespan=lifespan)

    @app.middleware("http")
    async def reject_large_bodies(request: Request, call_next: Any) -> Any:
        """Refuse oversized bodies before they are spooled to disk."""
        limit = request.app.state.store.max_upload_bytes + _MULTIPART_OVERHEAD
        length = request.headers.get("content-length")
        if request.method == "POST" and (length is None or not length.isdigit()):
            return JSONResponse({"detail": "Content-Length required"}, status_code=411)
        if length is not None and int(length) > limit:
            return JSONResponse({"detail": "upload too large"}, status_code=413)
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, str]:
        """Liveness check; answers only once the model is loaded."""
        return {"status": "ok"}

    @app.post("/upload")
    def upload(files: Annotated[list[UploadFile], File()]) -> UploadResponse:
        """Create a session from one SQLite file or one or more CSVs."""
        sessions: SessionStore = app.state.store
        service: QueryService = app.state.service
        if len(files) > MAX_CSV_FILES:
            raise HTTPException(422, f"at most {MAX_CSV_FILES} files")
        staging = Path(tempfile.mkdtemp(prefix="text2sql_up_"))
        try:
            budget = sessions.max_upload_bytes
            staged = []
            for i, item in enumerate(files):
                path = staging / str(i)
                budget -= _save(item, path, budget)
                staged.append((item.filename or "", path))
            session = sessions.create(staged)
        except UploadError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return UploadResponse(
            session_id=session.session_id,
            schema_preview=service.schema_preview(session.db_path),
        )

    @app.post("/query")
    def query(body: QueryRequest) -> QueryResponse:
        """Answer a question with SQL and rows."""
        session = app.state.store.get(body.session_id)
        if session is None:
            raise HTTPException(404, "unknown or expired session")
        try:
            answer = app.state.service.answer(session.db_path, body.question)
        except QueryError as exc:
            raise HTTPException(
                _STATUS[exc.kind], {"error": str(exc), "kind": exc.kind, "sql": exc.sql}
            ) from exc
        return QueryResponse(**answer.to_dict())

    return app


app = create_app()
