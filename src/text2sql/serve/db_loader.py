"""Turn uploads (a SQLite file, or CSV files) into a per-session read-only SQLite database."""

from __future__ import annotations

import re
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from text2sql.data.schema import connect_readonly, evict
from text2sql.utils import get_logger

logger = get_logger(__name__)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_CSV_FILES = 20
MAX_COLUMNS = 500
SQLITE_MAGIC = b"SQLite format 3\x00"
_DELIMITERS = ",;	|"
SQLITE_SUFFIXES = {".sqlite", ".sqlite3", ".db"}
_KEYWORDS = {
    "add", "all", "alter", "and", "as", "between", "by", "case", "check", "collate", "column",
    "commit", "constraint", "create", "cross", "default", "delete", "desc", "asc", "distinct",
    "drop", "else", "end", "escape", "except", "exists", "foreign", "from", "full", "group",
    "having", "in", "index", "inner", "insert", "intersect", "into", "is", "isnull", "join",
    "key", "left", "like", "limit", "natural", "not", "notnull", "null", "offset", "on", "or",
    "order", "outer", "primary", "references", "right", "select", "set", "table", "then", "to",
    "transaction", "union", "unique", "update", "using", "values", "when", "where", "with",
}  # fmt: skip


class UploadError(ValueError):
    """The upload is invalid (wrong type, too large, unreadable)."""


def sanitize_identifier(name: str, fallback: str) -> str:
    """Lower-case ``[a-z0-9_]`` identifier that is not a keyword and starts with a letter."""
    text = re.sub(r"[^0-9a-z]+", "_", str(name).lower()).strip("_")[:60].rstrip("_")
    if not text:
        text = fallback
    if text[0].isdigit() or text.startswith("sqlite"):
        text = f"t_{text}" if fallback.startswith("table") else f"c_{text}"
    return f"{text}_" if text in _KEYWORDS else text


def unique_names(names: Sequence[str], fallback: str) -> list[str]:
    """Sanitize names and make them unique with numeric suffixes."""
    used: set[str] = set()
    out = []
    for i, name in enumerate(names, 1):
        base = sanitize_identifier(name, f"{fallback}_{i}")
        candidate, n = base, 2
        while candidate in used:
            candidate, n = f"{base.rstrip('_')}_{n}", n + 1
        used.add(candidate)
        out.append(candidate)
    return out


def _check_size(paths: Sequence[Path], max_bytes: int) -> None:
    total = sum(p.stat().st_size for p in paths)
    if total > max_bytes:
        raise UploadError(f"upload is {total} bytes; the limit is {max_bytes} bytes")
    for path in paths:
        if path.stat().st_size == 0:
            raise UploadError(f"{path.name} is empty")


def validate_sqlite(path: Path) -> None:
    """Check the file header and that the schema is readable and non-empty."""
    with open(path, "rb") as fh:
        if fh.read(len(SQLITE_MAGIC)) != SQLITE_MAGIC:
            raise UploadError("not a SQLite 3 database (bad file header)")
    con = connect_readonly(path)
    try:
        con.execute("PRAGMA trusted_schema = OFF")
        count = con.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table'").fetchone()
    except sqlite3.Error as exc:
        raise UploadError(f"unreadable SQLite database: {exc}") from exc
    finally:
        con.close()
    if not count[0]:
        raise UploadError("the database contains no tables")


def _delimiter(header: str) -> str:
    """Most frequent candidate delimiter outside quotes in the header line."""
    bare = re.sub(r'"[^"]*"', "", header)
    best = max(_DELIMITERS, key=bare.count)
    return best if best in bare else ","


def read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV with a detected delimiter, inferred types and sanitized column names."""
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=encoding) as fh:
                options = {"sep": _delimiter(fh.readline()), "encoding": encoding, "header": None}
            # header=None keeps pandas from renaming duplicate or missing headers.
            head = pd.read_csv(path, nrows=1, dtype=str, **options)
            columns = range(head.shape[1])
            if head.shape[1] > MAX_COLUMNS:
                raise UploadError(f"{path.name}: more than {MAX_COLUMNS} columns")
            try:
                frame = pd.read_csv(path, skiprows=1, names=columns, index_col=False,
                                    low_memory=False, **options)  # fmt: skip
            except pd.errors.EmptyDataError:
                frame = pd.DataFrame(columns=columns)
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise UploadError(f"{path.name}: not a valid CSV ({exc})") from exc
        headers = ["" if pd.isna(h) else str(h) for h in head.iloc[0]]
        frame.columns = unique_names(headers, "column")
        return frame
    raise UploadError(f"{path.name}: could not decode as text")


def csvs_to_sqlite(paths: Sequence[Path], target: Path) -> None:
    """Load CSVs into ``target``, one table per file, with inferred column types."""
    tables = unique_names([p.stem for p in paths], "table")
    con = sqlite3.connect(target)
    try:
        for table, path in zip(tables, paths, strict=True):
            read_csv(path).to_sql(table, con, index=False)
        con.commit()
    finally:
        con.close()


@dataclass
class Session:
    """One user's database."""

    session_id: str
    db_path: Path
    directory: Path
    last_used: float


class SessionStore:
    """Per-session temporary directories with idle expiry and a session cap."""

    def __init__(
        self,
        ttl_seconds: float = 3600,
        max_sessions: int = 50,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
    ) -> None:
        self._ttl = ttl_seconds
        self._max_sessions = max_sessions
        self.max_upload_bytes = max_upload_bytes
        self._lock = threading.Lock()
        self._sessions: dict[str, Session] = {}
        self._root = Path(tempfile.mkdtemp(prefix="text2sql_"))

    def create(self, files: Sequence[tuple[str, Path]]) -> Session:
        """Create a session from ``(original filename, local path)`` pairs.

        The filename is used only for its extension and for CSV table names, never as a path.
        """
        if not files:
            raise UploadError("no files uploaded")
        names = [re.split(r"[\\/]", name)[-1] for name, _ in files]
        suffixes = {Path(n).suffix.lower() for n in names}
        sources = [path for _, path in files]
        _check_size(sources, self.max_upload_bytes)
        is_csv = suffixes == {".csv"}
        if not is_csv and not (len(files) == 1 and suffixes <= SQLITE_SUFFIXES):
            raise UploadError("upload one .sqlite/.db file, or one or more .csv files")
        if len(files) > MAX_CSV_FILES:
            raise UploadError(f"at most {MAX_CSV_FILES} CSV files are allowed")

        self.cleanup()
        session_id = uuid.uuid4().hex
        directory = self._root / session_id
        directory.mkdir(mode=0o700)
        db_path = directory / "data.sqlite"
        try:
            if is_csv:
                self._load_csvs(names, sources, directory, db_path)
            else:
                shutil.copyfile(sources[0], db_path)
                validate_sqlite(db_path)
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        session = Session(session_id, db_path, directory, time.monotonic())
        with self._lock:
            self._sessions[session_id] = session
        return session

    @staticmethod
    def _load_csvs(
        names: Sequence[str], sources: Sequence[Path], directory: Path, db_path: Path
    ) -> None:
        staged = []
        for table, source in zip(
            unique_names([Path(n).stem for n in names], "table"), sources, strict=True
        ):
            path = directory / f"{table}.csv"
            shutil.copyfile(source, path)
            staged.append(path)
        csvs_to_sqlite(staged, db_path)
        for path in staged:
            path.unlink()

    def get(self, session_id: str) -> Session | None:
        """Look up a live session and refresh its idle timer."""
        self.cleanup(make_room=False)
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.last_used = time.monotonic()
            return session

    def delete(self, session_id: str) -> None:
        """Remove a session and its files."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session:
            evict(session.db_path)
            shutil.rmtree(session.directory, ignore_errors=True)

    def cleanup(self, make_room: bool = True) -> None:
        """Expire idle sessions and, before a new one, evict the oldest if at capacity."""
        now = time.monotonic()
        with self._lock:
            ordered = sorted(self._sessions.values(), key=lambda s: s.last_used)
        expired = [s for s in ordered if now - s.last_used > self._ttl]
        live = ordered[len(expired) :]
        if make_room and len(live) >= self._max_sessions:
            expired += live[: len(live) - self._max_sessions + 1]
        for session in expired:
            self.delete(session.session_id)

    def close(self) -> None:
        """Delete everything."""
        for session_id in list(self._sessions):
            self.delete(session_id)
        shutil.rmtree(self._root, ignore_errors=True)
