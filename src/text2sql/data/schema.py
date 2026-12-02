"""Serialize a SQLite schema (plus sample rows) into prompt text."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from text2sql.sqltext import strip_comments
from text2sql.utils import get_logger

logger = get_logger(__name__)

MAX_VALUE_CHARS = 200  # hard safety cap: one huge cell must not dominate a prompt
SHORT_VALUE_CHARS = 24  # used by the "truncate long text values" budget step
_CACHE: dict[tuple[Any, ...], str] = {}
_LONG_LITERAL = re.compile(r"'(?:[^']|''){%d,}'" % SHORT_VALUE_CHARS)  # noqa: UP031

TableInfo = tuple[str, str, list[str], list[tuple[Any, ...]]]


def quote_identifier(name: str) -> str:
    """Quote a SQLite identifier."""
    return '"' + name.replace('"', '""') + '"'


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open ``db_path`` read-only, decoding invalid UTF-8 leniently (Spider has some)."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    con.text_factory = lambda raw: raw.decode("utf-8", errors="ignore")
    return con


def _format_value(value: Any, limit: int) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return "<blob>"
    text = re.sub(r"\s+", " ", str(value)).replace("*/", "* /")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _compact_ddl(ddl: str) -> str:
    """Drop comments and redundant whitespace, one column/constraint per line."""
    lines = (re.sub(r"[ \t]+", " ", ln).strip() for ln in strip_comments(ddl).splitlines())
    return "\n".join(ln for ln in lines if ln).rstrip(";") + ";"


def _read_tables(con: sqlite3.Connection, sample_rows: int) -> list[TableInfo]:
    """Return ``(name, ddl, columns, rows)`` per user table in creation order."""
    found = con.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL "
        "AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY rowid"
    ).fetchall()
    tables: list[TableInfo] = []
    for name, ddl in found:
        columns: list[str] = []
        rows: list[tuple[Any, ...]] = []
        if sample_rows > 0:
            try:
                cur = con.execute(f"SELECT * FROM {quote_identifier(name)} LIMIT ?", (sample_rows,))
                columns = [d[0] for d in cur.description]
                rows = cur.fetchall()
            except sqlite3.Error as exc:
                logger.warning("no sample rows for table %s: %s", name, exc)
        tables.append((name, _compact_ddl(ddl), columns, rows))
    return tables


def _render(
    tables: list[TableInfo], n_rows: int, value_chars: int, shorten_ddl: bool = False
) -> str:
    blocks = []
    for name, ddl, columns, rows in tables:
        block = ddl
        if shorten_ddl:
            block = _LONG_LITERAL.sub(lambda m: m.group(0)[: SHORT_VALUE_CHARS - 4] + "...'", ddl)
        shown = rows[:n_rows]
        if shown:
            lines = [" | ".join(c.replace("*/", "* /") for c in columns)]
            lines += [" | ".join(_format_value(v, value_chars) for v in row) for row in shown]
            safe = name.replace("*/", "* /")
            header = f"/* {len(shown)} sample row(s) from {safe}:"
            block += "\n" + "\n".join([header, *lines, "*/"])
        blocks.append(block)
    return "\n\n".join(blocks)


def make_token_counter(tokenizer: Any | None) -> Callable[[str], int]:
    """Count tokens with ``tokenizer``; without one, over-estimate at 3 characters per token."""
    if tokenizer is None:
        return lambda text: (len(text) + 2) // 3
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def serialize_schema(
    db_path: str | Path,
    sample_rows: int = 3,
    max_tokens: int | None = None,
    tokenizer: Any | None = None,
) -> str:
    """Serialize a database schema as DDL with sample rows in SQL comments.

    CREATE TABLE statements come from ``sqlite_master`` verbatim apart from whitespace and
    comments, so PRIMARY KEY and FOREIGN KEY clauses are preserved.

    When the text exceeds ``max_tokens``, it is shrunk step by step: drop sample rows down
    to one per table, truncate long text values in the rows that remain, drop the remaining
    rows, and finally truncate long literals in the DDL. The DDL itself is never cut, so the
    result can still exceed the budget for very wide schemas (training counts and drops these).

    Results are cached per (file version, arguments).
    """
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    stat = path.stat()
    token_key = None
    if max_tokens is not None:
        token_key = (getattr(tokenizer, "name_or_path", None), id(tokenizer) if tokenizer else None)
    key = (str(path), stat.st_mtime_ns, stat.st_size, sample_rows, max_tokens, token_key)
    if key in _CACHE:
        return _CACHE[key]

    con = connect_readonly(path)
    try:
        tables = _read_tables(con, sample_rows)
    finally:
        con.close()

    text = _render(tables, sample_rows, MAX_VALUE_CHARS)
    if max_tokens is not None:
        count = make_token_counter(tokenizer)
        steps = [(n, MAX_VALUE_CHARS, False) for n in range(sample_rows - 1, 0, -1)]
        steps += [(min(1, sample_rows), SHORT_VALUE_CHARS, False), (0, 0, False), (0, 0, True)]
        for step in steps:
            if count(text) <= max_tokens:
                break
            text = _render(tables, *step)
    _CACHE[key] = text
    return text


def schema_hint(db_path: str | Path) -> str:
    """One line per table, ``name(col1, col2, ...)``, for "no such table/column" retries."""
    con = connect_readonly(db_path)
    try:
        names = [
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY rowid"
            )
        ]
        lines = []
        for name in names:
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({quote_identifier(name)})")]
            lines.append(f"{name}({', '.join(cols)})")
    finally:
        con.close()
    return "\n".join(lines)


def clear_cache() -> None:
    """Empty the per-database schema cache."""
    _CACHE.clear()


def evict(db_path: str | Path) -> None:
    """Remove cached schemas of one database (used when a serving session ends)."""
    target = str(Path(db_path).resolve())
    for key in [k for k in _CACHE if k[0] == target]:
        _CACHE.pop(key, None)
