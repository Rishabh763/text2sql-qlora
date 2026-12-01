"""Lexical SQL helpers shared by evaluation, inference and serving.

These work on text with a small string/comment-aware scanner (no parsing), so they are
safe to use on malformed model output.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

_FENCE = re.compile(
    r"```[ \t]*(?:sqlite3?|sql)?[ \t]*\r?\n?(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE
)
_SQL_HEAD = re.compile(
    r"\s*(?:SELECT|WITH|VALUES|INSERT|UPDATE|DELETE|REPLACE|CREATE|DROP|ALTER|PRAGMA|ATTACH"
    r"|DETACH|EXPLAIN|VACUUM|\(|;|--|/\*)",
    re.IGNORECASE,
)
_START = re.compile(r"^[ \t]*(?:SELECT|WITH)\b", re.IGNORECASE | re.MULTILINE)
_LABEL = re.compile(r"^\s*(?:SQL(?:ite)?(?:\s+query)?|Query|Answer)\s*:\s*", re.IGNORECASE)
_CLOSERS = {"'": "'", '"': '"', "`": "`", "[": "]"}


def _segments(sql: str) -> Iterator[tuple[str, str]]:
    """Yield ``(kind, text)`` with kind in ``code``, ``quoted``, ``comment``.

    Follows SQLite lexing: doubled quotes escape (handled naturally as two adjacent
    quoted segments), and an unterminated comment or string runs to the end of input.
    """
    i, n, start = 0, len(sql), 0
    while i < n:
        ch = sql[i]
        end = None
        kind = ""
        if ch in _CLOSERS:
            close = sql.find(_CLOSERS[ch], i + 1)
            end, kind = (n if close < 0 else close + 1), "quoted"
        elif sql.startswith("--", i):
            close = sql.find("\n", i)
            end, kind = (n if close < 0 else close), "comment"
        elif sql.startswith("/*", i):
            close = sql.find("*/", i + 2)
            end, kind = (n if close < 0 else close + 2), "comment"
        if end is None:
            i += 1
            continue
        if start < i:
            yield "code", sql[start:i]
        yield kind, sql[i:end]
        i = start = end
    if start < n:
        yield "code", sql[start:]


def comments(sql: str) -> list[str]:
    """Return all comments in ``sql`` (string literals that look like comments excluded)."""
    return [text for kind, text in _segments(sql) if kind == "comment"]


def strip_comments(sql: str) -> str:
    """Replace every comment with a single space."""
    return "".join(" " if kind == "comment" else text for kind, text in _segments(sql))


def first_statement(sql: str) -> str:
    """Return the text of the first non-empty statement, without its semicolon."""
    out: list[str] = []
    for kind, text in _segments(sql):
        if kind == "code" and ";" in text:
            *finished, rest = text.split(";")
            for part in finished:
                candidate = "".join([*out, part]).strip()
                if strip_comments(candidate).strip():
                    return candidate
                out = []
            out.append(rest)
        else:
            out.append(text)
    return "".join(out).strip()


def clean_sql(output: str) -> str:
    """Extract one SQL statement from raw model output.

    Strips code fences, ``SQL:``-style labels and leading prose, then keeps only the first
    statement. Returns an empty string if there is nothing left.
    """
    text = output.strip()
    fence = _FENCE.search(text)
    if fence and fence.group(1).strip():
        text = fence.group(1)
    text = _LABEL.sub("", text)
    if not _SQL_HEAD.match(text):  # leading prose; never cut into text that already is SQL
        start = _START.search(text)
        if start:
            text = text[start.start() :]
    return first_statement(text)


def to_single_line(sql: str) -> str:
    """Collapse to one tab-free, comment-free line (official evaluator file format)."""
    return re.sub(r"\s+", " ", strip_comments(sql)).strip()


def with_semicolon(sql: str) -> str:
    """Normalize a gold query so it ends with exactly one ``;``."""
    return sql.strip().rstrip("; \t\r\n") + ";"
