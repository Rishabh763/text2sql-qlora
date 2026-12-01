"""SQL guard: let exactly one read-only SELECT through, with a bounded result size.

The guard never forwards the model's text. It parses the input, checks the syntax tree, and
returns SQL regenerated from that tree, so SQLite never sees comments or anything else the
parser did not account for. Execution is also sandboxed (read-only file, SQLite authorizer,
separate process, timeout); see ``text2sql.eval.sql_worker``.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from text2sql.sqltext import comments, strip_comments

MAX_ROWS = 500
MAX_SQL_CHARS = 10_000

_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.TruncateTable,
    exp.Attach,
    exp.Detach,
    exp.Pragma,
    exp.Command,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Set,
    exp.Into,
    exp.Placeholder,
    exp.Parameter,
)
_FORBIDDEN_FUNCTIONS = {
    "load_extension",
    "readfile",
    "writefile",
    "edit",
    "fts3_tokenizer",
    "randomblob",
    "zeroblob",
    "sqlite_compileoption_get",
    "sqlite_compileoption_used",
}
_FORBIDDEN_TABLES = {"sqlite_dbpage", "dbstat", "sqlite_stmt"}


class GuardError(ValueError):
    """The SQL was rejected. ``retryable`` marks plain syntax errors (worth one retry)."""

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def _parse_single(sql: str) -> exp.Expression:
    if not strip_comments(sql).strip(" \t\r\n;"):
        raise GuardError("empty query", retryable=True)
    if len(sql) > MAX_SQL_CHARS:
        raise GuardError("query is too long")
    if "\x00" in sql:
        raise GuardError("NUL bytes are not allowed")
    if any(";" in c for c in comments(sql)):
        raise GuardError("comments containing statements are not allowed")
    try:
        parsed = sqlglot.parse(sql, read="sqlite")
    except (SqlglotError, RecursionError, ValueError) as exc:
        raise GuardError(
            f"could not parse SQL: {str(exc).splitlines()[0]}", retryable=True
        ) from exc
    statements = [s for s in parsed if s is not None and not isinstance(s, exp.Semicolon)]
    if len(statements) != 1:
        raise GuardError(f"exactly one statement is allowed, found {len(statements)}")
    return statements[0]


def _function_name(node: exp.Func) -> str:
    name = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
    return str(name).lower()


def _check_tree(tree: exp.Expression) -> None:
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise GuardError(f"{type(node).__name__.upper()} is not allowed")
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if name in _FORBIDDEN_FUNCTIONS or name.startswith("pragma_"):
                raise GuardError(f"function {name} is not allowed")
        if isinstance(node, exp.Table):
            name = node.name.lower()
            if name.startswith("pragma_") or name in _FORBIDDEN_TABLES:
                raise GuardError(f"table {name} is not allowed")


def _bounded(query: exp.Query, max_rows: int) -> exp.Query:
    """Ensure the outermost query returns at most ``max_rows`` rows."""
    limit = query.args.get("limit")
    if limit is None:
        # Adding LIMIT to the outermost query is the same as wrapping it, but keeps ORDER BY
        # guarantees and duplicate column names intact.
        return query.limit(max_rows, copy=False)
    value = limit.expression
    if isinstance(value, exp.Literal) and value.is_int and 0 <= int(value.name) <= max_rows:
        return query
    # Too large, negative (unlimited in SQLite) or computed: cap it from outside.
    return exp.select("*").from_(query.subquery(alias="q")).limit(max_rows)


def guard_sql(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Validate ``sql`` and return safe SQL to execute, or raise :class:`GuardError`."""
    tree = _parse_single(sql)
    while isinstance(tree, exp.Paren | exp.Subquery) and not tree.args.get("alias"):
        if any(tree.args.get(k) for k in ("order", "limit", "offset", "with_")):
            break
        tree = tree.this
    if isinstance(tree, _FORBIDDEN_NODES):
        raise GuardError(f"{type(tree).__name__.upper()} is not allowed")
    if not isinstance(tree, exp.Select | exp.SetOperation):
        raise GuardError("only SELECT queries are allowed")
    _check_tree(tree)
    return _bounded(tree, max_rows).sql(dialect="sqlite", comments=False)
