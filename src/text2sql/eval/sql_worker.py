"""Child process that executes SQL. Run with ``python -m text2sql.eval.sql_worker``.

Reads one JSON request per line on stdin and writes one JSON response per line on stdout.
JSON (not pickle) keeps the parent safe even if this process is compromised. Only the
standard library is imported so start-up stays fast.

Defense in depth: databases are opened read-only, and a SQLite authorizer permits only
reading, so anything that slips past the SQL guard still cannot write, ATTACH or PRAGMA.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
_DENIED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}
_SYNTAX_MARKERS = (
    "syntax error",
    "incomplete input",
    "unrecognized token",
    "not a single statement",
    "one statement at a time",
)
MAX_CELL_BYTES = 10_000_000
FETCH_CHUNK = 1000


def _authorizer(action: int, arg1: Any, arg2: Any, _db: Any, _trigger: Any) -> int:
    if action not in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and str(arg2).lower() in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _encode(value: Any) -> Any:
    return {"b": value.hex()} if isinstance(value, bytes) else value


def _error_type(message: str) -> str:
    lowered = message.lower()
    return "syntax" if any(m in lowered for m in _SYNTAX_MARKERS) else "runtime"


def run(db_path: str, sql: str, max_rows: int, truncate: bool) -> dict[str, Any]:
    """Execute ``sql`` and return a JSON-serializable result."""
    path = Path(db_path).resolve()
    if not path.is_file():
        return {"error_type": "runtime", "error": f"database not found: {path.name}"}
    con = None
    try:
        con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        con.text_factory = lambda raw: raw.decode("utf-8", errors="ignore")
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_CELL_BYTES)
        con.execute("PRAGMA trusted_schema = OFF")
        con.execute("PRAGMA temp_store = MEMORY")
        con.set_authorizer(_authorizer)
        cur = con.execute(sql)
        if cur.description is None:
            return {"error_type": "syntax", "error": "empty statement"}
        rows: list[tuple[Any, ...]] = []
        while chunk := cur.fetchmany(FETCH_CHUNK):
            rows.extend(chunk)
            if len(rows) > max_rows:
                if not truncate:
                    return {"error_type": "runtime", "error": f"more than {max_rows} rows"}
                rows = rows[:max_rows]
                break
        return {
            "columns": [d[0] for d in cur.description],
            "rows": [[_encode(v) for v in row] for row in rows],
        }
    except (sqlite3.Error, sqlite3.Warning, ValueError, MemoryError, OverflowError) as exc:
        message = str(exc) or type(exc).__name__
        return {"error_type": _error_type(message), "error": message}
    finally:
        if con is not None:
            con.close()


def main() -> None:
    """Serve requests until stdin closes."""
    out = sys.stdout
    out.write('{"ready": true}\n')
    out.flush()
    for line in sys.stdin:
        request = json.loads(line)
        response = run(request["db"], request["sql"], request["max_rows"], request["truncate"])
        try:
            payload = json.dumps(response)
        except (TypeError, ValueError) as exc:
            payload = json.dumps({"error_type": "runtime", "error": f"unserializable: {exc}"})
        out.write(payload + "\n")
        out.flush()


if __name__ == "__main__":
    main()
