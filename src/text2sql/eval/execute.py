"""Execute SQL in a separate process with a hard timeout.

A long-lived worker process is reused between queries and killed when a query overruns, so
runaway queries cannot hang the caller. ``subprocess`` is used rather than
``multiprocessing`` because spawning must not re-import a notebook or web app ``__main__``.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

ErrorType = Literal["syntax", "runtime", "timeout"]
DEFAULT_TIMEOUT = 5.0
DEFAULT_MAX_ROWS = 200_000
_START_TIMEOUT = 60.0
_SRC_DIR = str(Path(__file__).resolve().parents[2])


@dataclass(frozen=True)
class ExecutionResult:
    """Rows on success, otherwise an error type and message."""

    rows: list[tuple[Any, ...]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error_type: ErrorType | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        """Whether the query ran successfully."""
        return self.error_type is None


def _decode(value: Any) -> Any:
    return bytes.fromhex(value["b"]) if isinstance(value, dict) else value


class SQLExecutor:
    """One worker process, safe to share between threads (calls are serialized)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()

    def _start(self) -> None:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [_SRC_DIR, os.environ.get("PYTHONPATH")]))
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "text2sql.eval.sql_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            env=env,
        )
        lines: queue.Queue[str | None] = queue.Queue()
        self._lines = lines
        stdout = self._proc.stdout
        assert stdout is not None

        def pump() -> None:
            with contextlib.suppress(ValueError, OSError):
                for line in stdout:
                    lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        try:
            ready = lines.get(timeout=_START_TIMEOUT)
        except queue.Empty:
            ready = None
        if not ready:
            self._stop()
            raise RuntimeError("SQL worker process failed to start")

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        proc.kill()
        proc.wait()
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                with contextlib.suppress(OSError, ValueError):
                    pipe.close()

    def run(
        self,
        db_path: str | Path,
        sql: str,
        timeout: float = DEFAULT_TIMEOUT,
        max_rows: int = DEFAULT_MAX_ROWS,
        truncate: bool = False,
    ) -> ExecutionResult:
        """Execute one statement.

        Results larger than ``max_rows`` are an error unless ``truncate`` is set.
        """
        request = {
            "db": str(Path(db_path).resolve()),
            "sql": sql,
            "max_rows": max_rows,
            "truncate": truncate,
        }
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._stop()
                self._start()
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(json.dumps(request) + "\n")
                self._proc.stdin.flush()
                line = self._lines.get(timeout=timeout)
            except queue.Empty:
                self._stop()
                return ExecutionResult(
                    error_type="timeout", error=f"query exceeded {timeout:g} seconds"
                )
            except OSError:
                line = None
            if line is None:
                self._stop()
                return ExecutionResult(error_type="runtime", error="SQL worker crashed")
        data = json.loads(line)
        if "error_type" in data:
            return ExecutionResult(error_type=data["error_type"], error=data["error"])
        rows = [tuple(_decode(v) for v in row) for row in data["rows"]]
        return ExecutionResult(rows=rows, columns=data["columns"])

    def close(self) -> None:
        """Terminate the worker process."""
        with self._lock:
            self._stop()


class ExecutorPool:
    """Fixed pool of executors so one slow query does not block other users."""

    def __init__(self, size: int = 2) -> None:
        self._all = [SQLExecutor() for _ in range(size)]
        self._free: queue.Queue[SQLExecutor] = queue.Queue()
        for executor in self._all:
            self._free.put(executor)

    def run(self, *args: Any, **kwargs: Any) -> ExecutionResult:
        """Run on the next free executor (same arguments as :meth:`SQLExecutor.run`)."""
        executor = self._free.get()
        try:
            return executor.run(*args, **kwargs)
        finally:
            self._free.put(executor)

    def close(self) -> None:
        """Terminate all workers."""
        for executor in self._all:
            executor.close()


_default: SQLExecutor | None = None
_default_lock = threading.Lock()


def execute_sql(
    db_path: str | Path, sql: str, timeout: float = DEFAULT_TIMEOUT, **kwargs: Any
) -> ExecutionResult:
    """Execute ``sql`` with a process-wide default executor."""
    global _default
    with _default_lock:
        if _default is None:
            _default = SQLExecutor()
            atexit.register(_default.close)
    return _default.run(db_path, sql, timeout=timeout, **kwargs)
