"""Self-consistency: sample several queries, execute them, vote on normalized results."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence

from text2sql.eval.compare import result_key
from text2sql.eval.execute import ExecutionResult

DEFAULT_SAMPLES = 5
DEFAULT_TEMPERATURE = 0.7


def vote(
    greedy_sql: str,
    samples: Sequence[str],
    execute: Callable[[str], ExecutionResult],
) -> str:
    """Return the SQL whose result wins the majority vote over ``samples``.

    Queries that fail do not vote. A unique largest group wins; within it the greedy query
    is preferred if it gives the same result, else the earliest sample. A tie, or no
    executable sample, falls back to the greedy query, unless greedy itself fails while some
    sample runs, in which case the earliest sample of a tied group is used.
    """
    cache: dict[str, ExecutionResult] = {}

    def run(sql: str) -> ExecutionResult:
        if sql not in cache:
            cache[sql] = execute(sql)
        return cache[sql]

    groups: dict[Hashable, list[str]] = defaultdict(list)
    for sql in samples:
        result = run(sql)
        if result.ok:
            groups[result_key(result.rows)].append(sql)
    if not groups:
        return greedy_sql

    best = max(len(g) for g in groups.values())
    leaders = [key for key, g in groups.items() if len(g) == best]
    greedy = run(greedy_sql)
    greedy_key = result_key(greedy.rows) if greedy.ok else None
    if len(leaders) > 1:
        return greedy_sql if greedy.ok else groups[leaders[0]][0]
    winner = leaders[0]
    return greedy_sql if greedy.ok and greedy_key == winner else groups[winner][0]
