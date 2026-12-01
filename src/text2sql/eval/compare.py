"""Execution-match comparison of query results."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Hashable, Sequence
from functools import lru_cache
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from text2sql.sqltext import strip_comments

FLOAT_DECIMALS = 4
Row = tuple[Any, ...]


def normalize_value(value: Any) -> Any:
    """Round floats to 4 decimals and map NaN to None.

    Integral floats compare equal to ints (``2.0 == 2`` in Python, with equal hashes), but
    text never equals a number: ``'2' != 2``.
    """
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return value
        return round(value, FLOAT_DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0
    return value


def normalize_rows(rows: Sequence[Sequence[Any]]) -> list[Row]:
    """Normalize every cell."""
    return [tuple(normalize_value(v) for v in row) for row in rows]


@lru_cache(maxsize=8192)
def has_top_level_order_by(sql: str) -> bool:
    """Whether the outermost query has ORDER BY (subqueries and window frames excluded)."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        tree = None
    if tree is None:
        return _order_by_fallback(sql)
    while isinstance(tree, exp.Subquery) and not tree.args.get("order"):
        tree = tree.this
    return tree.args.get("order") is not None


def _order_by_fallback(sql: str) -> bool:
    text = re.sub(r"'(?:[^']|'')*'|\"[^\"]*\"", "''", strip_comments(sql))
    previous = None
    while previous != text:
        previous, text = text, re.sub(r"\([^()]*\)", " ", text)
    return re.search(r"\border\s+by\b", text, re.IGNORECASE) is not None


def results_match(
    pred_rows: Sequence[Sequence[Any]],
    gold_rows: Sequence[Sequence[Any]],
    ordered: bool,
) -> bool:
    """Compare results as ordered lists or as multisets.

    Column order matters and column names do not. (The official test-suite evaluator also
    accepts permuted columns, so its numbers can be slightly higher on single databases.)
    """
    pred, gold = normalize_rows(pred_rows), normalize_rows(gold_rows)
    if len(pred) != len(gold):
        return False
    if ordered:
        return pred == gold
    return Counter(pred) == Counter(gold)


def execution_match(
    pred_rows: Sequence[Sequence[Any]], gold_rows: Sequence[Sequence[Any]], gold_sql: str
) -> bool:
    """Execution match; order counts only if gold has a top-level ORDER BY."""
    return results_match(pred_rows, gold_rows, has_top_level_order_by(gold_sql))


def result_key(rows: Sequence[Sequence[Any]]) -> Hashable:
    """Hashable order-insensitive key of a result, used for self-consistency voting."""
    return frozenset(Counter(normalize_rows(rows)).items())
