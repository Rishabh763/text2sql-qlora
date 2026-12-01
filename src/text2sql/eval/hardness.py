"""Spider hardness, ported from the official evaluator.

Adapted from ``evaluation.py`` in https://github.com/taoyds/test-suite-sql-eval (Apache-2.0).
It runs on the parsed ``sql`` dictionaries that ship with the official Spider release, so no
SQL parser or NLTK download is needed and labels are identical to the official ones.
"""

from __future__ import annotations

from typing import Any

LEVELS = ("easy", "medium", "hard", "extra")
_LIKE = 9  # WHERE_OPS.index("like") in the official evaluator


def _has_agg(unit: list[Any]) -> bool:
    return unit[0] != 0


def _count_agg(units: list[Any]) -> int:
    return sum(_has_agg(u) for u in units)


def _count_component1(sql: dict[str, Any]) -> int:
    count = sum(
        (
            len(sql["where"]) > 0,
            len(sql["groupBy"]) > 0,
            len(sql["orderBy"]) > 0,
            sql["limit"] is not None,
        )
    )
    tables = len(sql["from"]["table_units"])
    if tables > 0:
        count += tables - 1
    conds = (sql["from"]["conds"], sql["where"], sql["having"])
    count += sum(tok == "or" for c in conds for tok in c[1::2])
    count += sum(unit[1] == _LIKE for c in conds for unit in c[::2])
    return count


def _count_component2(sql: dict[str, Any]) -> int:
    nested = 0
    for unit in sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]:
        nested += isinstance(unit[3], dict)
        nested += isinstance(unit[4], dict)
    return nested + sum(sql[op] is not None for op in ("intersect", "except", "union"))


def _count_others(sql: dict[str, Any]) -> int:
    agg = _count_agg(sql["select"][1])
    # The official code counts negated WHERE/HAVING conditions here (index 0 is ``not_op``);
    # kept as is so labels match published breakdowns.
    agg += _count_agg(sql["where"][::2])
    agg += _count_agg(sql["groupBy"])
    if len(sql["orderBy"]) > 0:
        units = sql["orderBy"][1]
        agg += _count_agg([u[1] for u in units if u[1]] + [u[2] for u in units if u[2]])
    agg += _count_agg(sql["having"])
    return sum(
        (
            agg > 1,
            len(sql["select"][1]) > 1,
            len(sql["where"]) > 1,
            len(sql["groupBy"]) > 1,
        )
    )


def hardness(sql: dict[str, Any] | None) -> str:
    """Return ``easy``/``medium``/``hard``/``extra``, or ``unknown`` without a parse."""
    if not sql:
        return "unknown"
    comp1, comp2, others = _count_component1(sql), _count_component2(sql), _count_others(sql)
    if comp1 <= 1 and others == 0 and comp2 == 0:
        return "easy"
    if (others <= 2 and comp1 <= 1 and comp2 == 0) or (comp1 <= 2 and others < 2 and comp2 == 0):
        return "medium"
    if (
        (others > 2 and comp1 <= 2 and comp2 == 0)
        or (2 < comp1 <= 3 and others <= 2 and comp2 == 0)
        or (comp1 <= 1 and others == 0 and comp2 <= 1)
    ):
        return "hard"
    return "extra"
