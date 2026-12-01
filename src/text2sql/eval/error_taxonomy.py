"""Heuristic error tags for failed predictions, from sqlglot AST differences.

The tags are a triage aid, not ground truth: one failure can carry several tags, and a tag
only says how the prediction *differs* from gold. Use the CSV for manual review.

CLI: ``python -m text2sql.eval.error_taxonomy outputs/eval/<run>/predictions.jsonl``
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from text2sql.utils import get_logger

logger = get_logger(__name__)

# In priority order: the first matching tag is the primary one.
CATEGORIES = (
    "execution_error",
    "wrong_table",
    "join_error",
    "nesting",
    "missing_group_by",
    "extra_group_by",
    "aggregation_error",
    "wrong_column",
    "value_literal_mismatch",
    "order_limit_distinct",
    "other",
)
CSV_FIELDS = (
    "index", "db_id", "hardness", "primary", "tags", "error", "question", "gold", "pred", "review",
)  # fmt: skip


def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except SqlglotError:
        return None


def _cte_names(tree: exp.Expression) -> set[str]:
    return {cte.alias.lower() for cte in tree.find_all(exp.CTE)}


def _tables(tree: exp.Expression) -> set[str]:
    return {t.name.lower() for t in tree.find_all(exp.Table)} - _cte_names(tree)


def _aliases(tree: exp.Expression) -> dict[str, str]:
    """Map table alias to table name (Spider style T1/T2)."""
    return {t.alias_or_name.lower(): t.name.lower() for t in tree.find_all(exp.Table)}


def _join_edges(tree: exp.Expression) -> Counter[frozenset[str]]:
    """Column-to-column equalities in ON, WHERE or USING, with aliases resolved."""
    aliases = _aliases(tree)
    edges: Counter[frozenset[str]] = Counter()
    for eq in tree.find_all(exp.EQ):
        left, right = eq.left, eq.right
        if isinstance(left, exp.Column) and isinstance(right, exp.Column):
            # Keep the qualifier only when it maps to a table; unqualified names stay bare.
            ends = [
                f"{aliases.get(c.table.lower(), c.table.lower())}.{c.name.lower()}"
                for c in (left, right)
                if not c.this.args.get("quoted") or c.table
            ]
            if len(ends) == 2:
                edges[frozenset(ends)] += 1
    for join in tree.find_all(exp.Join):
        for ident in join.args.get("using") or []:
            edges[frozenset([f"using.{ident.name.lower()}"])] += 1
    return edges


def _n_table_refs(tree: exp.Expression) -> int:
    ctes = _cte_names(tree)
    return sum(t.name.lower() not in ctes for t in tree.find_all(exp.Table))


def _string_like_column(col: exp.Column) -> bool:
    """SQLite reads an unknown ``"double quoted"`` name as a string (common in Spider)."""
    return bool(col.this.args.get("quoted")) and not col.table


def _columns(tree: exp.Expression) -> set[str]:
    return {
        c.name.lower()
        for c in tree.find_all(exp.Column)
        if not isinstance(c.this, exp.Star) and not _string_like_column(c)
    }


def _literals(tree: exp.Expression) -> Counter[str]:
    limits = {id(n) for lim in tree.find_all(exp.Limit, exp.Offset) for n in lim.walk()}
    values = [lit.name for lit in tree.find_all(exp.Literal) if id(lit) not in limits]
    values += [c.name for c in tree.find_all(exp.Column) if _string_like_column(c)]
    return Counter(values)


def _aggregates(tree: exp.Expression) -> Counter[tuple[str, bool]]:
    return Counter(
        (type(a).__name__, a.find(exp.Distinct) is not None) for a in tree.find_all(exp.AggFunc)
    )


def _group_count(tree: exp.Expression) -> int:
    return sum(1 for _ in tree.find_all(exp.Group))


def _shape(tree: exp.Expression) -> tuple[int, Counter[str]]:
    """(number of SELECTs, kinds of set operations)."""
    ops = Counter(type(s).__name__ for s in tree.find_all(exp.SetOperation))
    return sum(1 for _ in tree.find_all(exp.Select)), ops


def _tail(tree: exp.Expression) -> tuple[Any, ...]:
    """ORDER BY direction, LIMIT and DISTINCT of the query."""
    orders = tuple(bool(o.args.get("desc")) for o in tree.find_all(exp.Ordered))
    limits = tuple(lim.expression.sql() for lim in tree.find_all(exp.Limit) if lim.expression)
    distinct = sum(1 for s in tree.find_all(exp.Select) if s.args.get("distinct"))
    return orders, limits, distinct


def tag_error(gold: str, pred: str, error_type: str | None = None) -> list[str]:
    """Return category tags for one failed prediction, highest priority first."""
    tags: set[str] = set()
    if error_type:
        tags.add("execution_error")
    gold_tree, pred_tree = _parse(gold), _parse(pred)
    if pred_tree is None or not isinstance(pred_tree, exp.Query):
        tags.add("execution_error")
    elif gold_tree is not None:
        tags |= _diff(gold_tree, pred_tree)
    return [c for c in CATEGORIES if c in tags] or ["other"]


def _diff(gold: exp.Expression, pred: exp.Expression) -> set[str]:
    tags: set[str] = set()
    same_tables = _tables(gold) == _tables(pred)
    if not same_tables:
        tags.add("wrong_table")
    if _n_table_refs(gold) != _n_table_refs(pred) or (
        same_tables and _join_edges(gold) != _join_edges(pred)
    ):
        tags.add("join_error")
    if _shape(gold) != _shape(pred):
        tags.add("nesting")
    gold_groups, pred_groups = _group_count(gold), _group_count(pred)
    if gold_groups > pred_groups:
        tags.add("missing_group_by")
    elif gold_groups < pred_groups:
        tags.add("extra_group_by")
    if _aggregates(gold) != _aggregates(pred):
        tags.add("aggregation_error")
    if _columns(gold) != _columns(pred):
        tags.add("wrong_column")
    if _literals(gold) != _literals(pred):
        tags.add("value_literal_mismatch")
    if _tail(gold) != _tail(pred):
        tags.add("order_limit_distinct")
    return tags


def analyze(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tag every incorrect prediction record (as written by ``run_eval``)."""
    out = []
    for rec in records:
        if rec["correct"]:
            continue
        tags = tag_error(rec["gold"], rec["pred"], rec.get("error_type"))
        out.append(
            {
                "index": rec["index"],
                "db_id": rec["db_id"],
                "hardness": rec["hardness"],
                "primary": tags[0],
                "tags": "|".join(tags),
                "error": rec.get("error") or "",
                "question": rec["question"],
                "gold": rec["gold"],
                "pred": rec["pred"],
                "review": "",
            }
        )
    return out


def summary_table(failures: list[dict[str, Any]]) -> str:
    """Markdown table: count and share per category, as primary tag and as any tag."""
    total = len(failures)
    primary = Counter(f["primary"] for f in failures)
    any_tag = Counter(t for f in failures for t in f["tags"].split("|"))
    lines = ["| Category | Primary | % of failures | Any tag |", "|---|---:|---:|---:|"]
    for cat in CATEGORIES:
        if any_tag[cat]:
            share = 100 * primary[cat] / total
            lines.append(f"| {cat} | {primary[cat]} | {share:.1f} | {any_tag[cat]} |")
    lines.append(f"| **total failures** | {total} | {100.0 if total else 0.0:.1f} | |")
    return "\n".join(lines)


def write_report(records: Iterable[dict[str, Any]], out_dir: str | Path) -> str:
    """Write ``errors.csv`` and ``error_summary.md``; return the summary table."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    failures = analyze(records)
    with open(out / "errors.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(failures)
    table = summary_table(failures)
    (out / "error_summary.md").write_text(table + "\n", encoding="utf-8")
    return table


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="predictions.jsonl from run_eval")
    parser.add_argument("--output-dir", type=Path, help="default: next to the predictions")
    args = parser.parse_args(argv)
    with open(args.predictions, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    print(write_report(records, args.output_dir or args.predictions.parent))


if __name__ == "__main__":
    main()
