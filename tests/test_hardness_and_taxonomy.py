import csv

import pytest

from text2sql.eval.error_taxonomy import CATEGORIES, summary_table, tag_error, write_report
from text2sql.eval.hardness import hardness

COL = [0, [0, 1, False], None]  # val_unit on a column


def parse(**over):
    base = {
        "select": [False, [[0, COL]]],
        "from": {"table_units": [["table_unit", 0]], "conds": []},
        "where": [],
        "groupBy": [],
        "having": [],
        "orderBy": [],
        "limit": None,
        "intersect": None,
        "union": None,
        "except": None,
    }
    return {**base, **over}


WHERE = [[False, 2, COL, "x", None]]
NESTED = [[False, 2, COL, parse(), None]]


@pytest.mark.parametrize(
    ("sql", "want"),
    [
        (parse(), "easy"),
        (parse(where=WHERE), "easy"),
        (parse(select=[False, [[0, COL], [0, COL]]]), "medium"),
        (parse(where=WHERE, orderBy=["desc", [COL]]), "medium"),
        (parse(where=NESTED), "hard"),
        (parse(where=WHERE, orderBy=["desc", [COL]], limit=1), "hard"),
        (parse(union=parse(), where=[*WHERE, "or", *WHERE]), "extra"),
        (parse(where=[[False, 9, COL, "x", None]], groupBy=[[0, 1, False]]), "hard"),
        (None, "unknown"),
        ({}, "unknown"),
    ],
)
def test_hardness(sql, want):
    assert hardness(sql) == want


@pytest.mark.parametrize(
    ("gold", "pred", "expected", "primary"),
    [
        ("SELECT a FROM t", "SELECT a FROM u", {"wrong_table"}, "wrong_table"),
        ("SELECT a FROM t", "SELECT b FROM t", {"wrong_column"}, "wrong_column"),
        (
            "SELECT T1.a FROM t AS T1 JOIN u AS T2 ON T1.id = T2.tid",
            "SELECT T1.a FROM t AS T1 JOIN u AS T2 ON T1.id = T2.id",
            {"join_error"},
            "join_error",
        ),
        (
            "SELECT T1.a FROM t AS T1 JOIN u AS T2 ON T1.id = T2.tid",
            "SELECT a FROM t",
            {"wrong_table", "join_error"},
            "wrong_table",
        ),
        (
            "SELECT a, count(*) FROM t GROUP BY a",
            "SELECT a, count(*) FROM t",
            {"missing_group_by"},
            "missing_group_by",
        ),
        (
            "SELECT a FROM t",
            "SELECT a FROM t GROUP BY a",
            {"extra_group_by"},
            "extra_group_by",
        ),
        (
            "SELECT max(a) FROM t",
            "SELECT min(a) FROM t",
            {"aggregation_error"},
            "aggregation_error",
        ),
        (
            "SELECT count(DISTINCT a) FROM t",
            "SELECT count(a) FROM t",
            {"aggregation_error"},
            "aggregation_error",
        ),
        (
            "SELECT a FROM t WHERE b = 'France'",
            "SELECT a FROM t WHERE b = 'france'",
            {"value_literal_mismatch"},
            "value_literal_mismatch",
        ),
        (
            'SELECT a FROM t WHERE b = "x"',
            'SELECT a FROM t WHERE b = "y"',
            {"value_literal_mismatch"},
            "value_literal_mismatch",
        ),
        (
            "SELECT a FROM t WHERE a NOT IN (SELECT b FROM u)",
            "SELECT a FROM t EXCEPT SELECT b FROM u",
            {"nesting"},
            "nesting",
        ),
        (
            "SELECT a FROM t ORDER BY a DESC LIMIT 1",
            "SELECT a FROM t ORDER BY a LIMIT 1",
            {"order_limit_distinct"},
            "order_limit_distinct",
        ),
        ("SELECT a FROM t WHERE a > 1", "SELECT a FROM t WHERE a < 1", {"other"}, "other"),
        ("SELECT a FROM t", "not sql at all", {"execution_error"}, "execution_error"),
        ("SELECT a FROM t", "", {"execution_error"}, "execution_error"),
        ("SELECT a FROM t", "DROP TABLE t", {"execution_error"}, "execution_error"),
    ],
)
def test_tags(gold, pred, expected, primary):
    tags = tag_error(gold, pred)
    assert expected <= set(tags)
    assert tags[0] == primary
    assert set(tags) <= set(CATEGORIES)


def test_equivalent_double_and_single_quotes_are_not_a_value_mismatch():
    assert tag_error('SELECT a FROM t WHERE b = "x"', "SELECT a FROM t WHERE b = 'x'") == ["other"]


def test_alias_naming_does_not_create_join_error():
    gold = "SELECT T1.a FROM t AS T1 JOIN u AS T2 ON T1.id = T2.tid WHERE T2.z > 1"
    pred = "SELECT x.a FROM t x JOIN u y ON y.tid = x.id WHERE y.z < 1"
    assert tag_error(gold, pred) == ["other"]


def test_execution_error_keeps_structural_tags():
    tags = tag_error("SELECT a FROM t", "SELECT zzz FROM t", "runtime")
    assert tags == ["execution_error", "wrong_column"]


def test_report_files(tmp_path):
    base = {"index": 0, "db_id": "d", "hardness": "easy", "question": 'q, "x"\nline'}
    records = [
        {**base, "gold": "SELECT 1", "pred": "SELECT 1", "correct": True},
        {**base, "gold": "SELECT a FROM t", "pred": "SELECT b FROM t", "correct": False},
        {**base, "gold": "SELECT a FROM t", "pred": "SELEC", "correct": False,
         "error_type": "syntax", "error": "near SELEC"},
    ]  # fmt: skip
    table = write_report(records, tmp_path)
    with open(tmp_path / "errors.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["primary"] for r in rows] == ["wrong_column", "execution_error"]
    assert rows[0]["question"] == base["question"]
    assert "| wrong_column | 1 | 50.0 | 1 |" in table
    assert "total failures" in summary_table([])
