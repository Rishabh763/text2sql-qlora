import math

import pytest

from text2sql.eval.compare import (
    execution_match,
    has_top_level_order_by,
    normalize_value,
    result_key,
    results_match,
)

PLAIN = "SELECT a FROM t"
ORDERED = "SELECT a FROM t ORDER BY a"


@pytest.mark.parametrize(
    ("pred", "gold", "sql", "want"),
    [
        # multiset semantics
        ([(1,), (2,)], [(2,), (1,)], PLAIN, True),
        ([(1,), (1,), (2,)], [(1,), (2,), (2,)], PLAIN, False),
        ([(1,), (1,)], [(1,)], PLAIN, False),
        ([], [], PLAIN, True),
        ([], [(None,)], PLAIN, False),
        ([(None,)], [(0,)], PLAIN, False),
        ([(None, 1)], [(None, 1)], PLAIN, True),
        ([(None,), (1,), ("a",)], [("a",), (None,), (1,)], PLAIN, True),
        # ordered semantics
        ([(1,), (2,)], [(1,), (2,)], ORDERED, True),
        ([(2,), (1,)], [(1,), (2,)], ORDERED, False),
        ([(1,)], [(1,), (1,)], ORDERED, False),
        # columns: order and count matter, names do not
        ([(1, "a")], [("a", 1)], PLAIN, False),
        ([(1,)], [(1, 1)], PLAIN, False),
        # numbers
        ([(1.00001,)], [(1.00002,)], PLAIN, True),
        ([(1.0001,)], [(1.0002,)], PLAIN, False),
        ([(2,)], [(2.0,)], PLAIN, True),
        ([(0.1 + 0.2,)], [(0.3,)], PLAIN, True),
        ([(-0.0,)], [(0.0,)], PLAIN, True),
        ([(-0.00001,)], [(0,)], PLAIN, True),
        ([(float("nan"),)], [(None,)], PLAIN, True),
        ([(float("inf"),)], [(float("inf"),)], PLAIN, True),
        # text is compared exactly
        ([("2",)], [(2,)], PLAIN, False),
        ([("a",)], [("A",)], PLAIN, False),
        ([("a",)], [("a ",)], PLAIN, False),
        ([("",)], [(None,)], PLAIN, False),
        ([(b"x",)], [(b"x",)], PLAIN, True),
        ([(b"x",)], [("x",)], PLAIN, False),
    ],
)
def test_execution_match(pred, gold, sql, want):
    assert execution_match(pred, gold, sql) is want
    assert execution_match(gold, pred, sql) is want


def test_lists_and_tuples_are_equivalent():
    assert results_match([[1, "a"]], [(1, "a")], ordered=False)


@pytest.mark.parametrize(
    ("sql", "want"),
    [
        ("SELECT a FROM t ORDER BY a", True),
        ("select a from t order  by a desc limit 1", True),
        ("SELECT a FROM t;", False),
        ("SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)", False),
        ("SELECT a FROM t WHERE b IN (SELECT b FROM u ORDER BY b)", False),
        ("SELECT a FROM t UNION SELECT a FROM u ORDER BY a", True),
        ("SELECT a FROM t EXCEPT SELECT a FROM u", False),
        ("WITH x AS (SELECT a FROM t ORDER BY a) SELECT a FROM x", False),
        ("WITH x AS (SELECT a FROM t) SELECT a FROM x ORDER BY 1", True),
        ("SELECT row_number() OVER (ORDER BY a) FROM t", False),
        ("SELECT 'order by' FROM t", False),
        ("SELECT a FROM t -- order by a", False),
        ("SELECT a FROM t WHERE WHERE (SELECT 1 ORDER BY 1) ORDER BY a", True),  # unparsable
        ("SELECT a FROM t WHERE WHERE (SELECT (1) ORDER BY 1)", False),  # unparsable
    ],
)
def test_top_level_order_by(sql, want):
    assert has_top_level_order_by(sql) is want


def test_normalize_value():
    assert normalize_value(1.23456) == 1.2346
    assert normalize_value(None) is None
    assert normalize_value(math.nan) is None
    assert math.copysign(1, normalize_value(-0.0)) == 1.0
    assert normalize_value("1.23456") == "1.23456"


def test_result_key_groups_equal_results():
    assert result_key([(1.0,), (None,)]) == result_key([(None,), (1,)])
    assert result_key([(1,), (1,)]) != result_key([(1,)])
    assert result_key([]) == result_key([])
