import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from text2sql.eval.execute import ExecutorPool, SQLExecutor, execute_sql

SLOW = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"


@pytest.fixture(scope="module")
def executor():
    ex = SQLExecutor()
    yield ex
    ex.close()


def test_rows_and_columns(executor, shop_db):
    res = executor.run(shop_db, "SELECT id, name AS n, city FROM customer ORDER BY id")
    assert res.ok and res.columns == ["id", "n", "city"]
    assert res.rows[0] == (1, "Ann", "Oslo") and res.rows[2] == (3, "Cy", None)


@pytest.mark.parametrize(
    ("sql", "kind"),
    [
        ("SELEC 1", "syntax"),
        ("SELECT (1", "syntax"),
        ("SELECT 1; SELECT 2", "syntax"),
        ("", "syntax"),
        ("-- nothing", "syntax"),
        ("SELECT nope FROM customer", "runtime"),
        ("SELECT * FROM missing", "runtime"),
        ("SELECT max(id, name", "syntax"),
    ],
)
def test_error_types(executor, shop_db, sql, kind):
    res = executor.run(shop_db, sql)
    assert not res.ok and res.error_type == kind and res.error


def test_timeout_then_recovers(executor, shop_db):
    start = time.monotonic()
    res = executor.run(shop_db, SLOW, timeout=0.7)
    assert res.error_type == "timeout" and time.monotonic() - start < 5
    assert executor.run(shop_db, "SELECT 1").rows == [(1,)]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM customer",
        "DROP TABLE customer",
        "CREATE TABLE x (a)",
        "ATTACH DATABASE 'evil.db' AS e",
        "PRAGMA table_info(customer)",
        "SELECT * FROM pragma_table_info('customer')",
        "SELECT load_extension('x')",
        "WITH a AS (SELECT 1) UPDATE customer SET name = 'x'",
    ],
)
def test_worker_is_read_only(executor, shop_db, sql, tmp_path):
    assert not executor.run(shop_db, sql).ok
    con = sqlite3.connect(shop_db)
    assert con.execute("SELECT count(*) FROM customer WHERE name <> 'x'").fetchone() == (4,)
    con.close()
    assert not (tmp_path / "evil.db").exists()


def test_row_limits(executor, shop_db):
    q = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c LIMIT 5000) SELECT x FROM c"
    assert executor.run(shop_db, q, max_rows=100).error_type == "runtime"
    assert len(executor.run(shop_db, q, max_rows=100, truncate=True).rows) == 100


def test_value_types_roundtrip(executor, shop_db):
    res = executor.run(shop_db, "SELECT x'0aff', 1.5, 'héß\n\"', NULL, 9007199254740993, 9e999")
    assert res.rows == [(b"\x0a\xff", 1.5, 'héß\n"', None, 9007199254740993, float("inf"))]


def test_huge_cell_rejected(executor, shop_db):
    assert executor.run(shop_db, "SELECT zeroblob(100000000)").error_type == "runtime"


def test_missing_db(executor, tmp_path):
    assert executor.run(tmp_path / "no.db", "SELECT 1").error_type == "runtime"
    assert not (tmp_path / "no.db").exists()


def test_default_executor_and_pool(shop_db):
    assert execute_sql(shop_db, "SELECT 2").rows == [(2,)]
    pool = ExecutorPool(2)
    try:
        with ThreadPoolExecutor(4) as threads:
            got = list(threads.map(lambda i: pool.run(shop_db, f"SELECT {i}").rows, range(8)))
        assert got == [[(i,)] for i in range(8)]
    finally:
        pool.close()
