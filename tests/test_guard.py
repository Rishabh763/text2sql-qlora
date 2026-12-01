import sqlite3

import pytest

from text2sql.eval.execute import execute_sql
from text2sql.serve.guard import GuardError, guard_sql

ALLOWED = [
    "SELECT 1",
    "select * from customer;",
    "SELECT name FROM customer WHERE city = 'Oslo' ORDER BY name",
    "WITH c AS (SELECT * FROM customer) SELECT count(*) FROM c",
    "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5) SELECT x FROM n",
    "SELECT name FROM customer UNION SELECT city FROM customer",
    "SELECT name FROM customer EXCEPT SELECT 'Ann'",
    "(SELECT name FROM customer)",
    "SELECT 'DROP TABLE customer; --' AS x",
    "SELECT 'it''s; ok'",
    'SELECT "name" FROM [customer] LIMIT 3',
    "SELECT name /* the name */ FROM customer -- trailing",
    'SELECT count(*), max(amount) FROM "order item" GROUP BY customer_id HAVING count(*) > 1',
    "SELECT row_number() OVER (ORDER BY id) FROM customer",
    "SELECT CASE WHEN id > 1 THEN 'x' ELSE 'y' END FROM customer",
    'SELECT name FROM customer WHERE id IN (SELECT customer_id FROM "order item")',
    "SELECT replace(name, 'A', 'B') FROM customer",
    "SELECT name FROM customer LIMIT 2 OFFSET 1",
    "SELECT name FROM sqlite_master",
]

REJECTED = [
    "",
    "   ;  ",
    "-- just a comment",
    "hello world",
    "DROP TABLE customer",
    "drop table customer",
    "DELETE FROM customer",
    "INSERT INTO customer VALUES (9, 'x', 'y')",
    "REPLACE INTO customer VALUES (1, 'x', 'y')",
    "INSERT INTO customer SELECT * FROM customer",
    "UPDATE customer SET name = 'x'",
    "CREATE TABLE x (a)",
    "CREATE TABLE x AS SELECT * FROM customer",
    "CREATE TRIGGER t AFTER INSERT ON customer BEGIN SELECT 1; END",
    "CREATE VIEW v AS SELECT 1",
    "ALTER TABLE customer RENAME TO c2",
    "ATTACH DATABASE 'x.db' AS x",
    "ATTACH 'x.db' AS x",
    "DETACH DATABASE x",
    "PRAGMA table_info(customer)",
    "PRAGMA writable_schema = 1",
    "VACUUM",
    "VACUUM INTO 'stolen.db'",
    "REINDEX",
    "ANALYZE",
    "BEGIN",
    "COMMIT",
    "EXPLAIN SELECT 1",
    "VALUES (1)",
    # chaining
    "SELECT 1; DROP TABLE customer",
    "SELECT 1; SELECT 2",
    "SELECT 1;;SELECT 2",
    "; DROP TABLE customer; SELECT 1",
    "SELECT 'a;b'; DELETE FROM customer",
    # comment tricks
    "SELECT 1; -- harmless\nDROP TABLE customer",
    "SELECT 1 /* ; DROP TABLE customer */",
    "SELECT 1 -- ; DROP TABLE customer",
    "SELECT 1 /* x */; /* y */ DROP TABLE customer",
    "/* SELECT 1 */ DROP TABLE customer",
    "DR/**/OP TABLE customer",
    "SELECT 1 --\n; DROP TABLE customer",
    # writes inside CTEs
    "WITH u AS (UPDATE customer SET name = 'x' RETURNING *) SELECT * FROM u",
    "WITH d AS (DELETE FROM customer RETURNING *) SELECT * FROM d",
    "WITH i AS (INSERT INTO customer VALUES (9,'a','b') RETURNING *) SELECT * FROM i",
    "WITH c AS (SELECT 1) UPDATE customer SET name = 'x'",
    "WITH c AS (SELECT 1) DELETE FROM customer",
    "WITH c AS (SELECT 1) INSERT INTO customer SELECT 9, 'a', 'b'",
    # functions and virtual tables
    "SELECT load_extension('evil.so')",
    "SELECT LOAD_EXTENSION('evil.so')",
    "SELECT name FROM customer WHERE id = (SELECT load_extension('x'))",
    "SELECT readfile('/etc/passwd')",
    "SELECT writefile('x', 'y')",
    "SELECT randomblob(1000000000)",
    "SELECT * FROM pragma_table_info('customer')",
    "SELECT * FROM pragma_database_list",
    "SELECT * FROM dbstat",
    # others
    "SELECT * INTO backup FROM customer",
    "SELECT * FROM customer WHERE id = ?",
    "SELECT * FROM customer WHERE id = :id",
    "SELECT 1\x00; DROP TABLE customer",
    "SELECT " + "1," * 6000 + "1",
    "SELECT " + "(" * 3000 + "1" + ")" * 3000,
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed_queries_run(sql, shop_db):
    result = execute_sql(shop_db, guard_sql(sql))
    assert result.ok, result.error


@pytest.mark.parametrize("sql", REJECTED, ids=lambda s: repr(s[:40]))
def test_rejected(sql):
    with pytest.raises(GuardError):
        guard_sql(sql)


def test_rejection_is_retryable_only_for_syntax():
    for sql, retryable in (("SELEC 1 FORM", None), ("SELECT (1", True), ("DROP TABLE t", False)):
        with pytest.raises(GuardError) as info:
            guard_sql(sql)
        if retryable is not None:
            assert info.value.retryable is retryable


@pytest.mark.parametrize(
    ("sql", "ending"),
    [
        ("SELECT a FROM t", "LIMIT 500"),
        ("SELECT a FROM t ORDER BY a", "ORDER BY a LIMIT 500"),
        ("SELECT a FROM t UNION SELECT b FROM u", "LIMIT 500"),
        ("SELECT a FROM t LIMIT 7", "LIMIT 7"),
        ("SELECT a FROM (SELECT a FROM t LIMIT 3)", "LIMIT 500"),
        ("SELECT a FROM t LIMIT 100000", ") AS q LIMIT 500"),
        ("SELECT a FROM t LIMIT -1", ") AS q LIMIT 500"),
        ("SELECT a FROM t LIMIT 1e9", ") AS q LIMIT 500"),
        ("SELECT a FROM t LIMIT (SELECT 99999)", ") AS q LIMIT 500"),
    ],
)
def test_outer_limit(sql, ending):
    assert guard_sql(sql).endswith(ending)


def test_comments_never_reach_sqlite():
    out = guard_sql("SELECT a /* hidden */ FROM t -- tail")
    assert "hidden" not in out and "--" not in out and "/*" not in out


def test_limit_bounds_rows_and_keeps_order(tmp_path):
    path = tmp_path / "n.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE n (x INTEGER)")
    con.executemany("INSERT INTO n VALUES (?)", [(i,) for i in range(2000)])
    con.commit()
    con.close()
    for sql in ("SELECT x FROM n ORDER BY x DESC", "SELECT x FROM n ORDER BY x DESC LIMIT -1"):
        rows = execute_sql(path, guard_sql(sql)).rows
        assert len(rows) == 500 and rows[0] == (1999,) and rows[-1] == (1500,)


def test_duplicate_column_names_survive(shop_db):
    sql = (
        'SELECT c.id, o.customer_id AS id FROM customer c JOIN "order item" o ON c.id=o.customer_id'
    )
    assert execute_sql(shop_db, guard_sql(sql)).columns == ["id", "id"]
