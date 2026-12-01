import sqlite3

import pytest

from text2sql.data import schema as S
from text2sql.data.schema import serialize_schema


@pytest.fixture(autouse=True)
def _fresh_cache():
    S.clear_cache()


def test_contains_tables_keys_and_rows(shop_db):
    text = serialize_schema(shop_db)
    assert text.count("CREATE TABLE") == 2
    assert "id INTEGER PRIMARY KEY" in text
    assert "PRIMARY KEY (order_id, customer_id)" in text
    assert "FOREIGN KEY (customer_id) REFERENCES customer(id)" in text
    assert "1 | Ann | Oslo" in text and "3 | Cy | NULL" in text
    assert "4 | Di" not in text  # only three rows
    assert "surrogate key" not in text  # DDL comments stripped


def test_serialized_ddl_is_executable(shop_db):
    con = sqlite3.connect(":memory:")
    con.executescript(serialize_schema(shop_db))
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
    assert {"customer", "order item"} <= names


def test_zero_rows_and_internal_tables(tmp_path):
    path = tmp_path / "a.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, sqlite TEXT)")
    con.execute("INSERT INTO t(sqlite) VALUES ('x')")
    con.commit()
    con.close()
    text = serialize_schema(path, sample_rows=0)
    assert "sample row" not in text and "sqlite_sequence" not in text


def test_budget_steps_in_order(tmp_path):
    path = tmp_path / "long.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (a TEXT DEFAULT '" + "d" * 80 + "')")
    con.executemany("INSERT INTO t VALUES (?)", [("x" * 90,)] * 3)
    con.commit()
    con.close()
    count = S.make_token_counter(None)
    sizes = {n: count(serialize_schema(path, sample_rows=n)) for n in (0, 1, 2, 3)}
    assert "3 sample row(s)" in serialize_schema(path, max_tokens=sizes[3])
    assert "2 sample row(s)" in serialize_schema(path, max_tokens=sizes[2])
    assert "x" * 90 in serialize_schema(path, max_tokens=sizes[1])
    truncated = serialize_schema(path, max_tokens=sizes[1] - 1)
    assert "x" * 90 not in truncated and "xxx..." in truncated
    bare = serialize_schema(path, max_tokens=sizes[0])
    assert "sample row" not in bare and "d" * 80 in bare
    shortest = serialize_schema(path, max_tokens=5)
    assert "d" * 80 not in shortest and "CREATE TABLE t" in shortest


def test_uses_tokenizer_for_budget(shop_db):
    class Words:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    full = serialize_schema(shop_db)
    assert serialize_schema(shop_db, max_tokens=10_000, tokenizer=Words()) == full
    assert "sample" not in serialize_schema(shop_db, max_tokens=1, tokenizer=Words())


def test_values_cannot_close_comment_and_bad_utf8(tmp_path):
    path = tmp_path / "evil.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (a TEXT, b BLOB)")
    con.execute("INSERT INTO t VALUES ('*/ DROP TABLE t; /*', x'00')")
    con.execute("INSERT INTO t VALUES (CAST(x'ff6869' AS TEXT), NULL)")
    con.commit()
    con.close()
    text = serialize_schema(path)
    assert text.count("*/") == 1 and "<blob>" in text and "hi | NULL" in text


def test_cache_hit_and_invalidation(shop_db, monkeypatch):
    calls = []
    real = S._read_tables
    monkeypatch.setattr(S, "_read_tables", lambda *a: calls.append(1) or real(*a))
    serialize_schema(shop_db)
    serialize_schema(shop_db)
    assert len(calls) == 1
    con = sqlite3.connect(shop_db)
    con.execute("CREATE TABLE extra (pad TEXT DEFAULT '" + "z" * 5000 + "')")
    con.commit()
    con.close()
    assert "extra" in serialize_schema(shop_db)
    assert len(calls) == 2


def test_missing_db_is_not_created(tmp_path):
    with pytest.raises(FileNotFoundError):
        serialize_schema(tmp_path / "nope.db")
    assert not (tmp_path / "nope.db").exists()
