import sqlite3

import pytest

from text2sql.data.schema import connect_readonly
from text2sql.eval.execute import execute_sql
from text2sql.serve import db_loader as L
from text2sql.serve.db_loader import SessionStore, UploadError, sanitize_identifier, unique_names


@pytest.fixture
def store():
    s = SessionStore(max_upload_bytes=200_000)
    yield s
    s.close()


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return (name, path)


def types(db):
    con = connect_readonly(db)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master ORDER BY rowid")]
        return {
            t: {r[1]: r[2] for r in con.execute(f'SELECT * FROM pragma_table_info("{t}")')}
            for t in tables
        }
    finally:
        con.close()


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("Total Sales ($)", "total_sales"),
        ("order", "order_"),
        ("2024", "c_2024"),
        ("", "column_1"),
        ("日本", "column_1"),
        ('x"; DROP TABLE t; --', "x_drop_table_t"),
        ("sqlite_master", "c_sqlite_master"),
        ("a" * 200, "a" * 60),
    ],
)
def test_sanitize(raw, want):
    assert sanitize_identifier(raw, "column_1") == want


def test_unique_names():
    assert unique_names(["A", "a", "a ", "b"], "column") == ["a", "a_2", "a_3", "b"]


def test_csv_types_and_values(store, tmp_path):
    csv = "ID,Full Name,Score,When\n1,Ann,9.5,2024-01-01\n2,Bob,,2024-02-01\n"
    session = store.create([write(tmp_path, "My Data.csv", csv)])
    assert types(session.db_path) == {
        "my_data": {"id": "INTEGER", "full_name": "TEXT", "score": "REAL", "when_": "TEXT"}
    }
    con = connect_readonly(session.db_path)
    assert con.execute("SELECT full_name, score FROM my_data ORDER BY id").fetchall() == [
        ("Ann", 9.5), ("Bob", None),
    ]  # fmt: skip
    con.close()
    assert [p.name for p in session.directory.iterdir()] == ["data.sqlite"]


def test_multiple_csvs_with_clashing_names(store, tmp_path):
    (tmp_path / "d").mkdir()
    files = [
        write(tmp_path, "sales.csv", "a,b\n1,2\n"),
        ("../../Sales.csv", write(tmp_path / "d", "s.csv", "c\n3\n")[1]),
    ]
    assert set(types(store.create(files).db_path)) == {"sales", "sales_2"}


@pytest.mark.parametrize(
    ("data", "columns"),
    [
        ("a;b\n1;2\n", ["a", "b"]),
        ("a\tb\n1\t2\n", ["a", "b"]),
        ("a,a,\n1,2,3\n", ["a", "a_2", "column_3"]),
        ("only\n1\n2\n", ["only"]),
        ("a,b\n", ["a", "b"]),
        ('a,b\n"x, y","multi\nline"\n', ["a", "b"]),
        ("a,b\r\n1,2\r\n", ["a", "b"]),
        (b"\xef\xbb\xbfa,b\n1,2\n", ["a", "b"]),
        (b"name,city\nJos\xe9,M\xfcnchen\n", ["name", "city"]),
    ],
)
def test_csv_variants(store, tmp_path, data, columns):
    session = store.create([write(tmp_path, "t.csv", data)])
    assert list(types(session.db_path)["t"]) == columns


def test_csv_content_cannot_inject_sql(store, tmp_path):
    evil = 'a"); DROP TABLE t; --,b\n"\'); DROP TABLE t; --",1\n'
    path = write(tmp_path, "t.csv", evil)[1]
    session = store.create([('t"; DROP TABLE x; --.csv', path)])
    assert list(types(session.db_path)) == ["t_drop_table_x"]


def test_sqlite_upload_is_copied_and_read_only(store, shop_db):
    session = store.create([("shop.db", shop_db)])
    assert session.db_path != shop_db
    con = connect_readonly(session.db_path)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        con.execute("DELETE FROM customer")
    con.close()


def test_rejects_bad_uploads(store, shop_db, tmp_path):
    empty_db = tmp_path / "empty.db"
    con = sqlite3.connect(empty_db)
    con.execute("PRAGMA user_version = 1")
    con.commit()
    con.close()
    truncated = shop_db.read_bytes()[:100]
    cases = [
        [],
        [("e.db", empty_db)],
        [write(tmp_path, "fake.sqlite", b"not a database at all")],
        [write(tmp_path, "hdr.db", b"SQLite format 3\x00" + b"\xff" * 500)],
        [write(tmp_path, "trunc.db", truncated)],
        [write(tmp_path, "x.exe", b"MZ")],
        [write(tmp_path, "zero.csv", b"")],
        [("a.db", shop_db), ("b.db", shop_db)],
        [("a.db", shop_db), write(tmp_path, "x.csv", "a\n1\n")],
        [write(tmp_path, "noext", "a,b\n1,2\n")],
        [write(tmp_path, "big.csv", b"a\n" + b"1\n" * 150_000)],
    ]
    for files in cases:
        with pytest.raises(UploadError):
            store.create(files)
    assert not any(store._root.iterdir())  # nothing left behind


def test_database_without_tables_rejected(store, tmp_path):
    path = tmp_path / "v.db"
    con = sqlite3.connect(path)
    con.execute("CREATE VIEW v AS SELECT 1")
    con.commit()
    con.close()
    with pytest.raises(UploadError, match="no tables"):
        store.create([("v.db", path)])


def test_limits_constant():
    assert L.MAX_UPLOAD_BYTES == 50 * 1024 * 1024


def test_expiry_and_capacity(shop_db):
    store = SessionStore(ttl_seconds=1000, max_sessions=2)
    try:
        ids = [store.create([("s.db", shop_db)]).session_id for _ in range(3)]
        assert store.get(ids[0]) is None and store.get(ids[2])
        session = store.get(ids[1])
        session.last_used -= 2000
        assert store.get(ids[1]) is None
        assert not session.directory.exists()
    finally:
        store.close()


def test_wal_mode_database_is_readable(store, tmp_path):
    path = tmp_path / "wal.db"
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode = WAL")
    con.execute("CREATE TABLE t (a)")
    con.execute("INSERT INTO t VALUES (7)")
    con.commit()
    con.close()
    session = store.create([("wal.db", path)])
    assert execute_sql(session.db_path, "SELECT a FROM t").rows == [(7,)]
