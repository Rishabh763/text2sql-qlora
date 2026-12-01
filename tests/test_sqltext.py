import pytest

from text2sql.sqltext import clean_sql, comments, first_statement, strip_comments, to_single_line


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("SELECT 1;", "SELECT 1"),
        ("```sql\nSELECT 1;\n```", "SELECT 1"),
        ("```\nSELECT 1\n```", "SELECT 1"),
        ("```sqlite\nSELECT 1", "SELECT 1"),
        ("Here is the query:\n```sql\nSELECT a FROM t;\n```\nIt works.", "SELECT a FROM t"),
        ("SQL: SELECT 1", "SELECT 1"),
        ("The answer is:\nSELECT 1; SELECT 2", "SELECT 1"),
        ("SELECT 1; DROP TABLE t", "SELECT 1"),
        ("SELECT ';' FROM t; x", "SELECT ';' FROM t"),
        ("SELECT 'it''s; ok'; x", "SELECT 'it''s; ok'"),
        ('SELECT "a;b" FROM [c;d]; x', 'SELECT "a;b" FROM [c;d]'),
        ("WITH a AS (SELECT 1)\nSELECT * FROM a", "WITH a AS (SELECT 1)\nSELECT * FROM a"),
        (";; SELECT 1", "SELECT 1"),
        ("", ""),
        ("I cannot help", "I cannot help"),
        ("DELETE FROM t WHERE x IN (\nSELECT 1)", "DELETE FROM t WHERE x IN (\nSELECT 1)"),
    ],
)
def test_clean_sql(raw, want):
    assert clean_sql(raw) == want


def test_comment_scanning():
    sql = "SELECT '--no' /* a;b */ FROM t -- end\n"
    assert comments(sql) == ["/* a;b */", "-- end"]
    assert to_single_line(sql) == "SELECT '--no' FROM t"
    assert strip_comments("a/* open") == "a "
    assert first_statement("/* x; */ SELECT 1; y") == "/* x; */ SELECT 1"


def test_single_line_has_no_tabs_or_newlines():
    assert to_single_line("SELECT\n\ta -- c\nFROM t") == "SELECT a FROM t"
