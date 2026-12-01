import pytest
from fastapi.testclient import TestClient

from text2sql.serve.api import create_app
from text2sql.serve.db_loader import SessionStore
from text2sql.serve.service import QueryService, json_value

SLOW = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"


class MockModel:
    """Pops scripted replies and records prompts."""

    def __init__(self):
        self.replies, self.prompts = [], []

    def generate(self, prompts, **kwargs):
        self.prompts += prompts
        return [[self.replies.pop(0)] for _ in prompts]


@pytest.fixture
def model():
    return MockModel()


@pytest.fixture
def client(model):
    app = create_app(
        lambda: QueryService(model, timeout=1.0), SessionStore(max_upload_bytes=300_000)
    )
    with TestClient(app) as c:
        yield c


@pytest.fixture
def session(client, shop_db):
    res = client.post("/upload", files=[("files", ("shop.sqlite", shop_db.read_bytes()))])
    assert res.status_code == 200, res.text
    return res.json()["session_id"]


def ask(client, session, question="How many customers?"):
    return client.post("/query", json={"session_id": session, "question": question})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_preview(client, shop_db):
    res = client.post("/upload", files=[("files", ("x.db", shop_db.read_bytes()))]).json()
    assert len(res["session_id"]) == 32
    assert "CREATE TABLE customer" in res["schema_preview"] and "Ann" in res["schema_preview"]


def test_upload_csvs(client, model):
    files = [("files", ("a.csv", b"x,y\n1,2\n")), ("files", ("b.csv", b"z\nhi\n"))]
    res = client.post("/upload", files=files).json()
    assert '"a"' in res["schema_preview"] and '"b"' in res["schema_preview"]
    model.replies = ["SELECT z FROM b"]
    assert ask(client, res["session_id"]).json()["rows"] == [["hi"]]


def test_query_contract(client, model, session):
    model.replies = ["```sql\nSELECT count(*) AS n FROM customer;\n```"]
    res = ask(client, session)
    assert res.status_code == 200
    body = res.json()
    assert set(body) == {"sql", "columns", "rows", "latency_ms", "corrected"}
    assert body["columns"] == ["n"] and body["rows"] == [[4]]
    assert body["corrected"] is False and body["latency_ms"] > 0
    assert body["sql"].endswith("LIMIT 500")
    assert "CREATE TABLE customer" in model.prompts[0][-1]["content"]
    assert model.prompts[0][-1]["content"].endswith("How many customers?")


@pytest.mark.parametrize("bad", ["SELECT nope FROM customer", "SELECT FROM WHERE (", ""])
def test_one_correction_retry(client, model, session, bad):
    model.replies = [bad, "SELECT name FROM customer ORDER BY id LIMIT 1"]
    body = ask(client, session).json()
    assert body["corrected"] is True and body["rows"] == [["Ann"]]
    assert len(model.prompts) == 2 and "error" in model.prompts[1][-1]["content"]


def test_only_one_retry(client, model, session):
    model.replies = ["SELECT a", "SELECT b", "SELECT 1"]
    res = ask(client, session)
    assert res.status_code == 422 and len(model.prompts) == 2
    assert res.json()["detail"]["kind"] == "sql" and "b" in res.json()["detail"]["sql"]


@pytest.mark.parametrize(
    "sql", ["DROP TABLE customer", "PRAGMA table_list", "ATTACH 'x' AS y", "DELETE FROM customer"]
)
def test_blocked_sql_is_not_retried(client, model, session, sql):
    model.replies = [sql, "SELECT 1"]
    res = ask(client, session)
    assert res.status_code == 403 and len(model.prompts) == 1
    model.replies = ["SELECT count(*) FROM customer"]
    assert ask(client, session).json()["rows"] == [[4]]


def test_retry_output_is_guarded_too(client, model, session):
    model.replies = ["SELECT nope", "DROP TABLE customer"]
    assert ask(client, session).status_code == 403


def test_timeout(client, model, session):
    model.replies = [SLOW, "SELECT 1"]
    res = ask(client, session)
    assert res.status_code == 408 and len(model.prompts) == 1


def test_unknown_session_and_bad_input(client, session):
    assert ask(client, "0" * 32).status_code == 404
    assert ask(client, "../../etc/passwd").status_code == 422
    assert ask(client, session, "").status_code == 422
    assert ask(client, session, "   ").status_code == 422
    assert ask(client, session, "x" * 5000).status_code == 422


def test_bad_uploads(client):
    def up(name, data):
        return client.post("/upload", files=[("files", (name, data))]).status_code

    assert up("x.db", b"nope") == 422
    assert up("x.txt", b"hello") == 422
    assert up("x.csv", b"") == 422
    assert up("x.csv", b"a\n" + b"1\n" * 160_000) == 413
    assert up("x.csv", b"a\n" + b"1\n" * 400_000) == 413
    assert client.post("/upload").status_code in (411, 422)


def test_sessions_are_isolated(client, model, shop_db):
    a = client.post("/upload", files=[("files", ("a.csv", b"x\n1\n"))]).json()["session_id"]
    b = client.post("/upload", files=[("files", ("b.csv", b"y\n2\n"))]).json()["session_id"]
    model.replies = ["SELECT x FROM a", "SELECT x FROM a", "SELECT y FROM b"]
    assert ask(client, a).json()["rows"] == [[1]]
    assert ask(client, b).json()["rows"] == [[2]]  # retried onto its own table


def test_row_cap_and_json_values(client, model, session):
    model.replies = [
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n WHERE x < 900) "
        "SELECT x FROM n",
        "SELECT x'00ff', 9e999, 9007199254740993, NULL",
    ]
    assert len(ask(client, session).json()["rows"]) == 500
    assert ask(client, session).json()["rows"] == [["base64:AP8=", None, "9007199254740993", None]]
    assert json_value("x") == "x"
