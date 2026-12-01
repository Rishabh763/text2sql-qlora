import json
from pathlib import Path

import pytest

from text2sql.data.prompt import SYSTEM_PROMPT, FewShotSelector, Shot, build_messages
from text2sql.data.spider import SpiderExample, group_split, load_spider


def ex(i, db, split="train"):
    return SpiderExample(i, f"q{i}", f"SELECT {i}", db, Path(f"{db}.sqlite"), split)


POOL = [ex(i, f"db{i % 40}") for i in range(400)]


def test_zero_shot_messages():
    msgs = build_messages("CREATE TABLE t(a);", "How many?")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert msgs[1]["content"] == "### Schema\nCREATE TABLE t(a);\n### Question\nHow many?"


@pytest.mark.parametrize("sql", ["SELECT 1", "SELECT 1;", "SELECT 1 ; ", "SELECT 1;;"])
def test_gold_ends_with_one_semicolon(sql):
    assert build_messages("s", "q", sql)[-1] == {"role": "assistant", "content": "SELECT 1;"}


def test_k_shot_order():
    shots = [Shot("s1", "q1", "SELECT 1", "a"), Shot("s2", "q2", "SELECT 2", "b")]
    msgs = build_messages("s", "q", shots=shots)
    assert [m["role"] for m in msgs] == ["system", *["user", "assistant"] * 2, "user"]
    assert "q1" in msgs[1]["content"] and msgs[2]["content"] == "SELECT 1;"
    assert msgs[-1]["content"].endswith("### Question\nq")


def test_selector_never_uses_target_db_and_is_deterministic():
    sel = FewShotSelector(POOL)
    for target in {e.db_id for e in POOL}:
        chosen = sel.select(target, "question", 3)
        dbs = [c.db_id for c in chosen]
        assert target not in dbs and len(set(dbs)) == 3
        assert chosen == sel.select(target, "question", 3)


def test_selector_rejects_dev_and_small_pool():
    with pytest.raises(ValueError, match="train"):
        FewShotSelector([ex(0, "a"), ex(1, "b", "dev")])
    with pytest.raises(ValueError, match="need 3"):
        FewShotSelector([ex(0, "a"), ex(1, "b")]).select("a", "q", 3)


def test_group_split_is_by_database():
    train, val = group_split(POOL)
    assert not {e.db_id for e in train} & {e.db_id for e in val}
    assert len(train) + len(val) == len(POOL)
    assert 0 < len(val) <= 0.05 * len(POOL)
    assert (train, val) == group_split(POOL)
    assert val != group_split(POOL, seed=7)[1]


def test_group_split_small_and_invalid():
    _, val = group_split([ex(0, "a"), ex(1, "a"), ex(2, "b")])
    assert [e.db_id for e in val] == ["b"]
    with pytest.raises(ValueError):
        group_split([ex(0, "a")])
    with pytest.raises(ValueError):
        group_split(POOL, val_fraction=0)


def test_load_official_layout(tmp_path):
    (tmp_path / "train_spider.json").write_text(
        json.dumps([{"question": " q ", "query": "SELECT 1", "db_id": "a", "sql": {"x": 1}}])
    )
    with pytest.raises(FileNotFoundError, match="train_others"):
        load_spider("train", tmp_path, source="official")
    (tmp_path / "train_others.json").write_text(
        json.dumps([{"question": "o", "query": "SELECT 2", "db_id": "b", "sql": {}}])
    )
    with pytest.raises(FileNotFoundError, match="databases missing"):
        load_spider("train", tmp_path, source="official")
    for db in "ab":
        (tmp_path / "database" / db).mkdir(parents=True)
        (tmp_path / "database" / db / f"{db}.sqlite").touch()
    rows = load_spider("train", tmp_path, source="official")
    assert [r.question for r in rows] == ["q", "o"]
    assert rows[0].db_path == tmp_path / "database" / "a" / "a.sqlite"
