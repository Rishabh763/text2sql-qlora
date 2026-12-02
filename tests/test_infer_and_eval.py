import json
import sqlite3
from pathlib import Path

import pytest

from text2sql.data.prompt import FewShotSelector
from text2sql.data.spider import SpiderExample
from text2sql.eval.execute import ExecutionResult
from text2sql.eval.run_eval import (
    Technique,
    build_prompts,
    evaluate,
    parse_args,
    run_name,
    write_official,
)
from text2sql.infer.self_consistency import vote
from text2sql.infer.self_correct import Correction, correction_messages, self_correct
from text2sql.utils import apply_overrides, load_yaml

ROOT = Path(__file__).resolve().parents[1]


class ScriptedGenerator:
    """Returns canned outputs keyed by a substring of the last user message."""

    def __init__(self, greedy, sampled=None):
        self.greedy, self.sampled, self.calls = greedy, sampled or {}, []

    def generate(self, prompts, *, temperature=0.0, n=1, max_new_tokens=256, seed=42):
        self.calls.append((len(prompts), temperature, n))
        table = self.sampled if temperature else self.greedy
        out = []
        for p in prompts:
            text = p[-1]["content"]
            value = next(v for k, v in table.items() if k in text)
            out.append(list(value) if temperature else [value])
        return out


def rows(*values):
    return ExecutionResult(rows=[(v,) for v in values], columns=["x"])


FAIL = ExecutionResult(error_type="runtime", error="boom")
RESULTS = {"g": rows(1), "g2": rows(1), "a": rows(2), "a2": rows(2), "b": rows(3), "bad": FAIL}


@pytest.mark.parametrize(
    ("greedy", "samples", "want"),
    [
        ("g", ["a", "a2", "b"], "a"),  # unique majority differs from greedy
        ("g", ["g2", "g2", "a"], "g"),  # majority agrees with greedy -> keep greedy text
        ("g", ["a", "b"], "g"),  # tie -> greedy
        ("g", ["a", "a", "b", "b", "g"], "g"),  # tie between two non-greedy groups
        ("g", ["bad", "bad", "bad", "a"], "a"),  # failures do not vote
        ("g", ["bad", "bad"], "g"),  # nothing executable
        ("bad", ["a", "b"], "a"),  # tie but greedy fails
        ("bad", ["bad"], "bad"),
        ("g", [], "g"),
    ],
)
def test_vote(greedy, samples, want):
    assert vote(greedy, samples, RESULTS.__getitem__) == want


def test_vote_executes_each_distinct_query_once():
    calls = []
    vote("g", ["a", "a", "a", "g"], lambda s: calls.append(s) or RESULTS[s])
    assert sorted(calls) == ["a", "g"]


def test_vote_ignores_row_order_and_float_noise():
    table = {
        "g": rows(9),
        "x": ExecutionResult(rows=[(1.00001,), (2,)]),
        "y": ExecutionResult(rows=[(2.0,), (1.0,)]),
    }
    assert vote("g", ["x", "y", "g"], table.__getitem__) == "x"


def test_correction_prompt():
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    msgs = correction_messages(base, "SELECT x", "no such column: x" + "!" * 900)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[2]["content"] == "SELECT x;"
    assert "no such column: x" in msgs[3]["content"] and len(msgs[3]["content"]) < 700
    assert len(base) == 2


def test_self_correct_retries_once_in_one_batch():
    gen = ScriptedGenerator({"e1": "```sql\nSELECT 1;\n```", "e2": "SELECT 2"})
    fails = [Correction([], "a", "e1"), Correction([], "b", "e2")]
    assert self_correct(gen, fails) == ["SELECT 1", "SELECT 2"]
    assert gen.calls == [(2, 0.0, 1)]
    assert self_correct(gen, []) == [] and len(gen.calls) == 1


@pytest.fixture
def cfg():
    return load_yaml(ROOT / "configs" / "eval.yaml")


@pytest.fixture
def dev(shop_db):
    qs = [
        ("count?", "SELECT count(*) FROM customer"),
        ("names?", "SELECT name FROM customer ORDER BY name"),
        ("cities?", "SELECT city FROM customer"),
        ("broken?", 'SELECT max(amount) FROM "order item"'),
    ]
    return [SpiderExample(i, q, s, "shop", shop_db, "dev") for i, (q, s) in enumerate(qs)]


GREEDY = {
    "no such column": 'SELECT max(amount) FROM "order item"',
    "count?": "```sql\nSELECT COUNT(id) FROM customer;\n```",
    "names?": "SELECT name FROM customer ORDER BY name DESC",
    "cities?": "SELECT city FROM customer ORDER BY id DESC",
    "broken?": 'SELECT max(price) FROM "order item"',
}


def test_evaluate_outputs(dev, cfg, tmp_path):
    out = tmp_path / "out"
    metrics = evaluate(ScriptedGenerator(GREEDY), dev, cfg, out)
    assert metrics["overall"] == {"n": 4, "correct": 2, "ex": 50.0}
    assert metrics["execution_errors"] == {"syntax": 0, "runtime": 1, "timeout": 0}
    records = [json.loads(x) for x in (out / "predictions.jsonl").read_text("utf-8").splitlines()]
    assert [r["correct"] for r in records] == [True, False, True, False]
    assert records[0]["pred"] == "SELECT COUNT(id) FROM customer"
    assert len((out / "predict.txt").read_text("utf-8").splitlines()) == 4
    assert (out / "gold.txt").read_text("utf-8").splitlines()[0].endswith("\tshop")
    for name in ("metrics.json", "errors.csv", "error_summary.md"):
        assert (out / name).is_file()


def test_evaluate_with_self_correction(dev, cfg, tmp_path):
    gen = ScriptedGenerator(GREEDY)
    metrics = evaluate(gen, dev, cfg, tmp_path, technique=Technique(self_correct=True))
    assert metrics["overall"]["correct"] == 3
    assert metrics["self_corrected"] == {"retried": 1, "now_correct": 1}
    assert gen.calls == [(4, 0.0, 1), (1, 0.0, 1)]


def test_evaluate_with_self_consistency(dev, cfg, tmp_path):
    good = "SELECT name FROM customer ORDER BY name"
    sampled = {
        "count?": ["SELECT 0", "SELECT 1", "SELECT 2"],  # tie -> greedy, correct
        "names?": [good, good, "SELECT 1"],
        "cities?": ["SELECT 1", "SELECT 1", "SELECT 1"],  # majority is wrong
        "broken?": ["oops", 'SELECT max(amount) FROM "order item"', "oops"],
    }
    gen = ScriptedGenerator(GREEDY, sampled)
    metrics = evaluate(gen, dev, cfg, tmp_path, technique=Technique(self_consistency=3))
    assert gen.calls[1] == (4, 0.7, 3)
    records = [json.loads(x) for x in (tmp_path / "predictions.jsonl").open(encoding="utf-8")]
    # Voting keys ignore row order, so greedy (DESC) is kept over the same multiset.
    assert records[1]["pred"] == GREEDY["names?"]
    assert metrics["overall"]["correct"] == 2
    assert records[3]["correct"] and not records[2]["correct"]


def test_failing_gold_raises(dev, cfg, tmp_path):
    bad = [SpiderExample(0, "count?", "SELECT nope", "shop", dev[0].db_path, "dev")]
    with pytest.raises(RuntimeError, match="gold query failed"):
        evaluate(ScriptedGenerator(GREEDY), bad, cfg, tmp_path)


def test_few_shot_prompts_exclude_target(tmp_path, cfg, shop_db):
    train = []
    for name in ("shop", "x", "y", "z"):
        path = tmp_path / f"{name}_train.sqlite"
        con = sqlite3.connect(path)
        con.execute(f"CREATE TABLE only_{name} (a)")
        con.commit()
        con.close()
        train.append(SpiderExample(0, f"tq {name}", "SELECT a", name, path, "train"))
    dev = [SpiderExample(0, "dq", "SELECT 1", "shop", shop_db, "dev")]
    prompt = build_prompts(dev, cfg, None, FewShotSelector(train))[0]
    text = "\n".join(m["content"] for m in prompt)
    assert len(prompt) == 2 + 2 * 3 and "only_shop" not in text
    assert all(f"only_{n}" in text for n in "xyz")


def test_official_format_is_one_line_per_example(tmp_path):
    recs = [
        {"pred": "SELECT a\n\tFROM t -- c", "gold": "SELECT a\tFROM t", "db_id": "d"},
        {"pred": "", "gold": "SELECT 1", "db_id": "d"},
    ]
    write_official(recs, tmp_path)
    pred = (tmp_path / "predict.txt").read_bytes()
    assert pred == b"SELECT a FROM t\nSELECT 'empty prediction'\n"
    assert (tmp_path / "gold.txt").read_text().splitlines()[0] == "SELECT a FROM t\td"


def test_cli_validation_and_run_name():
    with pytest.raises(SystemExit):
        parse_args(["--mode", "finetuned"])
    with pytest.raises(SystemExit):
        parse_args(["--mode", "zero-shot", "--adapter", "x"])
    with pytest.raises(SystemExit):
        parse_args(["--mode", "zero-shot", "--backend", "llamacpp"])
    args = parse_args(["--mode", "finetuned", "--adapter", "x", "--self-consistency", "5"])
    tech = Technique(args.self_correct, args.self_consistency)
    assert run_name(args.mode, tech, None, 3) == "finetuned+sc5"
    assert run_name("few-shot", Technique(True), "t", 3) == "few-shot-3+correct+t"
    assert run_name("finetuned", Technique(True, 0, True), None, 3) == "finetuned+correct-hint"
    with pytest.raises(SystemExit):
        parse_args(["--mode", "finetuned", "--adapter", "x", "--schema-hint"])


def test_overrides_reject_typos(cfg):
    apply_overrides(cfg, ["model.load_in_4bit=false", "seed=7"])
    assert cfg["model"]["load_in_4bit"] is False and cfg["seed"] == 7
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["model.load_4bit=true"])
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["seed"])


def test_correction_prompt_lists_schema_only_for_unknown_names():
    base = [{"role": "user", "content": "u"}]
    hint = "employees(id, name, department, salary)"
    unknown = correction_messages(
        base, "SELECT x FROM departments", "no such table: departments", hint
    )
    assert hint in unknown[-1]["content"]
    other = correction_messages(base, "SELECT x", 'near "FROM": syntax error', hint)
    assert hint not in other[-1]["content"]
    assert hint not in correction_messages(base, "SELECT x", "no such column: x")[-1]["content"]


def test_schema_hint_lists_tables_and_columns(tmp_path):
    import sqlite3

    from text2sql.data.schema import schema_hint

    db = tmp_path / "h.sqlite"
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE employees (id INTEGER, "first name" TEXT, salary REAL)')
    con.execute("CREATE TABLE dept (id INTEGER, name TEXT)")
    con.commit()
    con.close()
    assert schema_hint(db) == "employees(id, first name, salary)\ndept(id, name)"
