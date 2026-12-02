"""Gradio app wiring, Space bundle, export helpers and notebook validity."""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from text2sql.serve.db_loader import SessionStore
from text2sql.serve.service import QueryService

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Model:
    def __init__(self, *replies):
        self.replies = list(replies)

    def generate(self, prompts, **kwargs):
        return [[self.replies.pop(0)] for _ in prompts]


def handlers(demo):
    return {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn}


@pytest.fixture
def app(shop_db):
    pytest.importorskip("gradio")
    module = load(ROOT / "app" / "gradio_app.py", "gradio_app_under_test")
    model = Model()
    service, store = QueryService(model), SessionStore()
    demo = module.build_app(service, store, shop_db)
    yield model, handlers(demo)
    service.close()
    store.close()


def test_app_answers_on_sample(app):
    model, fns = app
    model.replies = ["SELECT name FROM customer ORDER BY id"]
    sql, table, note = fns["on_ask"]("names?", None)
    assert sql.startswith("SELECT name") and table["name"].tolist()[0] == "Ann"
    assert "4 row(s) in" in note


def test_app_shows_blocked_sql_and_input_errors(app):
    model, fns = app
    model.replies = ["DROP TABLE customer"]
    sql, table, note = fns["on_ask"]("drop", None)
    assert sql == "DROP TABLE customer" and table.empty and "guard" in note
    assert "question must be" in fns["on_ask"]("", None)[2]


def test_app_upload_then_query_then_reset(app, tmp_path):
    model, fns = app
    csv = tmp_path / "people.csv"
    csv.write_text("name,age\nZed,9\n")
    session, schema, note = fns["on_upload"]([str(csv)], None)
    assert session and "people" in schema and "people.csv" in note
    model.replies = ["SELECT name, age FROM people"]
    assert fns["on_ask"]("who", session)[1].values.tolist() == [["Zed", 9]]
    bad = tmp_path / "x.db"
    bad.write_text("no")
    rejected = fns["on_upload"]([str(bad)], session)
    assert rejected[0] is None and "rejected" in rejected[2]
    assert "customer" in fns["on_sample"](None)[2]


def test_space_bundle_is_self_contained(tmp_path):
    space = load(ROOT / "scripts" / "deploy_space.py", "deploy_space").build(tmp_path / "space")
    files = {p.relative_to(space).as_posix() for p in space.rglob("*") if p.is_file()}
    assert {"app.py", "README.md", "requirements.txt", "samples/download_chinook.py",
            "src/text2sql/serve/guard.py", "src/text2sql/eval/sql_worker.py"} <= files  # fmt: skip
    assert not [f for f in files if f.endswith((".sqlite", ".gguf", ".pyc"))]
    assert (space / "README.md").read_text("utf-8").startswith("---\ntitle:")
    # Import the bundle in a clean interpreter, with no access to the repository.
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import text2sql.serve.service as s; print(s.__file__)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=space, capture_output=True, text=True, check=True,
        env={**os.environ, "PYTHONPATH": ""},
    ).stdout  # fmt: skip
    assert str(space / "src") in out


def test_space_readme_matches_pinned_gradio():
    text = (ROOT / "requirements" / "serve.txt").read_text()
    pin = re.search(r"^gradio==(\S+)", text, re.MULTILINE).group(1)
    assert f"sdk_version: {pin}" in (ROOT / "app" / "README.md").read_text("utf-8")


def test_export_converter_file_filter():
    export = load(ROOT / "scripts" / "export_gguf.py", "export_gguf")
    assert export._is_converter_file("llama.cpp-abc/convert_hf_to_gguf.py")
    assert export._is_converter_file("llama.cpp-abc/gguf-py/gguf/__init__.py")
    assert not export._is_converter_file("llama.cpp-abc/src/llama.cpp")
    assert len(export.LLAMA_CPP_COMMIT) == 40


@pytest.mark.parametrize("name", ["01_baseline", "02_train", "03_eval", "04_rank_ablation"])
def test_notebooks_are_valid_and_unexecuted(name):
    nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text("utf-8"))
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        assert cell["id"]
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            source = "".join(cell["source"])
            ast.parse(re.sub(r"^(\s*)[!%].*$", r"\1pass", source, flags=re.MULTILINE))


def test_notebook_cli_flags_exist():
    """Every ``-m text2sql...`` command in a notebook parses with the real CLI."""
    import shlex

    from text2sql.eval.run_eval import parse_args as eval_args
    from text2sql.train.sft import parse_args as train_args

    parsers = {"text2sql.eval.run_eval": eval_args, "text2sql.train.sft": train_args}
    seen = 0
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        for cell in json.loads(path.read_text("utf-8"))["cells"]:
            for line in "".join(cell["source"]).splitlines():
                line = line.strip().replace("{RANK}", "8")  # the one int notebook variable
                for module, parse in parsers.items():
                    if line.startswith("!") and f"-m {module}" in line:
                        parse(shlex.split(line.split(f"-m {module}", 1)[1].replace("$", "")))
                        seen += 1
    assert seen >= 7
