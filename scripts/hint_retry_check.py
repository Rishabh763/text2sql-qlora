"""Measure the schema-hint retry on the dev queries that failed to run.

Takes the greedy predictions of a finetuned run, keeps those that raised a SQLite error, and
retries each once with the GGUF model on CPU: with the plain error message, and with the error
message plus the list of real tables and columns. Prints how many become correct each way.

    python scripts/hint_retry_check.py --pred outputs/eval/finetuned/predictions.jsonl \
        --gguf model.gguf

The GGUF (Q4_K_M, llama.cpp) is not the exact 4-bit model used for the published numbers, so
use this to compare the two retry prompts with each other, not with the README table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from text2sql.data.schema import schema_hint
from text2sql.data.spider import load_spider
from text2sql.eval.compare import execution_match
from text2sql.eval.execute import SQLExecutor
from text2sql.eval.run_eval import build_prompts
from text2sql.infer.generate import LlamaCppGenerator
from text2sql.infer.self_correct import Correction, self_correct
from text2sql.utils import load_yaml


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--config", default="configs/eval.yaml")
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    records = [json.loads(line) for line in args.pred.read_text(encoding="utf-8").splitlines()]
    failed = {r["index"] for r in records if r.get("error_type") == "runtime"}
    preds = {r["index"]: r["greedy"] for r in records}
    examples = [
        ex
        for ex in load_spider("dev", cfg["data"]["spider_dir"], cfg["data"]["source"])
        if ex.index in failed
    ]
    generator = LlamaCppGenerator(args.gguf, n_ctx=8192)
    prompts = build_prompts(examples, cfg, generator)
    executor = SQLExecutor()
    counts = {}
    for label, use_hint in (("plain", False), ("hint", True)):
        fixes = []
        for ex, prompt in zip(examples, prompts, strict=True):
            error = executor.run(ex.db_path, preds[ex.index], timeout=5.0).error or "error"
            hint = schema_hint(ex.db_path) if use_hint else ""
            fixes.append(Correction(prompt, preds[ex.index], error, hint))
        retried = self_correct(generator, fixes)
        correct = runs = 0
        for ex, sql in zip(examples, retried, strict=True):
            gold = executor.run(ex.db_path, ex.query, timeout=30.0)
            pred = executor.run(ex.db_path, sql, timeout=5.0)
            runs += pred.ok
            correct += bool(pred.ok and execution_match(pred.rows, gold.rows, ex.query))
        counts[label] = {"retried": len(examples), "now_runs": runs, "now_correct": correct}
        print(label, counts[label], flush=True)
    executor.close()
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
