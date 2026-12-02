"""Evaluate execution accuracy (EX) on Spider dev.

Examples::

    python -m text2sql.eval.run_eval --mode zero-shot
    python -m text2sql.eval.run_eval --mode few-shot
    python -m text2sql.eval.run_eval --mode finetuned --adapter outputs/train/adapter \
        --self-correct --self-consistency 5

Each run writes, under ``<output_dir>/<run name>/``: ``predictions.jsonl``, ``metrics.json``,
``predict.txt`` and ``gold.txt`` (official test-suite format), ``errors.csv`` and
``error_summary.md``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from text2sql.data.prompt import FewShotSelector, Message, Shot, build_messages
from text2sql.data.schema import schema_hint, serialize_schema
from text2sql.data.spider import SpiderExample, group_split, load_spider
from text2sql.eval.compare import execution_match
from text2sql.eval.error_taxonomy import write_report
from text2sql.eval.execute import ExecutionResult, SQLExecutor
from text2sql.eval.hardness import LEVELS, hardness
from text2sql.infer.generate import Generator, HFGenerator, LlamaCppGenerator
from text2sql.infer.self_consistency import vote
from text2sql.infer.self_correct import Correction, self_correct
from text2sql.sqltext import clean_sql, to_single_line
from text2sql.utils import apply_overrides, get_logger, load_yaml

logger = get_logger(__name__)

MODES = ("zero-shot", "few-shot", "finetuned")


@dataclass(frozen=True)
class Technique:
    """Optional inference-time techniques."""

    self_correct: bool = False
    self_consistency: int = 0
    schema_hint: bool = False  # list real tables/columns when retrying after "no such ..."


def build_prompts(
    examples: Sequence[SpiderExample],
    cfg: dict[str, Any],
    tokenizer: Any | None,
    selector: FewShotSelector | None = None,
) -> list[list[Message]]:
    """Build one prompt per example (k-shot when ``selector`` is given)."""
    data = cfg["data"]

    def schema_of(path: Path, budget: int) -> str:
        return serialize_schema(path, data["sample_rows"], budget, tokenizer)

    prompts = []
    for ex in examples:
        shots: list[Shot] = []
        if selector is not None:
            for s in selector.select(ex.db_id, ex.question, data["few_shot_k"]):
                schema = schema_of(s.db_path, data["shot_schema_tokens"])
                shots.append(Shot(schema, s.question, s.query, s.db_id))
        schema = schema_of(ex.db_path, data["max_schema_tokens"])
        prompts.append(build_messages(schema, ex.question, shots=shots))
    return prompts


def predict(
    generator: Generator,
    prompts: Sequence[list[Message]],
    examples: Sequence[SpiderExample],
    executor: SQLExecutor,
    cfg: dict[str, Any],
    technique: Technique,
) -> list[dict[str, Any]]:
    """Return per-example ``{"pred", "greedy", "corrected"}``."""
    gen = cfg["generation"]
    timeout = cfg["execution"]["timeout_s"]
    limit = gen["max_new_tokens"]
    greedy = [clean_sql(g[0]) for g in generator.generate(prompts, max_new_tokens=limit)]
    final = list(greedy)

    if technique.self_consistency:
        sampled = generator.generate(
            prompts,
            temperature=gen["sc_temperature"],
            n=technique.self_consistency,
            max_new_tokens=limit,
            seed=cfg["seed"],
        )
        for i, (ex, group) in enumerate(zip(examples, sampled, strict=True)):
            final[i] = vote(
                greedy[i],
                [clean_sql(s) for s in group],
                lambda sql, db=ex.db_path: executor.run(db, sql, timeout=timeout),
            )

    corrected = [False] * len(final)
    if technique.self_correct:
        pending: list[int] = []
        failures: list[Correction] = []
        for i, ex in enumerate(examples):
            result = executor.run(ex.db_path, final[i], timeout=timeout)
            if not result.ok:
                pending.append(i)
                hint = schema_hint(ex.db_path) if technique.schema_hint else ""
                failures.append(Correction(prompts[i], final[i], result.error or "error", hint))
        logger.info("self-correction: retrying %d failed queries", len(pending))
        for i, sql in zip(pending, self_correct(generator, failures, limit), strict=True):
            final[i], corrected[i] = sql, True

    return [
        {"pred": p, "greedy": g, "corrected": c}
        for p, g, c in zip(final, greedy, corrected, strict=True)
    ]


def score(
    examples: Sequence[SpiderExample],
    predictions: Sequence[dict[str, Any]],
    executor: SQLExecutor,
    timeout: float,
) -> list[dict[str, Any]]:
    """Execute and compare; a gold query that fails raises, since EX would be meaningless."""
    gold_cache: dict[tuple[str, str], ExecutionResult] = {}
    records = []
    for ex, pred in zip(examples, predictions, strict=True):
        key = (ex.db_id, ex.query)
        if key not in gold_cache:
            gold_cache[key] = executor.run(ex.db_path, ex.query, timeout=max(timeout, 30.0))
        gold = gold_cache[key]
        if not gold.ok:
            raise RuntimeError(f"gold query failed ({gold.error}): [{ex.db_id}] {ex.query}")
        result = executor.run(ex.db_path, pred["pred"], timeout=timeout)
        records.append(
            {
                "index": ex.index,
                "db_id": ex.db_id,
                "question": ex.question,
                "gold": ex.query,
                **pred,
                "hardness": hardness(ex.sql),
                "correct": result.ok and execution_match(result.rows, gold.rows, ex.query),
                "error_type": result.error_type,
                "error": result.error,
            }
        )
    return records


def compute_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """EX overall and by hardness, plus execution error counts."""

    def ex_of(group: Sequence[dict[str, Any]]) -> dict[str, Any]:
        hits = sum(r["correct"] for r in group)
        return {
            "n": len(group),
            "correct": hits,
            "ex": round(100 * hits / len(group), 2) if group else None,
        }

    errors = {
        kind: sum(r["error_type"] == kind for r in records)
        for kind in ("syntax", "runtime", "timeout")
    }
    retried = [r for r in records if r["corrected"]]
    return {
        "overall": ex_of(records),
        "by_hardness": {
            level: ex_of(group)
            for level in (*LEVELS, "unknown")
            if (group := [r for r in records if r["hardness"] == level])
        },
        "execution_errors": errors,
        "self_corrected": {
            "retried": len(retried),
            "now_correct": sum(r["correct"] for r in retried),
        },
    }


def write_official(records: Sequence[dict[str, Any]], out_dir: Path) -> None:
    """Write ``predict.txt`` / ``gold.txt`` for taoyds/test-suite-sql-eval.

    One query per line, gold followed by a tab and the db_id. Blank lines separate
    interactions in that format, so an empty prediction becomes a query that cannot match.
    """
    with open(out_dir / "predict.txt", "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write((to_single_line(rec["pred"]) or "SELECT 'empty prediction'") + "\n")
    with open(out_dir / "gold.txt", "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(f"{to_single_line(rec['gold'])}\t{rec['db_id']}\n")


def evaluate(
    generator: Generator,
    examples: Sequence[SpiderExample],
    cfg: dict[str, Any],
    out_dir: Path,
    tokenizer: Any | None = None,
    selector: FewShotSelector | None = None,
    technique: Technique | None = None,
    run_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full pipeline and write all outputs; returns the metrics."""
    technique = technique or Technique()
    out_dir.mkdir(parents=True, exist_ok=True)
    executor = SQLExecutor()
    start = time.perf_counter()
    try:
        prompts = build_prompts(examples, cfg, tokenizer, selector)
        preds = predict(generator, prompts, examples, executor, cfg, technique)
        elapsed = time.perf_counter() - start
        records = score(examples, preds, executor, cfg["execution"]["timeout_s"])
    finally:
        executor.close()
    metrics = {
        "run": run_info or {},
        "technique": vars(technique),
        "generation_seconds": round(elapsed, 1),
        **compute_metrics(records),
        "config": cfg,
    }
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_official(records, out_dir)
    write_report(records, out_dir)
    logger.info("EX %s -> %s", metrics["overall"], out_dir)
    return metrics


def run_name(mode: str, technique: Technique, tag: str | None, k: int) -> str:
    """Directory name for a run, e.g. ``finetuned+sc5+correct``."""
    parts = [f"few-shot-{k}" if mode == "few-shot" else mode]
    if technique.self_consistency:
        parts.append(f"sc{technique.self_consistency}")
    if technique.self_correct:
        parts.append("correct-hint" if technique.schema_hint else "correct")
    if tag:
        parts.append(tag)
    return "+".join(parts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--adapter", help="LoRA adapter path or Hub id (finetuned mode)")
    parser.add_argument("--backend", choices=("hf", "llamacpp"), default="hf")
    parser.add_argument("--gguf", help="GGUF file (llamacpp backend)")
    parser.add_argument("--k", type=int, help="few-shot examples (default from config)")
    parser.add_argument("--self-correct", action="store_true")
    parser.add_argument(
        "--schema-hint",
        action="store_true",
        help="with --self-correct: list real tables/columns after a 'no such' error",
    )
    parser.add_argument("--self-consistency", type=int, default=0, metavar="N")
    parser.add_argument("--limit", type=int, help="first N examples only (smoke tests)")
    parser.add_argument("--tag", help="suffix for the run directory")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    args = parser.parse_args(argv)
    if args.backend == "llamacpp" and not args.gguf:
        parser.error("--backend llamacpp needs --gguf")
    if args.mode == "finetuned" and args.backend == "hf" and not args.adapter:
        parser.error("--mode finetuned needs --adapter (or --backend llamacpp with --gguf)")
    if args.mode != "finetuned" and args.adapter:
        parser.error("--adapter is only valid with --mode finetuned")
    if args.schema_hint and not args.self_correct:
        parser.error("--schema-hint needs --self-correct")
    if args.self_consistency < 0:
        parser.error("--self-consistency must be >= 0")
    return args


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    args = parse_args(argv)
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    if args.k is not None:
        cfg["data"]["few_shot_k"] = args.k
    data = cfg["data"]
    examples = load_spider("dev", data["spider_dir"], data["source"])
    if args.limit:
        examples = examples[: args.limit]
    selector = None
    if args.mode == "few-shot":
        train = load_spider("train", data["spider_dir"], data["source"])
        selector = FewShotSelector(group_split(train)[0], cfg["seed"])

    generator: Generator
    tokenizer: Any
    if args.backend == "llamacpp":
        generator = tokenizer = LlamaCppGenerator(args.gguf, n_ctx=8192)
    else:
        generator = HFGenerator.from_pretrained(
            cfg["model"]["name"],
            args.adapter,
            load_in_4bit=cfg["model"]["load_in_4bit"],
            batch_size=cfg["generation"]["batch_size"],
        )
        tokenizer = generator.tokenizer

    technique = Technique(args.self_correct, args.self_consistency, args.schema_hint)
    name = run_name(args.mode, technique, args.tag, data["few_shot_k"])
    metrics = evaluate(
        generator,
        examples,
        cfg,
        Path(cfg["output_dir"]) / name,
        tokenizer,
        selector,
        technique,
        run_info={
            "name": name,
            "mode": args.mode,
            "backend": args.backend,
            "model": args.gguf or cfg["model"]["name"],
            "adapter": args.adapter,
            "partial": bool(args.limit),
        },
    )
    summary = {k: metrics[k] for k in ("overall", "by_hardness", "execution_errors")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
