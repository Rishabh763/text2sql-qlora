"""Ask one question about one database from the command line.

``python -m text2sql.infer.cli --db x.sqlite --question "..." --gguf model.gguf``
``python -m text2sql.infer.cli --db x.sqlite --question "..." --adapter outputs/.../adapter``
"""

from __future__ import annotations

import argparse
from pathlib import Path

from text2sql.data.prompt import build_messages
from text2sql.data.schema import serialize_schema
from text2sql.eval.execute import execute_sql
from text2sql.infer.generate import Generator, HFGenerator, LlamaCppGenerator
from text2sql.sqltext import clean_sql


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--gguf", type=Path, help="use llama.cpp with this GGUF file")
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args(argv)

    generator: Generator
    if args.gguf:
        generator = LlamaCppGenerator(args.gguf)
    else:
        generator = HFGenerator.from_pretrained(
            args.model, args.adapter, load_in_4bit=not args.no_4bit, batch_size=1
        )
    messages = build_messages(serialize_schema(args.db, max_tokens=1400), args.question)
    sql = clean_sql(generator.generate([messages])[0][0])
    print("SQL:", sql)
    result = execute_sql(args.db, sql, max_rows=20, truncate=True)
    if not result.ok:
        print(f"ERROR ({result.error_type}): {result.error}")
        return
    print(" | ".join(result.columns))
    for row in result.rows:
        print(" | ".join("NULL" if v is None else str(v) for v in row))


if __name__ == "__main__":
    main()
