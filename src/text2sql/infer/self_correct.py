"""Execution-guided self-correction: one re-prompt with the database error appended."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from text2sql.data.prompt import Message
from text2sql.infer.generate import MAX_NEW_TOKENS, Generator
from text2sql.sqltext import clean_sql, with_semicolon

MAX_ERROR_CHARS = 500
MAX_HINT_CHARS = 4000
_UNKNOWN_NAME = re.compile(r"no such (?:table|column)", re.IGNORECASE)


@dataclass(frozen=True)
class Correction:
    """A failed query to retry."""

    messages: list[Message]
    sql: str
    error: str
    hint: str = ""  # ``schema_hint()`` text, used only for unknown table/column errors


def correction_messages(
    messages: Sequence[Message], sql: str, error: str, hint: str = ""
) -> list[Message]:
    """Append the failed query and its error to the conversation.

    When the error is an unknown table or column and ``hint`` is given, the retry also lists
    the real tables and columns, so the model does not invent another name.
    """
    names = ""
    if hint and _UNKNOWN_NAME.search(error):
        names = f"The database has only these tables and columns:\n{hint[:MAX_HINT_CHARS]}\n"
    return [
        *messages,
        {"role": "assistant", "content": with_semicolon(sql)},
        {
            "role": "user",
            "content": (
                f"The query failed with this SQLite error:\n{error[:MAX_ERROR_CHARS]}\n"
                f"{names}"
                "Output exactly one corrected SQLite query and nothing else."
            ),
        },
    ]


def self_correct(
    generator: Generator,
    failures: Sequence[Correction],
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[str]:
    """Retry each failure exactly once (greedy); return cleaned SQL in order."""
    if not failures:
        return []
    prompts = [correction_messages(f.messages, f.sql, f.error, f.hint) for f in failures]
    outputs = generator.generate(prompts, max_new_tokens=max_new_tokens)
    return [clean_sql(group[0]) for group in outputs]
