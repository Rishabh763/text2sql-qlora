"""Chat prompt construction (zero-shot and k-shot)."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from text2sql.data.spider import SpiderExample
from text2sql.sqltext import with_semicolon

SYSTEM_PROMPT = (
    "You are a SQLite expert. Given a database schema and a question, "
    "output exactly one SQLite query and nothing else."
)

Message = dict[str, str]


@dataclass(frozen=True)
class Shot:
    """A solved example used as an in-context demonstration."""

    schema: str
    question: str
    sql: str
    db_id: str


def user_message(schema: str, question: str) -> str:
    """Render the user turn."""
    return f"### Schema\n{schema}\n### Question\n{question}"


def build_messages(
    schema: str,
    question: str,
    sql: str | None = None,
    shots: Sequence[Shot] = (),
) -> list[Message]:
    """Build chat messages; include the assistant turn only when ``sql`` is given."""
    messages: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot in shots:
        messages.append({"role": "user", "content": user_message(shot.schema, shot.question)})
        messages.append({"role": "assistant", "content": with_semicolon(shot.sql)})
    messages.append({"role": "user", "content": user_message(schema, question)})
    if sql is not None:
        messages.append({"role": "assistant", "content": with_semicolon(sql)})
    return messages


class FewShotSelector:
    """Pick k demonstrations from TRAIN databases, never from the target database.

    Selection is deterministic per (seed, question) and uses k distinct databases, so a
    prompt shows varied schemas and does not depend on evaluation order.
    """

    def __init__(self, train_examples: Sequence[SpiderExample], seed: int = 42) -> None:
        wrong = {e.split for e in train_examples} - {"train"}
        if wrong:
            raise ValueError(f"few-shot examples must come from train, got {sorted(wrong)}")
        self._by_db: dict[str, list[SpiderExample]] = defaultdict(list)
        for ex in train_examples:
            self._by_db[ex.db_id].append(ex)
        self._seed = seed

    def select(self, target_db: str, question: str, k: int) -> list[SpiderExample]:
        """Return ``k`` examples, each from a different database than ``target_db``."""
        pool = sorted(db for db in self._by_db if db != target_db)
        if len(pool) < k:
            raise ValueError(f"need {k} databases other than {target_db!r}, have {len(pool)}")
        rng = random.Random(f"{self._seed}|{target_db}|{question}")
        return [rng.choice(self._by_db[db]) for db in rng.sample(pool, k)]
