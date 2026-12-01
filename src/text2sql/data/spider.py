"""Load Spider 1.0 questions and map each one to its SQLite database.

The Hub copy ``xlangai/spider`` holds ``train_spider`` (7,000 rows) and dev (1,034 rows) but
*not* ``train_others`` (1,659 rows), and it has no parsed ``sql`` field. Both come from the
official release fetched by ``scripts/download_spider.sh``, which is needed anyway for the
SQLite files.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from text2sql.utils import get_logger

logger = get_logger(__name__)

HF_DATASET = "xlangai/spider"
HF_SPLITS = {"train": "train", "dev": "validation"}
OFFICIAL_FILES = {"train": "train_spider.json", "dev": "dev.json"}
SPLIT_SEED = 42


@dataclass(frozen=True)
class SpiderExample:
    """One Spider question."""

    index: int
    question: str
    query: str
    db_id: str
    db_path: Path
    split: str
    sql: dict[str, Any] | None = field(default=None, repr=False, hash=False)  # official parse


def database_path(spider_dir: str | Path, db_id: str) -> Path:
    """Path of a database in the official release layout."""
    return Path(spider_dir) / "database" / db_id / f"{db_id}.sqlite"


def _read_json(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_questions(split: str, spider_dir: Path, source: str) -> list[dict[str, Any]]:
    """Rows for one split, with the official parse attached when it is available."""
    official_path = spider_dir / OFFICIAL_FILES[split]
    official = _read_json(official_path) if official_path.is_file() else None
    if source == "official":
        if official is None:
            raise FileNotFoundError(f"{official_path} missing; run scripts/download_spider.sh")
        return official

    from datasets import load_dataset

    rows = [dict(r) for r in load_dataset(HF_DATASET, split=HF_SPLITS[split])]
    parses = {(r["db_id"], r["question"], r["query"]): r["sql"] for r in official or []}
    missing = 0
    for row in rows:
        row["sql"] = parses.get((row["db_id"], row["question"], row["query"]))
        missing += row["sql"] is None
    if missing:
        logger.warning("%d/%d %s rows have no official parse", missing, len(rows), split)
    return rows


def load_spider(
    split: Literal["train", "dev"],
    spider_dir: str | Path = "data/spider",
    source: Literal["hf", "official"] = "hf",
    include_others: bool = True,
    require_db: bool = True,
) -> list[SpiderExample]:
    """Load a split; ``train`` is train_spider plus train_others.

    Raises ``FileNotFoundError`` when a database (or train_others.json) is missing and
    ``require_db`` is set, instead of silently training or scoring on less data.
    """
    root = Path(spider_dir)
    rows = _load_questions(split, root, source)
    if split == "train" and include_others:
        others = root / "train_others.json"
        if not others.is_file():
            raise FileNotFoundError(
                f"{others} missing (not on the Hub); run scripts/download_spider.sh "
                "or set include_others to false"
            )
        rows = rows + _read_json(others)

    examples = [
        SpiderExample(
            index=i,
            question=row["question"].strip(),
            query=row["query"].strip(),
            db_id=row["db_id"],
            db_path=database_path(root, row["db_id"]),
            split=split,
            sql=row.get("sql"),
        )
        for i, row in enumerate(rows)
    ]
    db_ids = {e.db_id for e in examples}
    absent = sorted(d for d in db_ids if not database_path(root, d).is_file())
    if absent and require_db:
        raise FileNotFoundError(
            f"{len(absent)} databases missing under {root / 'database'} (e.g. {absent[:3]}); "
            "run scripts/download_spider.sh"
        )
    logger.info("loaded %d %s examples over %d databases", len(examples), split, len(db_ids))
    return examples


def group_split(
    examples: list[SpiderExample], val_fraction: float = 0.05, seed: int = SPLIT_SEED
) -> tuple[list[SpiderExample], list[SpiderExample]]:
    """Split into (train, val) by ``db_id`` so no database is in both.

    Databases are visited in seeded random order and added to validation while the row
    count stays within ``val_fraction`` of all rows (at least one database is held out).
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    groups: dict[str, list[SpiderExample]] = defaultdict(list)
    for ex in examples:
        groups[ex.db_id].append(ex)
    if len(groups) < 2:
        raise ValueError("need at least two databases for a group split")
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    target = val_fraction * len(examples)
    held: set[str] = set()
    count = 0
    for db_id in order:
        if count + len(groups[db_id]) <= target:
            held.add(db_id)
            count += len(groups[db_id])
    if not held:
        held.add(min(order, key=lambda d: len(groups[d])))
    train = [e for e in examples if e.db_id not in held]
    val = [e for e in examples if e.db_id in held]
    return train, val
