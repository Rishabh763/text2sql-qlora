"""Shared fixtures."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest


@pytest.fixture
def shop_db(tmp_path: Path) -> Path:
    """A tiny database with a primary key, a composite key and foreign keys."""
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE customer (
            id INTEGER PRIMARY KEY, -- surrogate key
            name TEXT NOT NULL,
            city TEXT
        );
        CREATE TABLE "order item" (
            order_id INTEGER,
            customer_id INTEGER,
            amount REAL,
            PRIMARY KEY (order_id, customer_id),
            FOREIGN KEY (customer_id) REFERENCES customer(id)
        );
        INSERT INTO customer VALUES (1,'Ann','Oslo'),(2,'Bob','Rome'),(3,'Cy',NULL),(4,'Di','Oslo');
        INSERT INTO "order item" VALUES (10,1,9.5),(11,1,20.0),(12,2,5.25);
        """
    )
    con.commit()
    con.close()
    return path
