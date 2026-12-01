"""Small shared helpers: logging and YAML configuration with dotted overrides."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml


def get_logger(name: str) -> logging.Logger:
    """Return a module logger, configuring root handlers once (level from ``LOG_LEVEL``)."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=os.environ.get("LOG_LEVEL", "INFO").upper(),
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        logging.getLogger("httpx").setLevel(logging.WARNING)
    return logging.getLogger(name)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path``."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides in place (values parsed as YAML).

    Unknown keys raise ``KeyError`` so a typo cannot silently train with defaults.
    """
    for item in overrides:
        dotted, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} must look like section.key=value")
        *parents, leaf = dotted.split(".")
        node = config
        for key in parents:
            node = node[key]
        if leaf not in node:
            raise KeyError(f"unknown config key {dotted!r}")
        node[leaf] = yaml.safe_load(raw)
    return config
