"""Ingestion layer: read raw JSON records from files or directories.

Supports two on-disk formats:
  * a single JSON file containing a list of record objects
  * JSON Lines (.jsonl), one record object per line
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


def _read_json_array(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array of records")
    return data


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                # Don't crash the whole run on one bad line; report and skip.
                logger.warning("Skipping malformed JSONL line %d in %s: %s",
                               line_no, path, exc)


def ingest_path(path: str | Path) -> list[dict]:
    """Load every record reachable from ``path``.

    ``path`` may be a single .json / .jsonl file or a directory containing them.
    """
    path = Path(path)
    records: list[dict] = []

    if path.is_dir():
        files = sorted([*path.glob("*.json"), *path.glob("*.jsonl")])
    else:
        files = [path]

    if not files:
        raise FileNotFoundError(f"No JSON records found at {path}")

    for f in files:
        if f.suffix == ".jsonl":
            records.extend(_read_jsonl(f))
        else:
            records.extend(_read_json_array(f))
        logger.info("Ingested %d total records after reading %s", len(records), f.name)

    return records
