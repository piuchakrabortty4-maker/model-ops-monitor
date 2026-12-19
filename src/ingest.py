"""Prediction-log ingestion for CSV and JSON (stdlib only)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List

MISSING = {"", "null", "None", "NA", "N/A", "nan", "NaN"}


def _coerce(value):
    """Convert CSV strings to int/float/None where that is unambiguous."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text in MISSING:
            return None
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            return text
    return value


def load_records(path) -> List[dict]:
    """Load prediction logs from .csv, .json (list or {"records": [...]}),
    or .jsonl/.ndjson (one JSON object per line)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            return [
                {key: _coerce(value) for key, value in row.items() if key is not None}
                for row in csv.DictReader(fh)
            ]
    if suffix in (".jsonl", ".ndjson"):
        records = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
        return records
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("records", [])
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON list of records")
        return data
    raise ValueError(f"Unsupported file type: {path} (use .csv, .json or .jsonl)")


def columns_of(records: List[dict]) -> List[str]:
    """Column names in first-seen order across all records."""
    seen: List[str] = []
    for record in records:
        for key in record:
            if key not in seen:
                seen.append(key)
    return seen


def column_values(records: List[dict], column: str) -> list:
    return [record.get(column) for record in records]
