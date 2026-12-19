"""Data-quality checks: missing values, schema drift, out-of-range values."""
from __future__ import annotations

from collections import Counter
from typing import List

from .ingest import column_values, columns_of


def _type_name(value) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "string"


def _dominant_type(values) -> str | None:
    types = Counter(_type_name(v) for v in values if v is not None and v != "")
    return types.most_common(1)[0][0] if types else None


def missing_rates(records: List[dict]) -> dict:
    """Fraction of missing (None/empty) values per column."""
    if not records:
        return {}
    return {
        col: sum(1 for v in column_values(records, col) if v is None or v == "") / len(records)
        for col in columns_of(records)
    }


def schema_drift(reference: List[dict], current: List[dict]) -> dict:
    """Missing/extra columns and dominant-type changes vs the reference."""
    ref_cols, cur_cols = columns_of(reference), columns_of(current)
    type_changes = {}
    for col in ref_cols:
        if col in cur_cols:
            ref_type = _dominant_type(column_values(reference, col))
            cur_type = _dominant_type(column_values(current, col))
            if ref_type and cur_type and ref_type != cur_type:
                type_changes[col] = {"reference": ref_type, "current": cur_type}
    return {
        "missing_columns": [c for c in ref_cols if c not in cur_cols],
        "extra_columns": [c for c in cur_cols if c not in ref_cols],
        "type_changes": type_changes,
    }


def out_of_range_rates(reference: List[dict], current: List[dict],
                       ranges: dict | None = None) -> dict:
    """Per numeric column, fraction of current values outside the allowed
    range. Allowed range comes from `ranges` config if given, else the
    reference window's observed [min, max]."""
    ranges = ranges or {}
    result = {}
    for col in columns_of(reference):
        ref_nums = [v for v in column_values(reference, col)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
        cur_nums = [v for v in column_values(current, col)
                    if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if not ref_nums or not cur_nums:
            continue
        low, high = ranges.get(col, [min(ref_nums), max(ref_nums)])
        outside = sum(1 for v in cur_nums if v < low or v > high)
        result[col] = {
            "rate": outside / len(cur_nums),
            "count": outside,
            "allowed_range": [low, high],
        }
    return result


def quality_report(reference: List[dict], current: List[dict],
                   ranges: dict | None = None) -> dict:
    return {
        "missing_rates_reference": missing_rates(reference),
        "missing_rates_current": missing_rates(current),
        "schema_drift": schema_drift(reference, current),
        "out_of_range": out_of_range_rates(reference, current, ranges),
    }
