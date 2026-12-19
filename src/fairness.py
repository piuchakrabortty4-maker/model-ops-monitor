"""Fairness / slice analysis over a categorical column.

Aggregate accuracy can look fine while one slice (channel, region,
cohort...) is badly served. This module breaks performance and the
positive-prediction rate down by slice and flags disparities:

- accuracy gap: max - min accuracy across slices with enough rows;
- positive-rate ratio: min / max positive-prediction rate, the
  "four-fifths rule" style check (ratio < 0.8 deserves a look).

Slices below ``min_slice_n`` are reported but excluded from disparity
calculations -- a 3-row slice at 0% accuracy is noise, not evidence.
This is a monitoring signal, not a fairness audit: slice choice,
label bias and base rates all need human judgement.
"""
from __future__ import annotations

from collections import defaultdict
from typing import List, Optional

from .ingest import column_values, columns_of
from .metrics import classification_metrics


def detect_slice_column(records: List[dict], feature_columns: List[str],
                        max_categories: int = 20) -> Optional[str]:
    """First feature column that looks categorical (2..max_categories
    distinct non-numeric values). Returns None if there is none."""
    for col in feature_columns:
        values = [v for v in column_values(records, col)
                  if v is not None and v != ""]
        if not values:
            continue
        if any(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in values):
            continue
        if 2 <= len({str(v) for v in values}) <= max_categories:
            return col
    return None


def _slice_stats(records: List[dict], slice_column: str, config: dict) -> dict:
    pred, label = config["prediction_column"], config["label_column"]
    groups: dict = defaultdict(list)
    for record in records:
        value = record.get(slice_column)
        key = "(missing)" if value is None or value == "" else str(value)
        groups[key].append(record)
    total = len(records) or 1
    stats = {}
    for key in sorted(groups):
        rows = groups[key]
        metrics = classification_metrics(column_values(rows, pred),
                                         column_values(rows, label))
        positives = sum(1 for v in column_values(rows, pred)
                        if v in (1, 1.0, True, "1", "true", "True"))
        stats[key] = {
            "n": len(rows),
            "share": round(len(rows) / total, 6),
            "positive_prediction_rate": round(positives / len(rows), 6),
            **{k: (round(v, 6) if isinstance(v, float) else v)
               for k, v in metrics.items() if k != "n"},
            "labelled_n": metrics["n"],
        }
    return stats


def _disparity(stats: dict, min_slice_n: int) -> dict:
    eligible = {k: v for k, v in stats.items()
                if v["n"] >= min_slice_n and v["accuracy"] is not None}
    result = {"accuracy_gap": None, "worst_slice": None, "best_slice": None,
              "positive_rate_ratio": None, "eligible_slices": sorted(eligible)}
    if len(eligible) >= 2:
        worst = min(eligible, key=lambda k: eligible[k]["accuracy"])
        best = max(eligible, key=lambda k: eligible[k]["accuracy"])
        result["accuracy_gap"] = round(
            eligible[best]["accuracy"] - eligible[worst]["accuracy"], 6)
        result["worst_slice"] = worst
        result["best_slice"] = best
        rates = [v["positive_prediction_rate"] for v in eligible.values()]
        if max(rates) > 0:
            result["positive_rate_ratio"] = round(min(rates) / max(rates), 6)
    return result


def slice_analysis(reference: List[dict], current: List[dict], config: dict,
                   feature_columns: List[str]) -> dict:
    """Per-slice metrics for reference and current plus disparity flags."""
    slice_column = config.get("slice_column")
    if slice_column is None:
        slice_column = detect_slice_column(reference, feature_columns)
    if not slice_column or slice_column not in columns_of(reference):
        return {"slice_column": None, "slices_current": {},
                "slices_reference": {}, "disparity_current": None,
                "disparity_reference": None,
                "note": "No categorical slice column configured or detected."}
    min_slice_n = int(config.get("min_slice_n", 30))
    current_stats = _slice_stats(current, slice_column, config)
    reference_stats = _slice_stats(reference, slice_column, config)
    return {
        "slice_column": slice_column,
        "min_slice_n": min_slice_n,
        "slices_current": current_stats,
        "slices_reference": reference_stats,
        "disparity_current": _disparity(current_stats, min_slice_n),
        "disparity_reference": _disparity(reference_stats, min_slice_n),
        "small_slices": sorted(k for k, v in current_stats.items()
                               if v["n"] < min_slice_n),
        "note": ("Disparities use slices with n >= min_slice_n only. "
                 "A flag is a prompt to investigate, not proof of bias."),
    }
