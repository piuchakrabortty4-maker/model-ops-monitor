"""Concept drift over time: sliding-window performance + change detection.

Data drift (P(X) moved) is visible without labels; concept drift
(P(y|X) moved) only shows up as performance decay once labels arrive.
Two classic sequential change detectors are implemented by hand on the
time-ordered error stream (1 = wrong prediction, 0 = correct):

- Page-Hinkley: accumulates deviations of the error rate from its
  running mean (minus a slack ``delta``); an alarm fires when the
  cumulative sum climbs ``threshold`` above its historical minimum.
  Sensitive to sustained increases, ignores brief noise.
- One-sided CUSUM: accumulates excess error above a target rate
  (estimated from the first part of the stream) plus slack; alarm at
  ``threshold``. Simple, well understood in operations/QC contexts.

Both are deterministic given the stream, which keeps alerts explainable.
"""
from __future__ import annotations

from typing import List, Sequence

from .ingest import column_values
from .metrics import classification_metrics


def _ordered(records: List[dict], config: dict) -> List[dict]:
    ts = config["timestamp_column"]
    return sorted(records, key=lambda r: str(r.get(ts, "")))


def error_stream(records: List[dict], config: dict) -> List[int]:
    """Time-ordered 1/0 errors for records that have both pred and label."""
    pred, label = config["prediction_column"], config["label_column"]
    errors = []
    for record in _ordered(records, config):
        p, y = record.get(pred), record.get(label)
        if p is None or p == "" or y is None or y == "":
            continue
        errors.append(0 if str(p) == str(y) else 1)
    return errors


def sliding_window_performance(records: List[dict], config: dict,
                               window_size: int = 100, step: int = 50) -> list:
    """Accuracy/precision/recall/F1 over overlapping time-ordered windows.

    Overlapping windows (step < window_size) localise *when* performance
    started decaying better than disjoint buckets, at the cost of
    correlated neighbouring points -- fine for a monitoring report.
    """
    ordered = _ordered(records, config)
    ts, pred, label = (config["timestamp_column"], config["prediction_column"],
                       config["label_column"])
    window_size = max(1, int(window_size))
    step = max(1, int(step))
    if not ordered:
        return []
    starts = list(range(0, max(1, len(ordered) - window_size + 1), step))
    if starts[-1] != len(ordered) - window_size and len(ordered) > window_size:
        starts.append(len(ordered) - window_size)  # always include the tail
    windows = []
    for start in starts:
        chunk = ordered[start:start + window_size]
        metrics = classification_metrics(column_values(chunk, pred),
                                         column_values(chunk, label))
        windows.append({
            "start_index": start,
            "start": chunk[0].get(ts),
            "end": chunk[-1].get(ts),
            **{k: (round(v, 6) if isinstance(v, float) else v)
               for k, v in metrics.items()},
        })
    return windows


def page_hinkley(errors: Sequence[int], delta: float = 0.005,
                 threshold: float = 5.0) -> dict:
    """Page-Hinkley test for an increase in the error rate.

    ``delta`` is the tolerated drift magnitude (slack); ``threshold``
    (lambda) trades detection delay against false alarms. Returns the
    first alarm index (or None) and the peak statistic.
    """
    n = len(errors)
    if n == 0:
        return {"detected": False, "alarm_index": None, "statistic": 0.0,
                "threshold": threshold, "delta": delta, "n": 0,
                "mean_error_before": None, "mean_error_after": None}
    cumulative = 0.0
    minimum = 0.0
    peak = 0.0
    alarm_index = None
    running_mean = 0.0
    for i, x in enumerate(errors):
        running_mean += (x - running_mean) / (i + 1)
        cumulative += x - running_mean - delta
        minimum = min(minimum, cumulative)
        statistic = cumulative - minimum
        peak = max(peak, statistic)
        if alarm_index is None and statistic > threshold:
            alarm_index = i
    result = {"detected": alarm_index is not None,
              "alarm_index": alarm_index,
              "statistic": round(peak, 6),
              "threshold": threshold, "delta": delta, "n": n,
              "mean_error_before": None, "mean_error_after": None}
    if alarm_index is not None:
        before, after = errors[:alarm_index + 1], errors[alarm_index + 1:]
        result["mean_error_before"] = round(sum(before) / len(before), 6)
        result["mean_error_after"] = (round(sum(after) / len(after), 6)
                                      if after else None)
    return result


def cusum(errors: Sequence[int], target: float | None = None,
          slack: float = 0.05, threshold: float = 5.0,
          baseline_fraction: float = 0.25) -> dict:
    """One-sided (upper) CUSUM for an increase in the error rate.

    ``target`` defaults to the mean error of the first
    ``baseline_fraction`` of the stream, so the detector is calibrated
    to how the model behaved at the start of the window.
    """
    n = len(errors)
    if n == 0:
        return {"detected": False, "alarm_index": None, "statistic": 0.0,
                "threshold": threshold, "target": target, "slack": slack, "n": 0}
    if target is None:
        baseline = errors[:max(1, int(n * baseline_fraction))]
        target = sum(baseline) / len(baseline)
    statistic = 0.0
    peak = 0.0
    alarm_index = None
    for i, x in enumerate(errors):
        statistic = max(0.0, statistic + x - target - slack)
        peak = max(peak, statistic)
        if alarm_index is None and statistic > threshold:
            alarm_index = i
    return {"detected": alarm_index is not None,
            "alarm_index": alarm_index,
            "statistic": round(peak, 6),
            "threshold": threshold,
            "target": round(target, 6),
            "slack": slack, "n": n}


def concept_drift_report(records: List[dict], config: dict) -> dict:
    """Sliding windows + both detectors over the current window's errors."""
    errors = error_stream(records, config)
    ph_cfg = config.get("page_hinkley") or {}
    cu_cfg = config.get("cusum") or {}
    ph = page_hinkley(errors,
                      delta=float(ph_cfg.get("delta", 0.005)),
                      threshold=float(ph_cfg.get("threshold", 5.0)))
    cu = cusum(errors,
               slack=float(cu_cfg.get("slack", 0.05)),
               threshold=float(cu_cfg.get("threshold", 5.0)))
    return {
        "labelled_rows": len(errors),
        "overall_error_rate": (round(sum(errors) / len(errors), 6)
                               if errors else None),
        "sliding_windows": sliding_window_performance(
            records, config,
            window_size=int(config.get("sliding_window_size", 100)),
            step=int(config.get("sliding_window_step", 50))),
        "page_hinkley": ph,
        "cusum": cu,
        "detected": bool(ph["detected"] or cu["detected"]),
    }
