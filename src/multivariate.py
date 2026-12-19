"""Multivariate drift: correlation-structure shift between windows.

Univariate PSI/KL/KS can all look stable while the *joint* distribution
changes -- e.g. income stops rising with tenure. This module compares
the Pearson correlation matrix of the numeric features in the reference
window against the current window and reports which feature pairs moved
most. Pure stdlib, implemented from scratch.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .ingest import column_values


def pearson_correlation(xs: Sequence, ys: Sequence) -> Optional[float]:
    """Pearson r over paired numeric values; None if undefined.

    Pairs where either side is missing/non-numeric are dropped. Returns
    None with fewer than 3 pairs or zero variance on either side (r is
    genuinely undefined there, and inventing 0 would hide that).
    """
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if isinstance(x, (int, float)) and not isinstance(x, bool)
             and isinstance(y, (int, float)) and not isinstance(y, bool)
             and math.isfinite(x) and math.isfinite(y)]
    n = len(pairs)
    if n < 3:
        return None
    mean_x = sum(p[0] for p in pairs) / n
    mean_y = sum(p[1] for p in pairs) / n
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    sxx = sum((x - mean_x) ** 2 for x, _ in pairs)
    syy = sum((y - mean_y) ** 2 for _, y in pairs)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def numeric_columns(records: List[dict], candidates: List[str]) -> List[str]:
    """Candidate columns whose non-missing values are (mostly) numeric."""
    result = []
    for col in candidates:
        values = [v for v in column_values(records, col)
                  if v is not None and v != ""]
        numeric = [v for v in values
                   if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if values and len(numeric) == len(values) and len(set(numeric)) > 2:
            result.append(col)
    return result


def correlation_matrix(records: List[dict], columns: List[str]) -> dict:
    """{col_a: {col_b: r or None}} for the given numeric columns."""
    values = {col: column_values(records, col) for col in columns}
    return {
        a: {b: (1.0 if a == b else pearson_correlation(values[a], values[b]))
            for b in columns}
        for a in columns
    }


def correlation_shift(reference: List[dict], current: List[dict],
                      feature_columns: List[str]) -> dict:
    """Compare reference vs current correlation structure.

    Returns the per-pair shifts (sorted by magnitude), the maximum and
    mean absolute shift, and the Frobenius norm of the off-diagonal
    difference matrix as a single summary of joint-distribution change.
    Pairs whose correlation is undefined in either window are listed
    under ``skipped_pairs`` rather than silently treated as zero.
    """
    columns = [c for c in numeric_columns(reference, feature_columns)
               if c in numeric_columns(current, feature_columns)]
    ref_matrix = correlation_matrix(reference, columns)
    cur_matrix = correlation_matrix(current, columns)

    pairs, skipped = [], []
    squared = 0.0
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            ref_r, cur_r = ref_matrix[a][b], cur_matrix[a][b]
            if ref_r is None or cur_r is None:
                skipped.append(f"{a}~{b}")
                continue
            shift = cur_r - ref_r
            squared += 2 * shift ** 2  # both triangles of the matrix
            pairs.append({
                "pair": f"{a}~{b}",
                "features": [a, b],
                "reference_correlation": round(ref_r, 6),
                "current_correlation": round(cur_r, 6),
                "shift": round(shift, 6),
                "abs_shift": round(abs(shift), 6),
            })
    pairs.sort(key=lambda p: p["abs_shift"], reverse=True)
    return {
        "numeric_features": columns,
        "pairs": pairs,
        "skipped_pairs": skipped,
        "max_abs_shift": pairs[0]["abs_shift"] if pairs else None,
        "mean_abs_shift": (round(sum(p["abs_shift"] for p in pairs) / len(pairs), 6)
                           if pairs else None),
        "frobenius_norm": round(math.sqrt(squared), 6) if pairs else None,
    }
