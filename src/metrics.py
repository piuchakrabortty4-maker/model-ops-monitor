"""Drift and classification metrics, implemented from scratch (stdlib only).

All functions are pure and deterministic so they are easy to unit-test
against hand-computed values.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, List, Sequence

EPS = 1e-6


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _numeric(values: Iterable) -> List[float]:
    return [float(v) for v in values if _is_number(v)]


def _quantile_edges(sorted_values: Sequence[float], bins: int) -> List[float]:
    """Interior bin edges from reference quantiles (duplicates removed)."""
    n = len(sorted_values)
    edges: List[float] = []
    for i in range(1, bins):
        idx = min(n - 1, max(0, int(round(i * n / bins)) - 1))
        edge = sorted_values[idx]
        if not edges or edge > edges[-1]:
            edges.append(edge)
    return edges


def _bin_counts(values: Sequence[float], edges: Sequence[float]) -> List[int]:
    counts = [0] * (len(edges) + 1)
    for v in values:
        placed = False
        for i, edge in enumerate(edges):
            if v <= edge:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    return counts


def _distributions(reference, current, bins: int = 10):
    """Return (ref_probs, cur_probs) over shared bins/categories.

    Numeric data with many distinct values is binned by reference
    quantiles; anything else (categorical, binary, low-cardinality)
    is treated as discrete categories over the union of values.
    """
    ref_num, cur_num = _numeric(reference), _numeric(current)
    ref_all = [v for v in reference if v is not None and v != ""]
    cur_all = [v for v in current if v is not None and v != ""]
    numeric = (
        len(ref_num) == len(ref_all)
        and len(cur_num) == len(cur_all)
        and len(set(ref_num)) > bins
    )
    if numeric:
        edges = _quantile_edges(sorted(ref_num), bins)
        ref_counts = _bin_counts(ref_num, edges)
        cur_counts = _bin_counts(cur_num, edges)
    else:
        categories = sorted({str(v) for v in ref_all} | {str(v) for v in cur_all})
        ref_counter = Counter(str(v) for v in ref_all)
        cur_counter = Counter(str(v) for v in cur_all)
        ref_counts = [ref_counter.get(c, 0) for c in categories]
        cur_counts = [cur_counter.get(c, 0) for c in categories]
    ref_total = sum(ref_counts) or 1
    cur_total = sum(cur_counts) or 1
    ref_probs = [max(c / ref_total, EPS) for c in ref_counts]
    cur_probs = [max(c / cur_total, EPS) for c in cur_counts]
    return ref_probs, cur_probs


def population_stability_index(reference, current, bins: int = 10) -> float:
    """PSI = sum((cur% - ref%) * ln(cur% / ref%)) over shared bins.

    Conventional reading: < 0.1 stable, 0.1-0.25 moderate shift,
    > 0.25 significant shift. Identical distributions give 0.
    """
    ref_probs, cur_probs = _distributions(reference, current, bins)
    return sum(
        (cur - ref) * math.log(cur / ref)
        for ref, cur in zip(ref_probs, cur_probs)
    )


def kl_divergence(reference, current, bins: int = 10) -> float:
    """KL(current || reference) in nats, over the same bins as PSI.

    Asymmetric by design: it measures how surprising the current
    distribution is if you believed the reference distribution.
    """
    ref_probs, cur_probs = _distributions(reference, current, bins)
    return sum(cur * math.log(cur / ref) for ref, cur in zip(ref_probs, cur_probs))


def ks_statistic(reference, current) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: max |ECDF_ref - ECDF_cur|.

    Numeric only; returns 0.0 when either side has no numeric values.
    Range is [0, 1]; identical samples give 0.
    """
    ref = sorted(_numeric(reference))
    cur = sorted(_numeric(current))
    if not ref or not cur:
        return 0.0
    i = j = 0
    d_max = 0.0
    # Walk the merged sorted values, advancing both ECDFs past ties.
    merged = sorted(set(ref) | set(cur))
    for value in merged:
        while i < len(ref) and ref[i] <= value:
            i += 1
        while j < len(cur) and cur[j] <= value:
            j += 1
        d_max = max(d_max, abs(i / len(ref) - j / len(cur)))
    return d_max


def _as_positive(value) -> bool:
    return value in (1, 1.0, True, "1", "true", "True", "yes", "positive")


def classification_metrics(predictions, labels) -> dict:
    """Accuracy / precision / recall / F1 for binary predictions.

    Pairs with a missing label or prediction are skipped. Precision and
    recall treat 1 / "1" / True as the positive class.
    """
    pairs = [
        (p, l) for p, l in zip(predictions, labels)
        if p is not None and p != "" and l is not None and l != ""
    ]
    if not pairs:
        return {"n": 0, "accuracy": None, "precision": None, "recall": None, "f1": None}
    correct = sum(1 for p, l in pairs if str(p) == str(l) or _as_positive(p) == _as_positive(l) and str(p) in ("0", "1", "0.0", "1.0") and str(l) in ("0", "1", "0.0", "1.0"))
    tp = sum(1 for p, l in pairs if _as_positive(p) and _as_positive(l))
    fp = sum(1 for p, l in pairs if _as_positive(p) and not _as_positive(l))
    fn = sum(1 for p, l in pairs if not _as_positive(p) and _as_positive(l))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n": len(pairs),
        "accuracy": correct / len(pairs),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def ks_p_value(d_statistic: float, n_reference: int, n_current: int):
    """Approximate two-sample KS p-value (asymptotic Kolmogorov law).

    Uses the standard Marsaglia-Tsang-Wang style correction
    lambda = (sqrt(Ne) + 0.12 + 0.11/sqrt(Ne)) * D with
    Ne = n*m/(n+m), then p = 2 * sum_k (-1)^(k-1) exp(-2 k^2 lambda^2).

    Caveats, stated plainly: this is the asymptotic approximation, it
    assumes continuous distributions (ties make it approximate), and a
    tiny p-value at large n does NOT mean the shift matters -- that is
    why the monitor alerts on effect size (D itself) and reports the
    p-value only as supporting evidence. Returns None for empty samples.
    """
    if n_reference <= 0 or n_current <= 0:
        return None
    if d_statistic <= 0:
        return 1.0
    n_eff = n_reference * n_current / (n_reference + n_current)
    root = math.sqrt(n_eff)
    lam = (root + 0.12 + 0.11 / root) * d_statistic
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * (k * lam) ** 2)
        total += term if k % 2 == 1 else -term
        if term < 1e-12:
            break
    return min(1.0, max(0.0, 2.0 * total))


PSI_CONFIDENCE_NOTE = (
    "PSI has no closed-form confidence interval in this tool: it is a "
    "binned effect size, and its sampling noise grows as bins get "
    "sparse. Treat PSI from windows below the sample-size floor as "
    "indicative only, prefer corroboration from KS/KL, and re-check "
    "with a larger window before acting."
)


def sample_size_warnings(n_reference: int, n_current: int, bins: int = 10,
                         min_rows: int = 100) -> list:
    """Warnings when windows are too small to trust drift scores.

    Rules of thumb, documented rather than hidden: below ``min_rows``
    either window is noisy for any drift metric; PSI additionally
    wants roughly >= 10 expected rows per bin in each window, so
    n < 10*bins makes individual bin proportions unstable.
    """
    warnings = []
    for name, n in (("reference", n_reference), ("current", n_current)):
        if n == 0:
            warnings.append(f"{name} window is empty; drift scores are meaningless.")
        elif n < min_rows:
            warnings.append(
                f"{name} window has only {n} rows (< {min_rows}); "
                "drift scores are noisy -- collect more data before acting.")
        if 0 < n < 10 * bins:
            warnings.append(
                f"{name} window ({n} rows) gives < 10 expected rows per "
                f"PSI bin at bins={bins}; consider fewer bins or a larger window.")
    return warnings
