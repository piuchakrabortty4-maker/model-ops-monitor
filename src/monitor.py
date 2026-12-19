"""Model operations monitor CLI.

Compare a reference (baseline) window of prediction logs against a
current window: per-feature and prediction drift (PSI / KL / KS with an
approximate KS p-value), multivariate correlation-shift drift,
data-quality checks, performance decay, concept-drift change detection
(Page-Hinkley / CUSUM over the error stream), fairness/slice analysis,
and deduplicated, escalation-aware threshold alerts with a
webhook-ready payload format. Emits a Markdown or JSON report, or
serves the same check over a small stdlib HTTP API.

Examples:
    python -m src.monitor check --reference data/reference.csv \\
        --current data/current.csv --format md
    python -m src.monitor --reference data/reference.csv \\
        --current data/current.csv --format json --output report.json
    python -m src.monitor check --reference ref.json --current cur.json \\
        --config config.json --previous-report last-report.json \\
        --alert-payload payload.json
    python -m src.monitor serve --host 127.0.0.1 --port 8080

(The bare-flag form without ``check`` is kept for backwards
compatibility with the original single-command CLI.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .alerts import process_alerts, webhook_payload
from .concept_drift import concept_drift_report
from .fairness import slice_analysis
from .ingest import column_values, columns_of, load_records
from .metrics import (PSI_CONFIDENCE_NOTE, classification_metrics,
                      kl_divergence, ks_p_value, ks_statistic,
                      population_stability_index, sample_size_warnings)
from .multivariate import correlation_shift
from .quality import quality_report

DEFAULT_CONFIG = {
    "timestamp_column": "timestamp",
    "prediction_column": "prediction",
    "label_column": "label",
    "feature_columns": None,          # None = every column except ts/prediction/label
    "slice_column": None,             # None = auto-detect first categorical feature
    "min_slice_n": 30,                # slices smaller than this skip disparity checks
    "bins": 10,
    "performance_windows": 4,
    "sliding_window_size": 100,       # concept-drift sliding windows
    "sliding_window_step": 50,
    "min_sample_rows": 100,           # below this, drift scores get a warning
    "page_hinkley": {"delta": 0.005, "threshold": 5.0},
    "cusum": {"slack": 0.05, "threshold": 5.0},
    "ranges": {},                     # optional {column: [low, high]}
    "thresholds": {
        "psi_warn": 0.10,
        "psi_alert": 0.25,
        "kl_warn": 0.10,
        "kl_alert": 0.50,
        "ks_warn": 0.10,
        "ks_alert": 0.20,
        "missing_rate_warn": 0.05,
        "missing_rate_alert": 0.20,
        "out_of_range_warn": 0.05,
        "out_of_range_alert": 0.20,
        "accuracy_drop_warn": 0.05,
        "accuracy_drop_alert": 0.10,
        "correlation_shift_warn": 0.20,   # max |delta r| between windows
        "correlation_shift_alert": 0.40,
        "slice_accuracy_gap_warn": 0.10,  # best-worst slice accuracy
        "slice_accuracy_gap_alert": 0.20,
        "positive_rate_ratio_warn": 0.80,   # four-fifths rule (below = flag)
        "positive_rate_ratio_alert": 0.60,
    },
}


def merge_config(base: dict, overrides: dict) -> dict:
    """Deep-merge user overrides onto a config (thresholds and detector
    settings merge key-by-key so partial overrides keep other defaults)."""
    config = json.loads(json.dumps(base))  # deep copy
    overrides = dict(overrides or {})
    for section in ("thresholds", "page_hinkley", "cusum"):
        values = overrides.pop(section, None)
        if values:
            config.setdefault(section, {}).update(values)
    config.update(overrides)
    return config


def load_config(path=None) -> dict:
    """Defaults merged with an optional JSON config file."""
    if not path:
        return json.loads(json.dumps(DEFAULT_CONFIG))
    user = json.loads(Path(path).read_text(encoding="utf-8"))
    return merge_config(DEFAULT_CONFIG, user)


def _numeric_count(values) -> int:
    return sum(1 for v in values
               if isinstance(v, (int, float)) and not isinstance(v, bool))


def _drift_for(reference, current, column, bins) -> dict:
    ref_vals = column_values(reference, column)
    cur_vals = column_values(current, column)
    ks = ks_statistic(ref_vals, cur_vals)
    n_ref, n_cur = _numeric_count(ref_vals), _numeric_count(cur_vals)
    p_value = ks_p_value(ks, n_ref, n_cur) if n_ref and n_cur else None
    return {
        "psi": round(population_stability_index(ref_vals, cur_vals, bins), 6),
        "kl_divergence": round(kl_divergence(ref_vals, cur_vals, bins), 6),
        "ks_statistic": round(ks, 6),
        # Supporting evidence only; alerts fire on effect size (see README).
        "ks_p_value_approx": round(p_value, 6) if p_value is not None else None,
        "n_reference": sum(1 for v in ref_vals if v is not None and v != ""),
        "n_current": sum(1 for v in cur_vals if v is not None and v != ""),
    }


def performance_over_time(records, config) -> list:
    """Accuracy/precision/recall/F1 over equal-size time-ordered windows.

    Records are sorted by the timestamp column (ISO strings sort
    correctly); windows with no labels report null metrics.
    """
    ts, pred, label = (config["timestamp_column"], config["prediction_column"],
                       config["label_column"])
    ordered = sorted(records, key=lambda r: str(r.get(ts, "")))
    n_windows = max(1, int(config.get("performance_windows", 4)))
    if not ordered:
        return []
    size = max(1, -(-len(ordered) // n_windows))  # ceil division
    windows = []
    for start in range(0, len(ordered), size):
        chunk = ordered[start:start + size]
        metrics = classification_metrics(column_values(chunk, pred),
                                         column_values(chunk, label))
        windows.append({
            "window": len(windows) + 1,
            "start": chunk[0].get(ts),
            "end": chunk[-1].get(ts),
            **{k: (round(v, 6) if isinstance(v, float) else v)
               for k, v in metrics.items()},
        })
    return windows


def build_alerts(report: dict, thresholds: dict) -> list:
    """Raw threshold alerts (deduplication/escalation happen afterwards)."""
    alerts = []

    def check(metric, subject, value, warn_key, alert_key):
        if value is None:
            return
        if value >= thresholds[alert_key]:
            severity, limit = "ALERT", thresholds[alert_key]
        elif value >= thresholds[warn_key]:
            severity, limit = "WARN", thresholds[warn_key]
        else:
            return
        alerts.append({
            "severity": severity,
            "metric": metric,
            "subject": subject,
            "value": round(value, 6),
            "threshold": limit,
            "message": f"{subject}: {metric} = {value:.4f} "
                       f"({severity.lower()} threshold {limit})",
        })

    def check_below(metric, subject, value, warn_key, alert_key):
        """For ratio metrics where *low* is bad (positive-rate ratio)."""
        if value is None:
            return
        if value <= thresholds[alert_key]:
            severity, limit = "ALERT", thresholds[alert_key]
        elif value <= thresholds[warn_key]:
            severity, limit = "WARN", thresholds[warn_key]
        else:
            return
        alerts.append({
            "severity": severity,
            "metric": metric,
            "subject": subject,
            "value": round(value, 6),
            "threshold": limit,
            "message": f"{subject}: {metric} = {value:.4f} "
                       f"({severity.lower()} threshold {limit}, lower is worse)",
        })

    for subject, drift in {**report["feature_drift"],
                           report["prediction_column"]: report["prediction_drift"]}.items():
        check("psi", subject, drift["psi"], "psi_warn", "psi_alert")
        check("kl_divergence", subject, drift["kl_divergence"], "kl_warn", "kl_alert")
        check("ks_statistic", subject, drift["ks_statistic"], "ks_warn", "ks_alert")

    # Multivariate: strongest correlation-structure shift.
    multivariate = report.get("multivariate_drift") or {}
    if multivariate.get("pairs"):
        top = multivariate["pairs"][0]
        check("correlation_shift", top["pair"], top["abs_shift"],
              "correlation_shift_warn", "correlation_shift_alert")

    quality = report["data_quality"]
    for col, rate in quality["missing_rates_current"].items():
        check("missing_rate", col, rate, "missing_rate_warn", "missing_rate_alert")
    for col, info in quality["out_of_range"].items():
        check("out_of_range_rate", col, info["rate"],
              "out_of_range_warn", "out_of_range_alert")

    schema = quality["schema_drift"]
    for col in schema["missing_columns"]:
        alerts.append({"severity": "ALERT", "metric": "schema_drift", "subject": col,
                       "value": None, "threshold": None,
                       "message": f"{col}: column present in reference is missing in current"})
    for col in schema["extra_columns"]:
        alerts.append({"severity": "WARN", "metric": "schema_drift", "subject": col,
                       "value": None, "threshold": None,
                       "message": f"{col}: new column in current, not in reference"})
    for col, change in schema["type_changes"].items():
        alerts.append({"severity": "ALERT", "metric": "schema_drift", "subject": col,
                       "value": None, "threshold": None,
                       "message": f"{col}: type changed {change['reference']} -> {change['current']}"})

    perf = report["performance"]
    ref_acc = perf["reference"].get("accuracy")
    cur_acc = perf["current"].get("accuracy")
    if ref_acc is not None and cur_acc is not None:
        check("accuracy_drop", "model", ref_acc - cur_acc,
              "accuracy_drop_warn", "accuracy_drop_alert")

    # Concept drift: sequential detectors over the error stream.
    concept = report.get("concept_drift") or {}
    for name in ("page_hinkley", "cusum"):
        detector = concept.get(name) or {}
        if detector.get("detected"):
            alerts.append({
                "severity": "ALERT", "metric": "concept_drift",
                "subject": "model",
                "value": detector.get("statistic"),
                "threshold": detector.get("threshold"),
                "message": (f"model: {name} detected error-rate increase "
                            f"at labelled row {detector.get('alarm_index')} "
                            f"(statistic {detector.get('statistic'):.4f} > "
                            f"threshold {detector.get('threshold')})"),
            })

    # Fairness / slice disparity.
    fairness = report.get("fairness") or {}
    disparity = fairness.get("disparity_current") or {}
    slice_col = fairness.get("slice_column")
    if slice_col and disparity:
        check("slice_accuracy_gap", f"{slice_col}={disparity.get('worst_slice')}",
              disparity.get("accuracy_gap"),
              "slice_accuracy_gap_warn", "slice_accuracy_gap_alert")
        check_below("positive_rate_ratio", slice_col,
                    disparity.get("positive_rate_ratio"),
                    "positive_rate_ratio_warn", "positive_rate_ratio_alert")

    order = {"ALERT": 0, "WARN": 1}
    return sorted(alerts, key=lambda a: (order[a["severity"]], a["subject"], a["metric"]))


def build_report(reference, current, config, previous_alerts=None) -> dict:
    reserved = {config["timestamp_column"], config["prediction_column"],
                config["label_column"]}
    features = config.get("feature_columns") or [
        c for c in columns_of(reference) if c not in reserved
    ]
    bins = int(config.get("bins", 10))
    pred_col, label_col = config["prediction_column"], config["label_column"]

    def overall(records):
        metrics = classification_metrics(column_values(records, pred_col),
                                         column_values(records, label_col))
        return {k: (round(v, 6) if isinstance(v, float) else v)
                for k, v in metrics.items()}

    report = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "prediction_column": pred_col,
        "feature_drift": {f: _drift_for(reference, current, f, bins) for f in features},
        "prediction_drift": _drift_for(reference, current, pred_col, bins),
        "multivariate_drift": correlation_shift(reference, current, features),
        "data_quality": quality_report(reference, current, config.get("ranges") or {}),
        "performance": {
            "reference": overall(reference),
            "current": overall(current),
            "current_windows": performance_over_time(current, config),
        },
        "concept_drift": concept_drift_report(current, config),
        "fairness": slice_analysis(reference, current, config, features),
        "statistical_notes": {
            "sample_size_warnings": sample_size_warnings(
                len(reference), len(current), bins=bins,
                min_rows=int(config.get("min_sample_rows", 100))),
            "psi_confidence_note": PSI_CONFIDENCE_NOTE,
            "ks_p_value_note": ("ks_p_value_approx is the asymptotic "
                                "Kolmogorov approximation; alerts use the "
                                "KS effect size, not the p-value."),
        },
        "thresholds": config["thresholds"],
    }
    raw_alerts = build_alerts(report, config["thresholds"])
    report["alerts"] = process_alerts(raw_alerts, previous_alerts)
    report["summary"] = {
        "alerts": sum(1 for a in report["alerts"] if a["severity"] == "ALERT"),
        "warnings": sum(1 for a in report["alerts"] if a["severity"] == "WARN"),
        "raw_alerts_before_dedup": len(raw_alerts),
        "status": ("ALERT" if any(a["severity"] == "ALERT" for a in report["alerts"])
                   else "WARN" if report["alerts"] else "OK"),
    }
    return report


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def render_markdown(report: dict) -> str:
    lines = [
        "# Model Operations Monitor Report",
        "",
        f"- Reference rows: {report['reference_rows']}",
        f"- Current rows: {report['current_rows']}",
        f"- Status: **{report['summary']['status']}** "
        f"({report['summary']['alerts']} alerts, {report['summary']['warnings']} warnings)",
        "",
        "## Drift (reference vs current)",
        "",
        "| Subject | PSI | KL divergence | KS statistic | KS p-value (approx) |",
        "|---|---|---|---|---|",
    ]
    for subject, drift in report["feature_drift"].items():
        lines.append(f"| {subject} | {_fmt(drift['psi'])} | "
                     f"{_fmt(drift['kl_divergence'])} | {_fmt(drift['ks_statistic'])} | "
                     f"{_fmt(drift.get('ks_p_value_approx'))} |")
    drift = report["prediction_drift"]
    lines.append(f"| **{report['prediction_column']} (prediction)** | {_fmt(drift['psi'])} | "
                 f"{_fmt(drift['kl_divergence'])} | {_fmt(drift['ks_statistic'])} | "
                 f"{_fmt(drift.get('ks_p_value_approx'))} |")

    multivariate = report.get("multivariate_drift") or {}
    lines += ["", "## Multivariate drift (correlation structure)", ""]
    if multivariate.get("pairs"):
        lines += [f"- Max |correlation shift|: {_fmt(multivariate['max_abs_shift'])}; "
                  f"mean |shift|: {_fmt(multivariate['mean_abs_shift'])}; "
                  f"Frobenius norm of difference: {_fmt(multivariate['frobenius_norm'])}",
                  "",
                  "| Feature pair | Reference r | Current r | Shift |",
                  "|---|---|---|---|"]
        for pair in multivariate["pairs"]:
            lines.append(f"| {pair['pair']} | {_fmt(pair['reference_correlation'])} | "
                         f"{_fmt(pair['current_correlation'])} | {_fmt(pair['shift'])} |")
    else:
        lines.append("Not enough numeric features to compare correlation structure.")

    quality = report["data_quality"]
    lines += ["", "## Data quality", "", "### Missing values (current window)", "",
              "| Column | Missing rate |", "|---|---|"]
    for col, rate in quality["missing_rates_current"].items():
        lines.append(f"| {col} | {_fmt(rate)} |")

    schema = quality["schema_drift"]
    lines += ["", "### Schema drift", "",
              f"- Missing columns: {schema['missing_columns'] or 'none'}",
              f"- Extra columns: {schema['extra_columns'] or 'none'}",
              f"- Type changes: {schema['type_changes'] or 'none'}",
              "", "### Out-of-range values (vs reference range)", "",
              "| Column | Rate | Count | Allowed range |", "|---|---|---|---|"]
    for col, info in quality["out_of_range"].items():
        lines.append(f"| {col} | {_fmt(info['rate'])} | {info['count']} | "
                     f"{info['allowed_range']} |")

    perf = report["performance"]
    lines += ["", "## Performance (when labels are available)", "",
              "| Window | n | Accuracy | Precision | Recall | F1 |",
              "|---|---|---|---|---|---|",
              f"| reference | {perf['reference']['n']} | {_fmt(perf['reference']['accuracy'])} | "
              f"{_fmt(perf['reference']['precision'])} | {_fmt(perf['reference']['recall'])} | "
              f"{_fmt(perf['reference']['f1'])} |",
              f"| current (all) | {perf['current']['n']} | {_fmt(perf['current']['accuracy'])} | "
              f"{_fmt(perf['current']['precision'])} | {_fmt(perf['current']['recall'])} | "
              f"{_fmt(perf['current']['f1'])} |"]
    for window in perf["current_windows"]:
        lines.append(f"| current window {window['window']} "
                     f"({window['start']} .. {window['end']}) | {window['n']} | "
                     f"{_fmt(window['accuracy'])} | {_fmt(window['precision'])} | "
                     f"{_fmt(window['recall'])} | {_fmt(window['f1'])} |")

    concept = report.get("concept_drift") or {}
    lines += ["", "## Concept drift (error stream over time)", "",
              f"- Labelled rows: {concept.get('labelled_rows')}; "
              f"overall error rate: {_fmt(concept.get('overall_error_rate'))}"]
    for name in ("page_hinkley", "cusum"):
        detector = concept.get(name) or {}
        state = (f"DETECTED at labelled row {detector.get('alarm_index')}"
                 if detector.get("detected") else "not detected")
        lines.append(f"- {name}: {state} (statistic "
                     f"{_fmt(detector.get('statistic'))}, threshold "
                     f"{detector.get('threshold')})")
    if concept.get("sliding_windows"):
        lines += ["", "| Sliding window (start..end) | n | Accuracy | F1 |",
                  "|---|---|---|---|"]
        for window in concept["sliding_windows"]:
            lines.append(f"| {window['start']} .. {window['end']} | {window['n']} | "
                         f"{_fmt(window['accuracy'])} | {_fmt(window['f1'])} |")

    fairness = report.get("fairness") or {}
    lines += ["", "## Fairness / slice analysis", ""]
    if fairness.get("slice_column"):
        disparity = fairness.get("disparity_current") or {}
        lines += [f"- Slice column: `{fairness['slice_column']}` "
                  f"(disparity uses slices with n >= {fairness.get('min_slice_n')})",
                  f"- Accuracy gap (best-worst): {_fmt(disparity.get('accuracy_gap'))} "
                  f"(worst: {disparity.get('worst_slice')}, "
                  f"best: {disparity.get('best_slice')})",
                  f"- Positive-prediction-rate ratio (min/max): "
                  f"{_fmt(disparity.get('positive_rate_ratio'))}",
                  "",
                  "| Slice | n | Share | Positive rate | Accuracy | F1 |",
                  "|---|---|---|---|---|---|"]
        for name, stats in fairness["slices_current"].items():
            lines.append(f"| {name} | {stats['n']} | {_fmt(stats['share'])} | "
                         f"{_fmt(stats['positive_prediction_rate'])} | "
                         f"{_fmt(stats['accuracy'])} | {_fmt(stats['f1'])} |")
        if fairness.get("small_slices"):
            lines.append(f"\nSmall slices excluded from disparity: "
                         f"{fairness['small_slices']}")
    else:
        lines.append(fairness.get("note", "No slice column available."))

    notes = report.get("statistical_notes") or {}
    lines += ["", "## Statistical notes", ""]
    if notes.get("sample_size_warnings"):
        lines += [f"- WARNING: {w}" for w in notes["sample_size_warnings"]]
    else:
        lines.append("- Sample sizes are above the configured floor.")
    lines.append(f"- {notes.get('psi_confidence_note', '')}")
    lines.append(f"- {notes.get('ks_p_value_note', '')}")

    lines += ["", "## Alerts", ""]
    if report["alerts"]:
        lines += [f"- **{a['severity']}** {a['message']}" for a in report["alerts"]]
    else:
        lines.append("No alerts. All metrics are within configured thresholds.")
    lines.append("")
    return "\n".join(lines)


def _add_check_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reference", required=True, help="Baseline logs (.csv/.json/.jsonl)")
    parser.add_argument("--current", required=True, help="Current logs (.csv/.json/.jsonl)")
    parser.add_argument("--config", help="Optional JSON config (thresholds, columns, ranges)")
    parser.add_argument("--format", choices=["md", "json"], default="md")
    parser.add_argument("--output", help="Write report to this file instead of stdout")
    parser.add_argument("--previous-report",
                        help="Previous JSON report; persistent warnings escalate")
    parser.add_argument("--alert-payload",
                        help="Also write the webhook-ready alert payload JSON here")


def _run_check(args) -> int:
    config = load_config(args.config)
    previous_alerts = None
    if getattr(args, "previous_report", None):
        previous = json.loads(Path(args.previous_report).read_text(encoding="utf-8"))
        previous_alerts = previous.get("alerts", [])
    report = build_report(load_records(args.reference),
                          load_records(args.current), config,
                          previous_alerts=previous_alerts)
    text = (json.dumps(report, indent=2) if args.format == "json"
            else render_markdown(report))
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.format} report to {args.output} "
              f"(status: {report['summary']['status']})")
    else:
        print(text)
    if getattr(args, "alert_payload", None):
        Path(args.alert_payload).write_text(
            json.dumps(webhook_payload(report), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote webhook alert payload to {args.alert_payload}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Backwards compatibility: original CLI had no subcommand.
    if not argv or argv[0].startswith("-"):
        argv = ["check", *argv]

    parser = argparse.ArgumentParser(
        prog="model-ops-monitor",
        description="Compare reference vs current prediction logs for drift, "
                    "data quality, performance decay and alerts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check", help="Run a drift/quality/performance check on two log windows")
    _add_check_args(check_parser)

    serve_parser = subparsers.add_parser(
        "serve", help="Serve GET /health and POST /check over HTTP (stdlib)")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument("--config", help="Optional JSON config")

    args = parser.parse_args(argv)
    if args.command == "serve":
        from .server import serve
        return serve(args.host, args.port, load_config(args.config))
    return _run_check(args)


if __name__ == "__main__":
    sys.exit(main())
