"""Model operations monitor CLI.

Compare a reference (baseline) window of prediction logs against a
current window: per-feature and prediction drift (PSI / KL / KS),
data-quality checks, performance decay when labels are present, and
threshold-based alerts. Emits a Markdown or JSON report.

Examples:
    python -m src.monitor --reference data/reference.csv \
        --current data/current.csv --format md
    python -m src.monitor --reference data/reference.csv \
        --current data/current.csv --format json --output report.json
    python -m src.monitor --reference ref.json --current cur.json \
        --config config.json --format md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .ingest import column_values, columns_of, load_records
from .metrics import classification_metrics, kl_divergence, ks_statistic, population_stability_index
from .quality import quality_report

DEFAULT_CONFIG = {
    "timestamp_column": "timestamp",
    "prediction_column": "prediction",
    "label_column": "label",
    "feature_columns": None,          # None = every column except ts/prediction/label
    "bins": 10,
    "performance_windows": 4,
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
    },
}


def load_config(path=None) -> dict:
    """Defaults merged with an optional JSON config file (thresholds merge
    key-by-key so a config only needs to override what it changes)."""
    config = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    if path:
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        thresholds = user.pop("thresholds", {})
        config.update(user)
        config["thresholds"].update(thresholds)
    return config


def _drift_for(reference, current, column, bins) -> dict:
    ref_vals = column_values(reference, column)
    cur_vals = column_values(current, column)
    return {
        "psi": round(population_stability_index(ref_vals, cur_vals, bins), 6),
        "kl_divergence": round(kl_divergence(ref_vals, cur_vals, bins), 6),
        "ks_statistic": round(ks_statistic(ref_vals, cur_vals), 6),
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

    for subject, drift in {**report["feature_drift"],
                           report["prediction_column"]: report["prediction_drift"]}.items():
        check("psi", subject, drift["psi"], "psi_warn", "psi_alert")
        check("kl_divergence", subject, drift["kl_divergence"], "kl_warn", "kl_alert")
        check("ks_statistic", subject, drift["ks_statistic"], "ks_warn", "ks_alert")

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

    order = {"ALERT": 0, "WARN": 1}
    return sorted(alerts, key=lambda a: (order[a["severity"]], a["subject"], a["metric"]))


def build_report(reference, current, config) -> dict:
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
        "data_quality": quality_report(reference, current, config.get("ranges") or {}),
        "performance": {
            "reference": overall(reference),
            "current": overall(current),
            "current_windows": performance_over_time(current, config),
        },
        "thresholds": config["thresholds"],
    }
    report["alerts"] = build_alerts(report, config["thresholds"])
    report["summary"] = {
        "alerts": sum(1 for a in report["alerts"] if a["severity"] == "ALERT"),
        "warnings": sum(1 for a in report["alerts"] if a["severity"] == "WARN"),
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
        "| Subject | PSI | KL divergence | KS statistic |",
        "|---|---|---|---|",
    ]
    for subject, drift in report["feature_drift"].items():
        lines.append(f"| {subject} | {_fmt(drift['psi'])} | "
                     f"{_fmt(drift['kl_divergence'])} | {_fmt(drift['ks_statistic'])} |")
    drift = report["prediction_drift"]
    lines.append(f"| **{report['prediction_column']} (prediction)** | {_fmt(drift['psi'])} | "
                 f"{_fmt(drift['kl_divergence'])} | {_fmt(drift['ks_statistic'])} |")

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

    lines += ["", "## Alerts", ""]
    if report["alerts"]:
        lines += [f"- **{a['severity']}** {a['message']}" for a in report["alerts"]]
    else:
        lines.append("No alerts. All metrics are within configured thresholds.")
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="model-ops-monitor",
        description="Compare reference vs current prediction logs for drift, "
                    "data quality, performance decay and alerts.")
    parser.add_argument("--reference", required=True, help="Baseline logs (.csv/.json/.jsonl)")
    parser.add_argument("--current", required=True, help="Current logs (.csv/.json/.jsonl)")
    parser.add_argument("--config", help="Optional JSON config (thresholds, columns, ranges)")
    parser.add_argument("--format", choices=["md", "json"], default="md")
    parser.add_argument("--output", help="Write report to this file instead of stdout")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    report = build_report(load_records(args.reference),
                          load_records(args.current), config)
    text = (json.dumps(report, indent=2) if args.format == "json"
            else render_markdown(report))
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.format} report to {args.output} "
              f"(status: {report['summary']['status']})")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
