"""Alert deduplication, severity escalation and webhook payloads.

Raw threshold checks can produce near-duplicate alerts (PSI, KL and KS
all firing on the same feature) and one-off warnings that nobody acts
on. This module post-processes the alert list the way an operations
alerting pipeline would:

- ``deduplicate_alerts`` collapses repeats of the same metric+subject,
  keeping the highest severity and counting occurrences.
- ``escalate_alerts`` promotes severity when evidence accumulates:
  a subject with many distinct warnings, or a warning that was already
  present in the previous run's report (persistence = not noise).
- ``webhook_payload`` shapes the result as a documented JSON event a
  Slack/PagerDuty-style webhook *could* consume. Nothing is sent --
  delivery, retries and secrets belong to a real deployment, and this
  is a learning project; the payload format is the integration point.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

SEVERITY_ORDER = {"ALERT": 0, "WARN": 1}


def _sort(alerts: List[dict]) -> List[dict]:
    return sorted(alerts, key=lambda a: (SEVERITY_ORDER[a["severity"]],
                                         a["subject"], a["metric"]))


def deduplicate_alerts(alerts: List[dict]) -> List[dict]:
    """Collapse same metric+subject alerts, keeping the worst severity."""
    by_key: dict = {}
    for alert in alerts:
        key = (alert["metric"], alert["subject"])
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = {**alert, "occurrences": 1}
            continue
        existing["occurrences"] += 1
        if SEVERITY_ORDER[alert["severity"]] < SEVERITY_ORDER[existing["severity"]]:
            occurrences = existing["occurrences"]
            by_key[key] = {**alert, "occurrences": occurrences}
    return _sort(list(by_key.values()))


def escalate_alerts(alerts: List[dict],
                    previous_alerts: Optional[List[dict]] = None,
                    warn_cluster_size: int = 3) -> List[dict]:
    """Promote WARN -> ALERT when warnings cluster or persist.

    Rules (each promotion records ``escalated_from``/``escalation_reason``
    so the report stays explainable):
    1. Cluster: a subject with >= ``warn_cluster_size`` distinct WARN
       metrics gets its warnings promoted -- many weak signals on one
       feature usually mean one real problem.
    2. Persistence: a WARN whose metric+subject also appeared in the
       previous run is promoted -- it did not go away on its own.
    """
    previous_keys = {(a.get("metric"), a.get("subject"))
                     for a in (previous_alerts or [])}
    warn_counts: dict = {}
    for alert in alerts:
        if alert["severity"] == "WARN":
            warn_counts[alert["subject"]] = warn_counts.get(alert["subject"], 0) + 1

    result = []
    for alert in alerts:
        alert = dict(alert)
        if alert["severity"] == "WARN":
            reasons = []
            if warn_counts.get(alert["subject"], 0) >= warn_cluster_size:
                reasons.append(
                    f"{warn_counts[alert['subject']]} warnings on "
                    f"{alert['subject']} in one run")
            if (alert["metric"], alert["subject"]) in previous_keys:
                reasons.append("also present in previous run")
            if reasons:
                alert["severity"] = "ALERT"
                alert["escalated_from"] = "WARN"
                alert["escalation_reason"] = "; ".join(reasons)
                alert["message"] += f" [escalated: {alert['escalation_reason']}]"
        result.append(alert)
    return _sort(result)


def process_alerts(alerts: List[dict],
                   previous_alerts: Optional[List[dict]] = None) -> List[dict]:
    """Deduplicate, then escalate. The order matters: duplicates should
    not inflate a warning cluster."""
    return escalate_alerts(deduplicate_alerts(alerts), previous_alerts)


def webhook_payload(report: dict, source: str = "model-ops-monitor") -> dict:
    """Documented webhook-ready JSON event (format only; never sent).

    Shape (stable keys, Slack/PagerDuty-adapter friendly)::

        {
          "event": "model_monitor.alert" | "model_monitor.ok",
          "source": "model-ops-monitor",
          "generated_at": "<ISO-8601 UTC>",
          "status": "OK" | "WARN" | "ALERT",
          "summary": {"alerts": int, "warnings": int},
          "reference_rows": int, "current_rows": int,
          "alerts": [{"severity", "metric", "subject", "value",
                      "threshold", "message", ...}, ...],
          "text": "<one-line human summary>"
        }
    """
    summary = report["summary"]
    status = summary["status"]
    top = report["alerts"][0]["message"] if report["alerts"] else "all checks passed"
    return {
        "event": "model_monitor.ok" if status == "OK" else "model_monitor.alert",
        "source": source,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "summary": {"alerts": summary["alerts"], "warnings": summary["warnings"]},
        "reference_rows": report["reference_rows"],
        "current_rows": report["current_rows"],
        "alerts": report["alerts"],
        "text": (f"[{status}] model-ops-monitor: {summary['alerts']} alert(s), "
                 f"{summary['warnings']} warning(s). Top: {top}"),
    }
