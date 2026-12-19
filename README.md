# Model Operations Monitor

A small, dependency-free Python tool that watches a deployed model's
prediction logs for the three ways models quietly go bad in production:
**input/prediction drift**, **data-quality breakage**, and
**performance decay** once delayed labels arrive.

> **Honest status:** this is a personal learning / portfolio project,
> built to understand MLOps monitoring from first principles. It runs on
> invented sample data, has never monitored a production model, and is
> not a replacement for tools like Evidently, WhyLogs or Arize. The
> point was to implement the statistics by hand and be able to explain
> every number it produces.

## Problem

A model that was accurate at launch can degrade without throwing a
single error: the population shifts, an upstream pipeline starts
sending nulls or a renamed column, or the relationship between features
and outcomes changes. If you only watch uptime and latency, you find
out from the business, weeks later. This monitor compares a **reference
window** (logs from when the model was known-good) against a
**current window** and raises deterministic, threshold-based alerts.

## Architecture

```
 reference logs ──┐
 (CSV/JSON/JSONL) │
                  ▼
 current logs ──► ingest ──► ┌──────────────┐
 (CSV/JSON/JSONL)            │   monitor    │
                             │              │
 config.json ──────────────► │ drift        │  PSI / KL / KS per feature
 (thresholds, columns,       │ quality      │  + prediction
  ranges)                    │ performance  │  missing / schema / range
                             │ alerts       │  accuracy over time windows
                             └──────┬───────┘
                                    ▼
                        Markdown report  |  JSON report
                        (human review)   |  (automation / CI gate)
```

| Module | Responsibility |
|---|---|
| `src/ingest.py` | Load CSV / JSON / JSONL prediction logs, coerce types, normalise missing values |
| `src/metrics.py` | PSI, KL divergence, KS statistic, accuracy/precision/recall/F1 — implemented from scratch |
| `src/quality.py` | Missing-value rates, schema drift (missing/extra columns, type changes), out-of-range rates |
| `src/monitor.py` | Orchestration, alert rules, Markdown/JSON rendering, CLI |
| `src/generate_sample.py` | Deterministic sample data with deliberately injected drift |

## Features

- **Drift per feature and for predictions** — PSI (quantile-binned for
  numeric features, category-based for categorical/binary), KL
  divergence over the same bins, and the two-sample KS statistic for
  numeric features (categorical features report KS 0 by design; PSI/KL
  cover them).
- **Data-quality checks** — missing-value rate per column; schema drift
  (columns missing/added, dominant type changes); out-of-range rate
  against the reference window's observed range or configured ranges.
- **Performance decay** — when `label` is present, accuracy /
  precision / recall / F1 for reference vs current, plus the current
  window split into time-ordered sub-windows so decay *within* the
  window is visible.
- **Configurable alerts** — WARN/ALERT thresholds for every metric in a
  JSON config; sensible defaults built in, partial overrides merge.
- **Two report formats** — Markdown for humans, JSON for automation.

## Usage

Requires Python 3.10+. No dependencies to install.

```bash
# 1. Generate the sample data (500 reference + 500 drifted current rows)
python -m src.generate_sample --output-dir data

# 2. Run the monitor, Markdown report to stdout
python -m src.monitor --reference data/reference.csv --current data/current.csv

# 3. With the example config, JSON report to a file
python -m src.monitor --reference data/reference.csv --current data/current.csv \
    --config config.example.json --format json --output examples/sample-report.json

# 4. Run the tests
python -m unittest discover -s tests -v
```

Input format: one row per prediction with `timestamp`, feature columns,
`prediction`, and optionally `label` (column names are configurable).
CSV, JSON (list, or `{"records": [...]}`) and JSONL are supported.

### What the sample run finds

The committed sample data shifts the current population (older, lower
income, more transactions, channel mix moves to mobile, 8.6% of incomes
missing, a few impossible ages) and degrades label agreement. The
monitor reports **ALERT (11 alerts, 6 warnings)**, including:

- `transactions_30d` PSI 1.25, KS 0.45 — the strongest drift
- `age` PSI 0.79, `income_k` PSI 0.94, `channel` PSI 0.34
- accuracy 0.934 (reference) → 0.754 (current), an 18-point drop
- `income_k` missing rate 8.6% (WARN), `age` out-of-range 2.4%

Full output: [`examples/sample-report.md`](examples/sample-report.md)
and [`examples/sample-report.json`](examples/sample-report.json).

## Configuration

All keys optional; see [`config.example.json`](config.example.json).
Threshold defaults follow common PSI practice (< 0.1 stable,
0.1–0.25 moderate, > 0.25 significant):

```json
{
  "thresholds": { "psi_warn": 0.1, "psi_alert": 0.25, "ks_alert": 0.2 },
  "ranges": { "age": [18, 90] },
  "performance_windows": 4
}
```

## Design decisions

- **Standard library only.** The goal was to understand the statistics,
  not to wire up a framework. Hand-implementing PSI/KL/KS (binning,
  smoothing, ECDF walk) is the learning; it also means zero install
  friction and the whole tool runs anywhere Python does. The trade-off
  is real: no vectorisation, so this suits thousands-to-millions of
  rows in batch, not streaming at scale.
- **Deterministic thresholds, not statistical tests with p-values.**
  With large windows, KS/chi-square p-values flag trivial shifts as
  "significant". Fixed effect-size thresholds (PSI/KS magnitude) answer
  the operational question — *is the shift big enough to act on?* — and
  make alerts reproducible and explainable to non-statisticians.
- **Reference-quantile binning.** Bins come from the baseline
  distribution, so each bin holds ~10% of reference rows and PSI
  compares like with like. Empty bins are epsilon-smoothed to avoid
  log(0).
- **Drift and quality are separate signals.** A renamed column or a
  null flood is a pipeline bug, not concept drift; the report keeps
  them apart so the first responder knows which team to call.
- **Labels are optional.** In most real systems labels arrive late or
  never. Drift + quality checks work label-free; performance tracking
  activates automatically when labels show up.

## Tests

31 unit tests (`python -m unittest discover -s tests`) covering
hand-computed PSI/KL/KS values, classification metrics, ingestion
(CSV/JSON/JSONL), data-quality checks, alert rules, threshold
configuration, report rendering, the CLI, and an end-to-end run over
the generated sample data. CI runs them on every push/PR
(`.github/workflows/tests.yml`).

## Limitations / what this is not

- Batch only; no streaming, no scheduling, no alert delivery
  (email/Slack/PagerDuty) — the JSON report is the integration point.
- No multivariate drift (feature correlations), no embedding drift,
  no fairness/slice analysis.
- Thresholds are rules of thumb, not calibrated per model; a real
  deployment would tune them against historical incidents.
- Sample data is invented; nothing here has touched a production model.

## License

MIT — see [LICENSE](LICENSE).
