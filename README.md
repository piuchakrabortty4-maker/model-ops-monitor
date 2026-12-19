# Model Operations Monitor

A small, dependency-free Python tool that watches a deployed model's
prediction logs for the ways models quietly go bad in production:
**input/prediction drift** (univariate *and* multivariate),
**data-quality breakage**, **performance decay / concept drift** once
delayed labels arrive, and **slice-level disparity** hiding inside
healthy-looking aggregates.

> **Honest status:** this is a personal learning / portfolio project,
> built to understand MLOps monitoring from first principles. It runs on
> invented sample data, has never monitored a production model, and is
> not a replacement for tools like Evidently, WhyLogs or Arize. The
> point was to implement the statistics by hand and be able to explain
> every number it produces.

## Problem

A model that was accurate at launch can degrade without throwing a
single error: the population shifts, feature relationships break, an
upstream pipeline starts sending nulls or a renamed column, the
feature→outcome relationship itself changes, or one customer slice
collapses while the aggregate looks fine. If you only watch uptime and
latency, you find out from the business, weeks later. This monitor
compares a **reference window** (logs from when the model was
known-good) against a **current window** and raises deterministic,
threshold-based alerts.

## Architecture

```
 reference logs ──┐
 (CSV/JSON/JSONL) │        ┌────────────────────────────────────┐
                  ▼        │              monitor               │
 current logs ──► ingest ─►│ drift        PSI / KL / KS (+p)    │
 (CSV/JSON/JSONL)          │ multivariate correlation-matrix Δ  │
 config.json ─────────────►│ quality      missing/schema/range  │
 (thresholds, columns,     │ performance  accuracy over windows │
  ranges, detectors)       │ concept      Page-Hinkley + CUSUM  │
                           │ fairness     per-slice disparity   │
                           │ alerts       dedup + escalation    │
                           └──────┬──────────────┬──────────────┘
                                  ▼              ▼
                        Markdown report   JSON report + webhook
                        (human review)    alert payload (automation)

 HTTP API (stdlib http.server):  GET /health   POST /check
```

| Module | Responsibility |
|---|---|
| `src/ingest.py` | Load CSV / JSON / JSONL prediction logs, coerce types, normalise missing values |
| `src/metrics.py` | PSI, KL divergence, KS statistic + approximate p-value, sample-size warnings, accuracy/precision/recall/F1 — from scratch |
| `src/multivariate.py` | Pearson correlation matrices per window; per-pair shift, max/mean \|Δr\|, Frobenius norm of the difference |
| `src/quality.py` | Missing-value rates, schema drift (missing/extra columns, type changes), out-of-range rates |
| `src/concept_drift.py` | Sliding-window performance; Page-Hinkley and one-sided CUSUM change detectors over the time-ordered error stream |
| `src/fairness.py` | Per-slice metrics over a categorical column; accuracy gap and positive-rate ratio (four-fifths style), small-slice exclusion |
| `src/alerts.py` | Alert deduplication, severity escalation (warning clusters, persistence across runs), webhook-ready payload format |
| `src/monitor.py` | Orchestration, alert rules, Markdown/JSON rendering, CLI (`check` / `serve` subcommands) |
| `src/server.py` | Stdlib HTTP API: `GET /health`, `POST /check` |
| `src/generate_sample.py` | Deterministic sample data with deliberately injected drift of every kind above |

## Features

- **Drift per feature and for predictions** — PSI (quantile-binned for
  numeric features, category-based for categorical/binary), KL
  divergence over the same bins, and the two-sample KS statistic for
  numeric features (categorical features report KS 0 by design; PSI/KL
  cover them), plus an **approximate KS p-value** (asymptotic
  Kolmogorov distribution) as supporting evidence.
- **Multivariate drift** — correlation matrix of the numeric features
  in each window; the report lists every pair's reference/current *r*
  and shift, the max/mean |Δr| and the Frobenius norm of the
  difference. Catches "income stopped rising with tenure" even when
  each marginal distribution looks plausible.
- **Data-quality checks** — missing-value rate per column; schema drift
  (columns missing/added, dominant type changes); out-of-range rate
  against the reference window's observed range or configured ranges.
- **Performance decay** — when `label` is present, accuracy /
  precision / recall / F1 for reference vs current, the current window
  split into time-ordered sub-windows, and **overlapping sliding
  windows** so decay *within* the window is localised in time.
- **Concept-drift detection** — **Page-Hinkley** and **one-sided
  CUSUM** sequential detectors, implemented manually over the
  time-ordered error stream (1 = wrong). They answer "*when* did the
  error rate start climbing", not just "is the average worse".
- **Fairness / slice analysis** — metrics broken down by a categorical
  slice column (configured, or auto-detected), with **accuracy-gap**
  and **positive-prediction-rate ratio** disparity flagging. Slices
  below `min_slice_n` are reported but excluded from disparity math.
- **Statistical rigor notes** — every report carries sample-size
  warnings (window below the row floor, or < ~10 expected rows per PSI
  bin) and a PSI confidence note: PSI is a binned effect size with no
  closed-form interval here, so small-window PSI is flagged as
  indicative-only rather than dressed up as precise.
- **Alert hygiene** — raw threshold alerts are **deduplicated**
  (same metric+subject, worst severity kept, occurrences counted) and
  **escalated**: a subject with ≥3 distinct warnings, or a warning
  still present from the previous run (`--previous-report`), is
  promoted WARN → ALERT with the reason recorded on the alert.
- **Webhook-ready payload** — `--alert-payload` writes a documented
  JSON event (`event`, `status`, `summary`, `alerts`, one-line
  `text`, …) shaped for a Slack/PagerDuty-style adapter. Format only:
  nothing is sent; delivery/retries/secrets are a deployment concern.
- **CLI subcommands + HTTP API** — `check` (the original bare-flag
  form still works) and `serve`, a stdlib `http.server` API with
  `GET /health` and `POST /check` (`{reference, current, config?}` →
  the same JSON report). No auth/TLS; localhost by default.
- **Configurable alerts** — WARN/ALERT thresholds for every metric in
  a JSON config; sensible defaults built in, partial overrides merge.
- **Two report formats** — Markdown for humans, JSON for automation.

## Usage

Requires Python 3.10+. No dependencies to install.

```bash
# 1. Generate the sample data (500 reference + 500 drifted current rows)
python -m src.generate_sample --output-dir data

# 2. Run the monitor, Markdown report to stdout
python -m src.monitor check --reference data/reference.csv --current data/current.csv

# 3. With the example config, JSON report + webhook payload to files;
#    pass last run's report to escalate persistent warnings
python -m src.monitor check --reference data/reference.csv --current data/current.csv \
    --config config.example.json --format json \
    --output examples/sample-report.json \
    --alert-payload examples/sample-alert-payload.json
    # --previous-report examples/sample-report.json   (next run)

# 4. Or serve the HTTP API and POST record lists to /check
python -m src.monitor serve --host 127.0.0.1 --port 8080
curl localhost:8080/health

# 5. Run the tests
python -m unittest discover -s tests -v
```

Input format: one row per prediction with `timestamp`, feature columns,
`prediction`, and optionally `label` (column names are configurable).
CSV, JSON (list, or `{"records": [...]}`) and JSONL are supported.

### What the sample run finds

The committed sample data shifts the current population (older, lower
income, more transactions, channel mix moves to mobile, 9% of incomes
missing, a few impossible ages), breaks the income↔tenure relationship,
decays label agreement gradually through the window, and degrades the
small `branch` slice fastest. The monitor reports **ALERT (15 alerts,
6 warnings, deduplicated from 22 raw)**, including:

- `transactions_30d` PSI 1.31, KS 0.47 — the strongest univariate drift
- `age` PSI 0.67, `income_k` PSI 0.94, `channel` PSI 0.39
- **multivariate:** `income_k~tenure_months` correlation 0.61 → 0.01
  (shift −0.61, Frobenius norm 0.91) — the relationship broke
- **concept drift:** Page-Hinkley fires at labelled row 159, CUSUM at
  row 230; sliding-window accuracy decays 0.87 → 0.55 across the window
- **slice disparity:** `branch` accuracy 0.50 vs `mobile` 0.78
  (gap 0.28); positive-rate ratio 0.59 — below the four-fifths line
- accuracy 0.934 (reference) → 0.734 (current), a 20-point drop
- `income_k` missing rate 9% (WARN), `age` out-of-range 1.2%

Full output: [`examples/sample-report.md`](examples/sample-report.md),
[`examples/sample-report.json`](examples/sample-report.json) and
[`examples/sample-alert-payload.json`](examples/sample-alert-payload.json).

## Configuration

All keys optional; see [`config.example.json`](config.example.json).
Threshold defaults follow common PSI practice (< 0.1 stable,
0.1–0.25 moderate, > 0.25 significant):

```json
{
  "thresholds": { "psi_warn": 0.1, "psi_alert": 0.25, "ks_alert": 0.2,
                  "correlation_shift_alert": 0.4,
                  "slice_accuracy_gap_alert": 0.2,
                  "positive_rate_ratio_warn": 0.8 },
  "ranges": { "age": [18, 90] },
  "slice_column": "channel",
  "sliding_window_size": 100, "sliding_window_step": 50,
  "page_hinkley": { "delta": 0.005, "threshold": 5.0 },
  "cusum": { "slack": 0.05, "threshold": 5.0 },
  "performance_windows": 4
}
```

## Design decisions

- **Standard library only.** The goal was to understand the statistics,
  not to wire up a framework. Hand-implementing PSI/KL/KS, correlation
  shift, Page-Hinkley/CUSUM and the KS p-value approximation is the
  learning; it also means zero install friction and the whole tool
  runs anywhere Python does. The trade-off is real: no vectorisation,
  so this suits thousands-to-millions of rows in batch, not streaming
  at scale.
- **Effect-size thresholds alert; p-values only support.** With large
  windows, KS p-values flag trivial shifts as "significant" (the
  sample prediction drift has p ≈ 0.0001 at KS 0.14). Fixed PSI/KS
  magnitude thresholds answer the operational question — *is the shift
  big enough to act on?* — while the approximate p-value and
  sample-size warnings keep small-window noise honest. Both are in the
  report; only one pages you.
- **Reference-quantile binning.** Bins come from the baseline
  distribution, so each bin holds ~10% of reference rows and PSI
  compares like with like. Empty bins are epsilon-smoothed to avoid
  log(0).
- **Correlation shift, not a domain classifier, for multivariate
  drift.** A classifier trained to separate reference from current
  (AUC ≫ 0.5 ⇒ drift) is more powerful but opaque and needs an ML
  stack. Correlation-matrix difference is dependency-free, and every
  alert names the exact feature pair that moved — explainability wins
  for a monitoring report. It misses non-linear joint shifts; that is
  a stated limitation, not a surprise.
- **Two change detectors, deliberately.** Page-Hinkley adapts to the
  running mean; CUSUM is calibrated to a baseline error rate. They
  have different false-alarm/delay trade-offs, so agreement between
  them is meaningful corroboration, and deduplication collapses them
  into one `concept_drift` alert with an occurrence count.
- **Slice disparity is a flag, not a verdict.** Accuracy gap and the
  four-fifths positive-rate ratio are crude, base-rate-sensitive
  signals. The tool's job is to make a collapsing slice impossible to
  miss; deciding whether it is bias, label quality or genuine
  population difference is human work. Small slices are excluded from
  the math so noise cannot manufacture a disparity.
- **Alert dedup/escalation mirrors operations practice.** PSI+KL+KS
  firing on one feature is one incident, not three pages. Escalating
  warning clusters and persistent warnings encodes "weak signals that
  accumulate or refuse to go away are real" — with the reason written
  on the alert so it stays auditable.
- **Drift and quality are separate signals.** A renamed column or a
  null flood is a pipeline bug, not concept drift; the report keeps
  them apart so the first responder knows which team to call.
- **Labels are optional.** In most real systems labels arrive late or
  never. Drift + quality checks work label-free; performance,
  concept-drift and slice-accuracy tracking activate automatically
  when labels show up.
- **Webhook payload is format-only.** Sending alerts involves secrets,
  retries, deduplication windows and on-call routing. Defining the
  payload contract (and testing its shape) is the reusable part;
  pretending a `urllib` POST makes it production alerting would be
  dishonest. Same reasoning for the HTTP API: no auth, localhost
  default, documented as such.

## Tests

56 unit tests (`python -m unittest discover -s tests`) covering
hand-computed PSI/KL/KS values, KS p-value behaviour, classification
metrics, ingestion (CSV/JSON/JSONL), data-quality checks, correlation
shift (known *r* values, broken-relationship detection),
Page-Hinkley/CUSUM detection and quiet-on-stable behaviour, sliding
windows, slice disparity and small-slice exclusion, sample-size
warnings, alert deduplication/escalation, webhook payload shape, alert
rules, threshold configuration, report rendering, both CLI forms, the
HTTP API (`/health`, `/check`, error paths) against a real socket on an
ephemeral port, and an end-to-end run over the generated sample data.
CI definition: [`docs/ci-workflow.yml`](docs/ci-workflow.yml) (kept in
`docs/` because the publishing integration for this repo cannot push
workflow files; copy it to `.github/workflows/tests.yml` to enable).

## Limitations / what this is not

- Batch only; no streaming, no scheduling, no alert *delivery*
  (email/Slack/PagerDuty) — the JSON report and webhook payload are
  the integration points.
- Multivariate drift is linear (Pearson correlation) only; no
  embedding drift, no non-linear joint-distribution tests.
- Fairness checks are slice disparity flags, not a fairness audit:
  no causal analysis, no label-bias handling, slice choice is yours.
- Concept-drift detectors need labels and assume the error stream is
  time-ordered; detector thresholds are defaults, not calibrated
  false-alarm rates.
- Thresholds are rules of thumb, not calibrated per model; a real
  deployment would tune them against historical incidents.
- The HTTP API has no authentication or TLS and caps request bodies;
  it is an integration demo, not a service to expose.
- Sample data is invented; nothing here has touched a production model.

## License

MIT — see [LICENSE](LICENSE).
