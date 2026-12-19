# Interview Guide — Model Operations Monitor

How to talk about this project honestly and well. The framing that
works: *operations engineer moving into AI, who built the monitoring
layer by hand to understand it.* Never claim production use — the
honesty is the differentiator, and every number in the repo is
explainable because you can derive it.

## The 60-second story

> "My background is Wintel and PowerShell automation — keeping Windows
> estates healthy with monitoring, alerting and runbooks. As I move
> into AI work through my MTech, I noticed the operational side of ML
> is where my experience transfers directly: models fail silently in
> ways servers don't. So I built a model-operations monitor in pure
> Python, no libraries, that compares a baseline window of prediction
> logs against the current window. It computes PSI, KL divergence and
> the KS statistic per feature and for the predictions themselves,
> checks data quality — missing values, schema drift, out-of-range
> values — and tracks accuracy decay when labels arrive. Alerts are
> deterministic thresholds, and it emits Markdown for humans and JSON
> for automation. It's a learning project on sample data, deliberately
> dependency-free so I had to implement the statistics myself and can
> explain every number. 31 unit tests, CI on GitHub Actions."

## Architecture talking points

- **Why reference vs current windows:** drift is meaningless without a
  baseline. The reference window is "when the model was known-good";
  everything is measured as distance from that.
- **Why three drift metrics:** PSI is the industry-standard,
  explainable magnitude; KL is asymmetric — "how surprising is current
  if I believed reference" — which matches the monitoring question;
  KS is bin-free and catches shape changes PSI's binning can smooth
  over. They corroborate each other; no single metric is trusted alone.
- **Binning:** reference-quantile bins (~10% of baseline per bin),
  epsilon smoothing for empty bins. Categorical features use category
  proportions instead. KS is numeric-only, so categoricals rely on
  PSI/KL — a deliberate, documented choice.
- **Drift ≠ data quality:** a null flood or renamed column is a
  pipeline bug; a shifted age distribution is population drift. The
  report separates them because the response (fix the pipeline vs
  retrain/recalibrate) and the owning team differ.
- **Labels optional:** real labels are delayed. The monitor is useful
  label-free (drift + quality) and lights up performance tracking when
  labels land — accuracy split into time windows so decay *within* the
  current window is visible, not just the average.
- **Deterministic thresholds over p-values:** at large n, significance
  tests flag trivial shifts. Effect-size thresholds answer "big enough
  to act on?", are reproducible, and an on-call engineer can reason
  about them at 3 a.m. — same philosophy as alert thresholds in
  infrastructure monitoring.
- **Stdlib only:** forcing function for learning; also zero install
  friction. Know the cost: no vectorisation, batch-scale only.
- **Testing:** metrics verified against hand-computed values (e.g. PSI
  for 50/50 → 25/75), plus end-to-end test on generated drifted data
  asserting the monitor actually fires.

## Likely questions, with answer outlines

**"What's PSI and how do you read it?"**
Sum over bins of (cur% − ref%) · ln(cur% / ref%). < 0.1 stable,
0.1–0.25 moderate, > 0.25 significant. It's symmetric-ish, always ≥ 0,
and magnitude-based, which is why credit-risk teams have used it for
decades. Weakness: binning choice affects the value; univariate only.

**"PSI vs KL vs KS — when does each mislead?"**
PSI/KL depend on binning and can miss within-bin shape changes; KS is
bin-free but only sees the maximum ECDF gap, insensitive in the tails
and undefined for categoricals. KL is asymmetric and unbounded — a
category absent in reference but present in current blows it up
(smoothing caps this). Using all three is triangulation.

**"How would you set thresholds for a real model?"**
Start from conventions, then calibrate: replay historical windows,
label which shifts actually hurt performance, tune thresholds to catch
those without alert fatigue. Tie severity to business impact and label
delay. Review after every incident — thresholds are living config,
which is why they're in JSON, not code.

**"Drift alert fires. What do you do?"**
First rule out data quality (schema/nulls/range) — pipeline bug is
more common than true drift. Then check prediction drift and, if
labels exist, actual performance: input drift without performance
impact may need watching, not retraining. Then segment: which feature,
which slice, since when. Retrain/recalibrate/rollback is a decision
with owners, not an automatic trigger.

**"Concept drift vs data drift?"**
Data (covariate) drift: P(X) changes — this tool detects it directly.
Concept drift: P(y|X) changes — invisible without labels; that's why
performance tracking exists alongside. Prediction drift is a useful
middle signal. Honest limit: without labels you cannot prove concept
drift, only suspect it.

**"Why not just use Evidently / WhyLogs?"**
In production, I would — battle-tested, richer tests, integrations.
This project exists to understand what those tools compute. Knowing
the math means I can configure them sensibly and sanity-check their
output instead of treating them as oracles.

**"How does your ops background show up here?"**
Alert design (WARN vs ALERT, thresholds an on-call can reason about),
separating "pipeline broken" from "world changed", JSON output as the
automation integration point, CI on every push, runbook-style report
structure. Monitoring is monitoring; the failure modes are new.

**"What are the limitations?"** (Volunteer these before being asked.)
Batch only; univariate drift; no fairness/slice analysis; thresholds
uncalibrated; sample data only; in-memory, so very large logs need
chunking/aggregation. Naming limits precisely signals seniority.

## What I'd do differently at scale

- **Streaming/aggregated sketches:** maintain binned histograms and
  quantile sketches (e.g. t-digest) per feature instead of raw rows;
  PSI/KL/KS approximations from sketches, constant memory.
- **Scheduled runs + alert delivery:** cron/Airflow per model, alerts
  to Slack/PagerDuty with deduplication, suppression windows and
  escalation — the JSON report becomes the event payload.
- **Slice-level monitoring:** drift and performance per segment
  (channel, region, cohort) and fairness metrics, since aggregate
  stability can hide a broken slice.
- **Multivariate drift:** correlation-structure checks or a
  domain-classifier (train a model to distinguish reference from
  current; AUC ≫ 0.5 means drift) to catch joint-distribution shifts.
- **Label-delay handling:** join predictions to outcomes by ID as
  labels trickle in; report performance with coverage ("accuracy on
  the 40% labelled so far") to avoid biased early reads.
- **Threshold calibration + backtesting:** replay history to measure
  alert precision/recall against known incidents before paging anyone.
- **Model registry integration:** tie each report to model version,
  training-data snapshot and deployment time, so "what changed?" has
  an audit trail.
