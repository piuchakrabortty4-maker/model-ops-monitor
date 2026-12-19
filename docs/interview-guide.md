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
> checks whether feature *relationships* broke via correlation-matrix
> shift, checks data quality — missing values, schema drift,
> out-of-range values — and when labels arrive it tracks accuracy
> decay, runs Page-Hinkley and CUSUM change detectors over the error
> stream to localise when performance started slipping, and breaks
> metrics down by slice so one collapsing segment can't hide inside a
> healthy average. Alerts are deterministic thresholds with
> deduplication and escalation, and it emits Markdown for humans, JSON
> and a webhook-ready payload for automation, plus a small HTTP API.
> It's a learning project on sample data, deliberately
> dependency-free so I had to implement the statistics myself and can
> explain every number. 56 unit tests."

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
  infrastructure monitoring. The advanced version adds the approximate
  KS p-value and sample-size warnings as *supporting evidence* in the
  report, but alerts still fire on effect size. That distinction —
  statistical significance vs operational significance — is a great
  interview talking point; the sample data has prediction drift with
  p ≈ 0.0001 at KS 0.14, which should not page anyone.
- **Multivariate drift via correlation shift:** univariate checks miss
  broken relationships. Comparing correlation matrices (per-pair Δr,
  Frobenius norm) is dependency-free and every alert names the pair —
  in the sample, income↔tenure goes 0.61 → 0.01. Know the limit:
  linear only; a domain classifier would catch non-linear joint
  shifts but is opaque and needs an ML stack.
- **Concept drift as change detection:** Page-Hinkley (adapts to the
  running error mean) and one-sided CUSUM (calibrated to a baseline
  error rate), both hand-implemented on the time-ordered error stream.
  They localise *when* decay started (sample: rows 159 / 230 of 500),
  which disjoint accuracy windows cannot. Two detectors with different
  trade-offs corroborating each other beats one clever detector.
- **Slice/fairness analysis:** per-slice accuracy and positive-rate,
  accuracy-gap and four-fifths-ratio disparity flags, slices under
  n=30 excluded from the math. Framing matters: it is a flag to
  investigate, not a fairness verdict — base rates and label bias
  need human judgement.
- **Alert hygiene:** deduplication (PSI+KL+KS on one feature = one
  incident), escalation for warning clusters (≥3 on one subject) and
  persistence across runs, reasons recorded on the alert. Webhook
  payload is a documented, tested format — deliberately not sent;
  delivery/secrets/retries are deployment concerns. Same honesty for
  the stdlib HTTP API (`/health`, `/check`): no auth/TLS, localhost
  default.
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

"Concept drift vs data drift?"**
Data (covariate) drift: P(X) changes — this tool detects it directly,
including joint changes via correlation shift. Concept drift: P(y|X)
changes — invisible without labels; that's why the error-stream
change detectors exist alongside. Prediction drift is a useful middle
signal. Honest limit: without labels you cannot prove concept drift,
only suspect it.

**"How do Page-Hinkley and CUSUM differ?"**
Both accumulate evidence that the error rate rose. Page-Hinkley
tracks cumulative deviation from the running mean minus a slack
delta, alarming when it climbs a threshold above its minimum — it
self-calibrates as the stream evolves. CUSUM accumulates excess error
above a fixed target (here, the first quarter's error rate) plus
slack, resetting at zero. PH adapts but can be slower after a long
stable stretch; CUSUM is simpler to reason about but only as good as
its target. Thresholds trade detection delay against false alarms —
in production you'd calibrate them on historical error streams, which
I state plainly as not done here.

**"Isn't a p-value more rigorous than a PSI threshold?"**
They answer different questions. The p-value asks "could this shift be
chance?" — at n=500 almost nothing is chance, so it fires on shifts
too small to matter. PSI/KS magnitude asks "is it big enough to act
on?" The report shows both, plus sample-size warnings for the
opposite failure (small windows where PSI itself is noise — PSI has
no closed-form confidence interval, and the report says so instead of
faking precision). Alerting on effect size, evidencing with
significance, is the defensible operational choice.

**"How do you avoid alert fatigue?"**
Deduplicate same metric+subject, keep worst severity, count
occurrences. Escalate only on accumulation: ≥3 distinct warnings on
one subject, or a warning persisting from the previous run — weak
signals that cluster or refuse to go away. Every escalation records
its reason. That's directly borrowed from infrastructure alerting,
which is the honest bridge from my ops background.

**"Your fairness check — is that real fairness auditing?"**
No, and I say so. It's slice disparity flagging: accuracy gap and
positive-rate ratio across a categorical slice, small slices excluded.
It makes a collapsing segment visible (sample: branch channel at 0.50
accuracy vs mobile 0.78). A real audit needs protected-attribute
governance, label-bias analysis and causal thinking that a log
monitor cannot do.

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

"What are the limitations?"** (Volunteer these before being asked.)
Batch only; multivariate drift is linear-correlation only, no
embedding drift; slice flags are not a fairness audit; detector and
alert thresholds are defaults, not calibrated false-alarm rates;
webhook payload is format-only, HTTP API has no auth/TLS; sample data
only; in-memory, so very large logs need chunking/aggregation. Naming
limits precisely signals seniority.

## What I'd do differently at scale

- **Streaming/aggregated sketches:** maintain binned histograms and
  quantile sketches (e.g. t-digest) per feature instead of raw rows;
  PSI/KL/KS approximations from sketches, constant memory.
- **Scheduled runs + alert delivery:** cron/Airflow per model; the
  webhook payload format, dedup and escalation already exist — what
  scale adds is delivery, suppression windows, on-call routing and
  secrets management.
- **Slice-level drift, not just slice performance:** per-segment
  PSI/KS as well as accuracy, since aggregate stability can hide a
  drifting slice before it becomes a performance problem.
- **Multivariate drift beyond correlation:** a domain classifier
  (train a model to distinguish reference from current; AUC ≫ 0.5
  means drift) or MMD tests to catch non-linear joint shifts that
  correlation difference misses.
- **Label-delay handling:** join predictions to outcomes by ID as
  labels trickle in; report performance with coverage ("accuracy on
  the 40% labelled so far") to avoid biased early reads.
- **Threshold calibration + backtesting:** replay history to measure
  alert precision/recall against known incidents before paging anyone.
- **Model registry integration:** tie each report to model version,
  training-data snapshot and deployment time, so "what changed?" has
  an audit trail.
