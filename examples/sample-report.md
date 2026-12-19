# Model Operations Monitor Report

- Reference rows: 500
- Current rows: 500
- Status: **ALERT** (15 alerts, 6 warnings)

## Drift (reference vs current)

| Subject | PSI | KL divergence | KS statistic | KS p-value (approx) |
|---|---|---|---|---|
| age | 0.6704 | 0.3478 | 0.3140 | 0.0000 |
| income_k | 0.9400 | 0.4423 | 0.3828 | 0.0000 |
| tenure_months | 0.3275 | 0.1445 | 0.2400 | 0.0000 |
| transactions_30d | 1.3107 | 0.7146 | 0.4680 | 0.0000 |
| channel | 0.3940 | 0.1916 | 0.0000 | n/a |
| **prediction (prediction)** | 0.0928 | 0.0484 | 0.1400 | 0.0001 |

## Multivariate drift (correlation structure)

- Max |correlation shift|: 0.6054; mean |shift|: 0.1702; Frobenius norm of difference: 0.9077

| Feature pair | Reference r | Current r | Shift |
|---|---|---|---|
| income_k~tenure_months | 0.6118 | 0.0065 | -0.6054 |
| age~income_k | 0.0754 | -0.0874 | -0.1629 |
| age~tenure_months | 0.0389 | -0.0641 | -0.1030 |
| age~transactions_30d | -0.0275 | 0.0401 | 0.0676 |
| tenure_months~transactions_30d | 0.0145 | 0.0705 | 0.0561 |
| income_k~transactions_30d | 0.0429 | 0.0168 | -0.0261 |

## Data quality

### Missing values (current window)

| Column | Missing rate |
|---|---|
| timestamp | 0.0000 |
| age | 0.0000 |
| income_k | 0.0900 |
| tenure_months | 0.0000 |
| transactions_30d | 0.0000 |
| channel | 0.0000 |
| prediction | 0.0000 |
| label | 0.0000 |

### Schema drift

- Missing columns: none
- Extra columns: none
- Type changes: none

### Out-of-range values (vs reference range)

| Column | Rate | Count | Allowed range |
|---|---|---|---|
| age | 0.0120 | 6 | [18, 90] |
| income_k | 0.0396 | 18 | [28.3, 107.0] |
| tenure_months | 0.0000 | 0 | [0, 87] |
| transactions_30d | 0.0260 | 13 | [0, 48] |
| prediction | 0.0000 | 0 | [0, 1] |
| label | 0.0000 | 0 | [0, 1] |

## Performance (when labels are available)

| Window | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| reference | 500 | 0.9340 | 0.9750 | 0.7959 | 0.8764 |
| current (all) | 500 | 0.7340 | 0.6947 | 0.6377 | 0.6650 |
| current window 1 (2026-12-01T00:00:00 .. 2026-12-03T14:00:00) | 125 | 0.8720 | 0.8478 | 0.8125 | 0.8298 |
| current window 2 (2026-12-03T14:30:00 .. 2026-12-06T04:30:00) | 125 | 0.7760 | 0.7500 | 0.7222 | 0.7358 |
| current window 3 (2026-12-06T05:00:00 .. 2026-12-08T19:00:00) | 125 | 0.7040 | 0.6098 | 0.5435 | 0.5747 |
| current window 4 (2026-12-08T19:30:00 .. 2026-12-11T09:30:00) | 125 | 0.5840 | 0.5686 | 0.4915 | 0.5273 |

## Concept drift (error stream over time)

- Labelled rows: 500; overall error rate: 0.2660
- page_hinkley: DETECTED at labelled row 159 (statistic 45.3734, threshold 5.0)
- cusum: DETECTED at labelled row 230 (statistic 53.4900, threshold 5.0)

| Sliding window (start..end) | n | Accuracy | F1 |
|---|---|---|---|
| 2026-12-01T00:00:00 .. 2026-12-03T01:30:00 | 100 | 0.8700 | 0.8219 |
| 2026-12-02T01:00:00 .. 2026-12-04T02:30:00 | 100 | 0.8500 | 0.8352 |
| 2026-12-03T02:00:00 .. 2026-12-05T03:30:00 | 100 | 0.8600 | 0.8333 |
| 2026-12-04T03:00:00 .. 2026-12-06T04:30:00 | 100 | 0.7600 | 0.7073 |
| 2026-12-05T04:00:00 .. 2026-12-07T05:30:00 | 100 | 0.6600 | 0.5526 |
| 2026-12-06T05:00:00 .. 2026-12-08T06:30:00 | 100 | 0.7000 | 0.5833 |
| 2026-12-07T06:00:00 .. 2026-12-09T07:30:00 | 100 | 0.7300 | 0.6301 |
| 2026-12-08T07:00:00 .. 2026-12-10T08:30:00 | 100 | 0.6400 | 0.5263 |
| 2026-12-09T08:00:00 .. 2026-12-11T09:30:00 | 100 | 0.5500 | 0.5055 |

## Fairness / slice analysis

- Slice column: `channel` (disparity uses slices with n >= 30)
- Accuracy gap (best-worst): 0.2815 (worst: branch, best: mobile)
- Positive-prediction-rate ratio (min/max): 0.5881

| Slice | n | Share | Positive rate | Accuracy | F1 |
|---|---|---|---|---|---|
| branch | 38 | 0.0760 | 0.4211 | 0.5000 | 0.2963 |
| mobile | 357 | 0.7140 | 0.4146 | 0.7815 | 0.7468 |
| web | 105 | 0.2100 | 0.2476 | 0.6571 | 0.4194 |

## Statistical notes

- Sample sizes are above the configured floor.
- PSI has no closed-form confidence interval in this tool: it is a binned effect size, and its sampling noise grows as bins get sparse. Treat PSI from windows below the sample-size floor as indicative only, prefer corroboration from KS/KL, and re-check with a larger window before acting.
- ks_p_value_approx is the asymptotic Kolmogorov approximation; alerts use the KS effect size, not the p-value.

## Alerts

- **ALERT** age: ks_statistic = 0.3140 (alert threshold 0.2)
- **ALERT** age: psi = 0.6704 (alert threshold 0.25)
- **ALERT** channel: positive_rate_ratio = 0.5881 (alert threshold 0.6, lower is worse)
- **ALERT** channel: psi = 0.3940 (alert threshold 0.25)
- **ALERT** channel=branch: slice_accuracy_gap = 0.2815 (alert threshold 0.2)
- **ALERT** income_k: ks_statistic = 0.3828 (alert threshold 0.2)
- **ALERT** income_k: psi = 0.9400 (alert threshold 0.25)
- **ALERT** income_k~tenure_months: correlation_shift = 0.6054 (alert threshold 0.4)
- **ALERT** model: accuracy_drop = 0.2000 (alert threshold 0.1)
- **ALERT** model: page_hinkley detected error-rate increase at labelled row 159 (statistic 45.3734 > threshold 5.0)
- **ALERT** tenure_months: ks_statistic = 0.2400 (alert threshold 0.2)
- **ALERT** tenure_months: psi = 0.3275 (alert threshold 0.25)
- **ALERT** transactions_30d: kl_divergence = 0.7146 (alert threshold 0.5)
- **ALERT** transactions_30d: ks_statistic = 0.4680 (alert threshold 0.2)
- **ALERT** transactions_30d: psi = 1.3107 (alert threshold 0.25)
- **WARN** age: kl_divergence = 0.3478 (warn threshold 0.1)
- **WARN** channel: kl_divergence = 0.1916 (warn threshold 0.1)
- **WARN** income_k: kl_divergence = 0.4423 (warn threshold 0.1)
- **WARN** income_k: missing_rate = 0.0900 (warn threshold 0.05)
- **WARN** prediction: ks_statistic = 0.1400 (warn threshold 0.1)
- **WARN** tenure_months: kl_divergence = 0.1445 (warn threshold 0.1)

