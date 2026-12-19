# Model Operations Monitor Report

- Reference rows: 500
- Current rows: 500
- Status: **ALERT** (11 alerts, 6 warnings)

## Drift (reference vs current)

| Subject | PSI | KL divergence | KS statistic |
|---|---|---|---|
| age | 0.7864 | 0.4076 | 0.3400 |
| income_k | 0.9435 | 0.3965 | 0.3827 |
| tenure_months | 0.3829 | 0.1610 | 0.2280 |
| transactions_30d | 1.2508 | 0.6766 | 0.4460 |
| channel | 0.3408 | 0.1662 | 0.0000 |
| **prediction (prediction)** | 0.0783 | 0.0407 | 0.1280 |

## Data quality

### Missing values (current window)

| Column | Missing rate |
|---|---|
| timestamp | 0.0000 |
| age | 0.0000 |
| income_k | 0.0860 |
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
| age | 0.0240 | 12 | [18, 90] |
| income_k | 0.0263 | 12 | [26.2, 107.5] |
| tenure_months | 0.0000 | 0 | [0, 96] |
| transactions_30d | 0.0360 | 18 | [0, 48] |
| prediction | 0.0000 | 0 | [0, 1] |
| label | 0.0000 | 0 | [0, 1] |

## Performance (when labels are available)

| Window | n | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| reference | 500 | 0.9340 | 0.9750 | 0.7959 | 0.8764 |
| current (all) | 500 | 0.7540 | 0.7500 | 0.6419 | 0.6917 |
| current window 1 (2026-12-01T00:00:00 .. 2026-12-03T14:00:00) | 125 | 0.7680 | 0.8235 | 0.6774 | 0.7434 |
| current window 2 (2026-12-03T14:30:00 .. 2026-12-06T04:30:00) | 125 | 0.7680 | 0.7755 | 0.6786 | 0.7238 |
| current window 3 (2026-12-06T05:00:00 .. 2026-12-08T19:00:00) | 125 | 0.6880 | 0.7027 | 0.4815 | 0.5714 |
| current window 4 (2026-12-08T19:30:00 .. 2026-12-11T09:30:00) | 125 | 0.7920 | 0.6809 | 0.7442 | 0.7111 |

## Alerts

- **ALERT** age: ks_statistic = 0.3400 (alert threshold 0.2)
- **ALERT** age: psi = 0.7864 (alert threshold 0.25)
- **ALERT** channel: psi = 0.3408 (alert threshold 0.25)
- **ALERT** income_k: ks_statistic = 0.3827 (alert threshold 0.2)
- **ALERT** income_k: psi = 0.9435 (alert threshold 0.25)
- **ALERT** model: accuracy_drop = 0.1800 (alert threshold 0.1)
- **ALERT** tenure_months: ks_statistic = 0.2280 (alert threshold 0.2)
- **ALERT** tenure_months: psi = 0.3829 (alert threshold 0.25)
- **ALERT** transactions_30d: kl_divergence = 0.6766 (alert threshold 0.5)
- **ALERT** transactions_30d: ks_statistic = 0.4460 (alert threshold 0.2)
- **ALERT** transactions_30d: psi = 1.2508 (alert threshold 0.25)
- **WARN** age: kl_divergence = 0.4076 (warn threshold 0.1)
- **WARN** channel: kl_divergence = 0.1662 (warn threshold 0.1)
- **WARN** income_k: kl_divergence = 0.3965 (warn threshold 0.1)
- **WARN** income_k: missing_rate = 0.0860 (warn threshold 0.05)
- **WARN** prediction: ks_statistic = 0.1280 (warn threshold 0.1)
- **WARN** tenure_months: kl_divergence = 0.1610 (warn threshold 0.1)

