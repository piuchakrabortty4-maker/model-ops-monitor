"""Generate deterministic sample prediction logs with visible drift.

The reference window is a stable population; the current window is
deliberately shifted (older, lower income, more transactions, channel
mix change, higher positive-prediction rate, some missing incomes,
a few out-of-range ages, and labels that agree with predictions less
often, i.e. performance decay). Sample data only -- invented numbers,
no real customers, no employer data.

Usage:
    python -m src.generate_sample --output-dir data
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

FIELDS = ["timestamp", "age", "income_k", "tenure_months",
          "transactions_30d", "channel", "prediction", "label"]


def _clip(value, low, high):
    return max(low, min(high, value))


def _window(rng: random.Random, start: datetime, n: int, drifted: bool):
    rows = []
    for i in range(n):
        if drifted:
            age = _clip(rng.gauss(47, 11), 18, 90)
            if rng.random() < 0.02:            # out-of-range ages creep in
                age = rng.uniform(95, 105)
            income = None if rng.random() < 0.08 else _clip(rng.gauss(52, 14), 12, 140)
            tenure = _clip(rng.gauss(28, 16), 0, 120)
            transactions = _clip(rng.gauss(31, 9), 0, 80)
            channel = rng.choices(["web", "mobile", "branch"], [0.25, 0.65, 0.10])[0]
            positive_rate, label_flip = 0.38, 0.22
        else:
            age = _clip(rng.gauss(38, 10), 18, 80)
            income = _clip(rng.gauss(65, 15), 15, 140)
            tenure = _clip(rng.gauss(36, 18), 0, 120)
            transactions = _clip(rng.gauss(22, 7), 0, 60)
            channel = rng.choices(["web", "mobile", "branch"], [0.45, 0.40, 0.15])[0]
            positive_rate, label_flip = 0.22, 0.08
        prediction = 1 if rng.random() < positive_rate else 0
        label = 1 - prediction if rng.random() < label_flip else prediction
        rows.append({
            "timestamp": (start + timedelta(minutes=30 * i)).isoformat(),
            "age": round(age),
            "income_k": "" if income is None else round(income, 1),
            "tenure_months": round(tenure),
            "transactions_30d": round(transactions),
            "channel": channel,
            "prediction": prediction,
            "label": label,
        })
    return rows


def generate(output_dir, rows: int = 500, seed: int = 42):
    rng = random.Random(seed)
    reference = _window(rng, datetime(2026, 11, 1), rows, drifted=False)
    current = _window(rng, datetime(2026, 12, 1), rows, drifted=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, data in (("reference.csv", reference), ("current.csv", current)):
        path = output_dir / name
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(data)
        paths.append(path)
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate sample reference/current logs.")
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for path in generate(args.output_dir, args.rows, args.seed):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
