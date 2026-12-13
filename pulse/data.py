"""A fictional stream with overlapping normal and anomalous behaviours."""

from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from math import log1p

import numpy as np

FEATURES = [
    "Log amount",
    "Ratio to prior mean",
    "Prior hour count",
    "New payee",
    "Cross-border",
    "Outside desk hours",
    "Manual route",
]


def generate(seed=42, n=6000):
    rng = np.random.default_rng(seed)
    scales = rng.lognormal(7.6, 0.9, 24)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for i in range(n):
        account = int(rng.integers(24))
        anomaly = rng.random() < 0.045
        mode = (
            rng.choice(["amount", "routing", "combination"]) if anomaly else "ordinary"
        )
        multiplier = {"amount": 6, "routing": 1.1, "combination": 2.5, "ordinary": 1}[
            mode
        ]
        amount = max(1, round(scales[account] * multiplier * rng.lognormal(0, 0.67), 2))
        unusual = mode in ("routing", "combination")
        cross = rng.random() < (0.76 if unusual else 0.18)
        manual = rng.random() < (0.72 if unusual else 0.09)
        rare = rng.random() < (0.85 if unusual else 0.05)
        payee = int(rng.integers(20, 300) if rare else rng.integers(1, 12))
        rows.append(
            {
                "id": f"TX-{i + 10001}",
                "time": (start + timedelta(minutes=6 * i)).isoformat(),
                "account": f"AC-{account + 1:02d}",
                "payee": f"CP-{payee:03d}",
                "amount": amount,
                "cross": int(cross),
                "manual": int(manual),
                "label": int(anomaly),
                "scenario": mode,
            }
        )
    return rows


def features(rows):
    """Update each account only after emitting this row's predictors."""
    sums = defaultdict(float)
    counts = defaultdict(int)
    recent = defaultdict(deque)
    seen = set()
    prev = None
    output = []
    for row in rows:
        t = datetime.fromisoformat(row["time"])
        if t.tzinfo is None or (prev and t <= prev):
            raise ValueError("Expected strictly increasing timestamps with timezone")
        prev = t
        key = row["account"]
        pair = (key, row["payee"])
        window = recent[key]
        while window and t - window[0] > timedelta(hours=1):
            window.popleft()
        amount = row["amount"]
        if not np.isfinite(amount) or amount <= 0:
            raise ValueError("Invalid amount")
        ratio = amount / (sums[key] / counts[key]) if counts[key] else 1.0
        output.append(
            [
                log1p(amount),
                ratio,
                len(window),
                int(pair not in seen),
                row["cross"],
                int(not 7 <= t.astimezone(UTC).hour < 19),
                row["manual"],
            ]
        )
        sums[key] += amount
        counts[key] += 1
        window.append(t)
        seen.add(pair)
    return np.array(output, dtype=float)
