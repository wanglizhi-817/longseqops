from __future__ import annotations

import random
from collections import defaultdict
from typing import Mapping, Sequence

from .metrics import percentile


def clustered_mean_ci(
    values: Sequence[tuple[str, float]], iterations: int = 1000, confidence: float = 0.95, seed: int = 19,
) -> dict[str, float]:
    """User-cluster bootstrap; repeated requests from one user stay together."""
    grouped: dict[str, list[float]] = defaultdict(list)
    for cluster_id, value in values:
        grouped[cluster_id].append(value)
    clusters = sorted(grouped)
    observed = sum(value for _, value in values) / max(1, len(values))
    if iterations <= 0 or not clusters:
        return {"mean": observed, "low": observed, "high": observed, "clusters": len(clusters), "iterations": 0}
    rng = random.Random(seed)
    samples = []
    for _ in range(iterations):
        selected = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        flattened = [value for cluster in selected for value in grouped[cluster]]
        samples.append(sum(flattened) / max(1, len(flattened)))
    alpha = (1 - confidence) / 2
    return {
        "mean": observed, "low": percentile(samples, alpha), "high": percentile(samples, 1 - alpha),
        "clusters": len(clusters), "iterations": iterations,
    }
