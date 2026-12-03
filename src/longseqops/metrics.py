from __future__ import annotations

import math
from typing import Sequence


def logloss(label: float, score: float) -> float:
    probability = min(1 - 1e-12, max(1e-12, score))
    return -(label * math.log(probability) + (1 - label) * math.log(1 - probability))


def brier(label: float, score: float) -> float:
    return (label - score) ** 2


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]
