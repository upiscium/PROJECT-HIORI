"""The registered measures, in plain Python so that each can be checked by hand."""

from __future__ import annotations

from collections.abc import Sequence
import math
import random


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("no values")
    return math.fsum(values) / len(values)


def percentile(ordered: Sequence[float], q: float) -> float:
    """Linear interpolation between the closest ranks of an already sorted sequence."""

    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_ci(values: Sequence[float], *, resamples: int, seed: int, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean, resampling the given units (for E1: the per-scene differences)."""

    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(resamples))
    tail = (1 - level) / 2
    return percentile(means, tail), percentile(means, 1 - tail)


def _check(pairs: Sequence[tuple[float, bool]]) -> None:
    if not pairs:
        raise ValueError("no answers")
    if any(not 0 <= confidence <= 1 for confidence, _ in pairs):
        raise ValueError("a confidence must be within 0..1")


def ece(pairs: Sequence[tuple[float, bool]], *, bins: int) -> float:
    """Expected calibration error over ``bins`` equal-width bins; a confidence of 1 belongs to the last bin."""

    _check(pairs)
    grouped: dict[int, list[tuple[float, bool]]] = {}
    for confidence, correct in pairs:
        grouped.setdefault(min(int(confidence * bins), bins - 1), []).append((confidence, correct))
    return math.fsum(
        len(group) / len(pairs) * abs(mean([float(c) for _, c in group]) - mean([p for p, _ in group])) for group in grouped.values())


def brier(pairs: Sequence[tuple[float, bool]]) -> float:
    _check(pairs)
    return mean([(confidence - float(correct)) ** 2 for confidence, correct in pairs])
