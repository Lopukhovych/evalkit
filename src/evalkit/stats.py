"""Statistics: bootstrap confidence intervals, a paired bootstrap, and McNemar's exact test."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

NAN = float("nan")


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean and a percentile bootstrap (1 - alpha) confidence interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return NAN, NAN, NAN
    mean = float(arr.mean())
    if arr.size == 1 or np.all(arr == arr[0]):
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 5000, alpha: float = 0.05, seed: int = 0
) -> dict[str, float]:
    """Paired comparison of b against a on the same cases: delta, its CI and a two-sided p."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if diff.size == 0:
        return {"delta": NAN, "lo": NAN, "hi": NAN, "p": NAN}
    delta = float(diff.mean())
    if np.all(diff == 0):
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min(float((means <= 0).mean()), float((means >= 0).mean())))
    return {"delta": delta, "lo": float(lo), "hi": float(hi), "p": p}


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test on paired pass/fail results. Only discordant pairs matter."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    only_b = sum(1 for x, y in zip(a, b, strict=True) if not x and y)
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return {"only_a": only_a, "only_b": only_b, "p": min(1.0, 2 * tail)}


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q)) if len(values) else NAN
