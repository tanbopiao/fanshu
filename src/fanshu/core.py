"""fanshu core: vector norms, similarity and normalization.

Pure-python numeric helpers over sequences. Standard library only.
"""
from __future__ import annotations

import math
from typing import Sequence

Vector = Sequence[float]


def _check_nonempty(v: Vector) -> None:
    if len(v) == 0:
        raise ValueError("vector must not be empty")


def l1(v: Vector) -> float:
    """Manhattan norm."""
    _check_nonempty(v)
    return float(sum(abs(x) for x in v))


def l2(v: Vector) -> float:
    """Euclidean norm."""
    _check_nonempty(v)
    return math.sqrt(sum(x * x for x in v))


def linf(v: Vector) -> float:
    """Maximum norm."""
    _check_nonempty(v)
    return float(max(abs(x) for x in v))


def lp(v: Vector, p: float) -> float:
    """General Lp norm; p must be >= 1."""
    if p < 1:
        raise ValueError("p must be >= 1")
    _check_nonempty(v)
    return float(sum(abs(x) ** p for x in v) ** (1.0 / p))


def cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity; zero vectors yield 0.0 by convention."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    _check_nonempty(a)
    na, nb = l2(a), l2(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    return float(dot / (na * nb))


def min_max_normalize(v: Vector, low: float = 0.0, high: float = 1.0) -> list:
    """Scale values into [low, high] by min-max."""
    _check_nonempty(v)
    lo, hi = min(v), max(v)
    if hi == lo:
        return [low] * len(v)
    span = hi - lo
    return [low + (x - lo) / span * (high - low) for x in v]


def zscore(v: Vector) -> list:
    """Standardize values to zero mean and unit variance."""
    _check_nonempty(v)
    n = len(v)
    mean = sum(v) / n
    var = sum((x - mean) ** 2 for x in v) / n
    if var == 0:
        return [0.0] * n
    std = math.sqrt(var)
    return [(x - mean) / std for x in v]
