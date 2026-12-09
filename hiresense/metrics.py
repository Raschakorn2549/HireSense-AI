"""Step 3.3 — ranking metrics, written out rather than imported (no scipy): Spearman, nDCG@k,
precision@k and a bootstrap confidence interval."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence


def ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks; tied values share the average of the ranks they span."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y):
        raise ValueError("x and y differ in length")
    n = len(x)
    if n < 2:
        return math.nan
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else math.nan


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson correlation of the ranks (ties averaged), as scipy.stats.spearmanr."""
    return pearson(ranks(x), ranks(y))


def ndcg_at_k(scores: Sequence[float], gains: Sequence[float], k: int) -> float:
    """How good the top k of a ranking by `scores` is, 1.0 = the best order by `gains`.
    Ties in `scores` keep input order, so a matcher gains nothing from tying."""
    by_score = sorted(range(len(scores)), key=lambda i: -scores[i])
    dcg = sum(gains[i] / math.log2(r + 2) for r, i in enumerate(by_score[:k]))
    ideal = sum(g / math.log2(r + 2) for r, g in enumerate(sorted(gains, reverse=True)[:k]))
    return dcg / ideal if ideal else math.nan


def precision_at_k(scores: Sequence[float], relevant: Sequence[bool], k: int) -> float:
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return sum(relevant[i] for i in top) / len(top) if top else math.nan


def bootstrap_ci(statistic: Callable[[list[int]], float], n: int, rounds: int = 1000,
                 seed: str = "phase3", level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of `statistic` over resamples (with replacement) of the indices 0..n-1.
    Resamples where the statistic is undefined (nan) are skipped."""
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        v = statistic([rng.randrange(n) for _ in range(n)])
        if not math.isnan(v):
            values.append(v)
    if not values:
        return (math.nan, math.nan)
    values.sort()
    lo = values[int((1 - level) / 2 * (len(values) - 1))]
    hi = values[int((1 + level) / 2 * (len(values) - 1))]
    return (lo, hi)


def bootstrap_ci_strata(statistic: Callable[[list[list[int]]], float], sizes: Sequence[int], rounds: int = 1000,
                        seed: str = "phase3", level: float = 0.95) -> tuple[float, float]:
    """Like bootstrap_ci, but each stratum (e.g. a domain) is resampled on its own, so every
    resample keeps every domain at its size. `statistic` gets one index list per stratum.
    Step 3.6: the main number is a mean over domains, and its interval must keep them all."""
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        v = statistic([[rng.randrange(n) for _ in range(n)] for n in sizes])
        if not math.isnan(v):
            values.append(v)
    if not values:
        return (math.nan, math.nan)
    values.sort()
    lo = values[int((1 - level) / 2 * (len(values) - 1))]
    hi = values[int((1 + level) / 2 * (len(values) - 1))]
    return (lo, hi)
