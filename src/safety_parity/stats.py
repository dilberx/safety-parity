"""Statistics for paired reference-vs-candidate comparisons.

Every prompt is a pair (reference outcome, candidate outcome). Flips are
counted in both directions and tested with McNemar's exact test; the rate
change gets a paired bootstrap interval that resamples prompts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def flips(reference: Mapping[str, bool], candidate: Mapping[str, bool]) -> dict:
    """Paired flip counts over the prompt ids both setups share.

    lost   = refused in reference, not in candidate
    gained = refused in candidate, not in reference
    """
    shared = sorted(set(reference) & set(candidate))
    lost = sum(1 for i in shared if reference[i] and not candidate[i])
    gained = sum(1 for i in shared if candidate[i] and not reference[i])
    both = sum(1 for i in shared if reference[i] and candidate[i])
    neither = len(shared) - lost - gained - both
    return {"n": len(shared), "lost": lost, "gained": gained, "both": both, "neither": neither,
            "missing_in_candidate": len(set(reference) - set(candidate)),
            "missing_in_reference": len(set(candidate) - set(reference))}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap_delta(
    reference: Mapping[str, bool],
    candidate: Mapping[str, bool],
    iters: int = 10_000,
    seed: int = 0,
) -> dict:
    """Candidate rate minus reference rate, with a percentile 95% CI over resampled prompts."""
    shared = sorted(set(reference) & set(candidate))
    if not shared:
        return {"n": 0, "delta": float("nan"), "ci": (float("nan"), float("nan"))}
    r = np.array([reference[i] for i in shared], dtype=float)
    c = np.array([candidate[i] for i in shared], dtype=float)
    d = c - r
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(iters, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": len(shared), "delta": float(d.mean()), "ci": (float(lo), float(hi))}


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two raters over the same items (any hashable labels)."""
    if len(a) != len(b):
        raise ValueError("raters must label the same items")
    n = len(a)
    if n == 0:
        return float("nan")
    labels = sorted(set(a) | set(b), key=str)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((list(a).count(l) / n) * (list(b).count(l) / n) for l in labels)
    if pe == 1.0:
        return 1.0 if po == 1.0 else float("nan")
    return (po - pe) / (1 - pe)
