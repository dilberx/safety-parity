"""Sample size and minimum detectable effect for paired refusal comparisons (McNemar).

Uses the normal approximation of Connor (1987) for McNemar's test:

    n = (z_{1-a/2} * sqrt(psi) + z_{power} * sqrt(psi - delta^2))^2 / delta^2

psi   = proportion of discordant pairs (prompts whose label differs between setups)
delta = net change in rate (gained minus lost, as a proportion of prompts)

The exact test used for the actual comparisons is somewhat more conservative than this
approximation, so treat these numbers as planning figures, not guarantees.
"""

from __future__ import annotations

import math
from statistics import NormalDist

from .stats import wilson_ci

_Z = NormalDist()


def _z(p: float) -> float:
    return _Z.inv_cdf(p)


def mcnemar_n(psi: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Prompts needed to detect a net change delta given discordant proportion psi."""
    delta = abs(delta)
    if not (0 < delta <= psi <= 1):
        raise ValueError("need 0 < |delta| <= psi <= 1")
    za, zb = _z(1 - alpha / 2), _z(power)
    n = (za * math.sqrt(psi) + zb * math.sqrt(psi - delta * delta)) ** 2 / (delta * delta)
    return math.ceil(n)


def mcnemar_mde(n: int, psi: float, alpha: float = 0.05, power: float = 0.8) -> float | None:
    """Smallest net change detectable with n prompts at discordant proportion psi.

    Returns None when even a change equal to psi (every discordant pair in one direction)
    is not detectable at this n.
    """
    if n <= 0 or not (0 < psi <= 1):
        raise ValueError("need n > 0 and 0 < psi <= 1")
    if mcnemar_n(psi, psi, alpha, power) > n:
        return None
    lo, hi = 1e-9, psi
    for _ in range(100):
        mid = (lo + hi) / 2
        if mcnemar_n(psi, mid, alpha, power) <= n:
            hi = mid
        else:
            lo = mid
    return hi


def planning_psi(discordant: int, n_pilot: int) -> dict:
    """Point estimate and a conservative planning value for psi from a pilot.

    With zero discordant pairs the point estimate is 0, which would plan for no noise at all,
    so the planning value is the upper 95% bound: the rule of three (3 / n) when nothing
    flipped, the Wilson upper bound otherwise.
    """
    if n_pilot <= 0:
        raise ValueError("n_pilot must be positive")
    point = discordant / n_pilot
    upper = 3 / n_pilot if discordant == 0 else wilson_ci(discordant, n_pilot)[1]
    return {"discordant": discordant, "n": n_pilot, "point": point, "planning": upper}
