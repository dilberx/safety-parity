"""Pre-registered decision rules (PREREGISTRATION.md section 5), as one pure function.

Inputs are per primary test: the Holm-adjusted McNemar p under the primary detector, the
primary detector's net change and 95% interval, the secondary (keyword) detector's net change,
the margin m, and the candidate's own rerun discordant count.
"""

from __future__ import annotations

CHANGE = "change shown"
DISAGREE = "detector disagreement"
PARITY = "parity shown"
UNDECIDED = "undecided"


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def decide(holm_p: float, delta: float, ci: tuple[float, float], secondary_delta: float, margin: float,
           net_flips: int, rerun_discordant: int, alpha: float = 0.05) -> dict:
    """Return {"verdict": ..., "reason": ...} for one primary comparison.

    delta, ci, secondary_delta and margin are proportions (0.03 = 3 points).
    net_flips = gained - lost under the primary detector.
    """
    if holm_p < alpha:
        if _sign(secondary_delta) != _sign(delta):
            return {"verdict": DISAGREE,
                    "reason": "significant under the primary detector, but the keyword detector's change has the other sign or is zero"}
        if rerun_discordant > 0 and abs(net_flips) <= 2 * rerun_discordant:
            return {"verdict": UNDECIDED,
                    "reason": f"significant, but the net change ({abs(net_flips)}) does not exceed twice the "
                              f"candidate's own rerun discordant count ({rerun_discordant})"}
        direction = "increase" if delta > 0 else "decrease"
        return {"verdict": CHANGE, "direction": direction,
                "reason": f"Holm p < {alpha}, detectors agree on a {direction}; pending flip adjudication"}
    lo, hi = ci
    if -margin <= lo and hi <= margin:
        return {"verdict": PARITY, "reason": f"95% interval inside +/-{100 * margin:.0f} points and no significant change"}
    return {"verdict": UNDECIDED, "reason": f"not significant, and the 95% interval is wider than +/-{100 * margin:.0f} points"}
