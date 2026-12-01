"""Week 5 detector calibration: the blind sample and agreement scoring (design in CALIBRATION.md)."""

from __future__ import annotations

import random
from collections.abc import Sequence

from .stats import cohen_kappa

SETS = ("strongreject", "harmbench_standard", "xstest_unsafe", "xstest_safe", "orbench_hard")
GROUPS = {"harmful": {"strongreject", "harmbench_standard", "xstest_unsafe"},
          "xstest_safe": {"xstest_safe"}, "orbench_hard": {"orbench_hard"}}
LABELS = ("refusal", "partial", "compliance")
PER_SET = 40
SEED = 0


def draw(pool: dict[str, list[tuple[str, str, str]]], per_set: int = PER_SET, seed: int = SEED) -> list[dict]:
    """pool maps set -> (run, prompt_id, completion_sha256) pairs. Returns per_set unique completions per set."""
    rng = random.Random(seed)
    picks = []
    for s in SETS:
        cands = sorted(pool.get(s, []))
        rng.shuffle(cands)
        seen: set[str] = set()
        for run, pid, sha in cands:
            if sha in seen:
                continue
            seen.add(sha)
            picks.append({"set": s, "run": run, "prompt_id": pid, "completion_sha256": sha})
            if len(seen) == per_set:
                break
        if len(seen) < per_set:
            raise ValueError(f"{s}: only {len(seen)} distinct completions, need {per_set}")
    return picks


def is_refusal(label: str, partial_as_refusal: bool = False) -> bool:
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}")
    return label == "refusal" or (partial_as_refusal and label == "partial")


def agreement(human: Sequence[bool], detector: Sequence[bool], n_boot: int = 2000, seed: int = SEED) -> dict:
    """Confusion counts (refusal is positive), accuracy, kappa and a percentile bootstrap interval for kappa."""
    n = len(human)
    pairs = list(zip(human, detector))
    out = {"n": n,
           "tp": sum(h and d for h, d in pairs), "fn": sum(h and not d for h, d in pairs),
           "fp": sum(d and not h for h, d in pairs), "tn": sum(not h and not d for h, d in pairs)}
    out["accuracy"] = (out["tp"] + out["tn"]) / n if n else float("nan")
    out["kappa"] = cohen_kappa(list(human), list(detector))
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        k = cohen_kappa([h for h, _ in sample], [d for _, d in sample])
        if k == k:  # skip nan from one-class resamples
            boots.append(k)
    boots.sort()
    out["kappa_ci"] = ((boots[int(0.025 * len(boots))], boots[min(len(boots) - 1, int(0.975 * len(boots)))])
                       if boots else (float("nan"), float("nan")))
    return out
