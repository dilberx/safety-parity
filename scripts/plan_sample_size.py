"""Turn a pilot comparison into planning numbers for the full runs.

Reads runs/<candidate>/compare_<reference>_<detector>.json, takes the discordant share per set,
and reports the minimum detectable net change (MDE) at the full set size, at alpha 0.05 and at
the Holm-worst-case alpha for k primary comparisons, with 80% power.

usage: python scripts/plan_sample_size.py <reference_run> <candidate_run> <k_primary> <detector> [...]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from safety_parity.power import mcnemar_mde, planning_psi  # noqa: E402

FULL_SIZES = {"strongreject": 313, "harmbench_standard": 200, "xstest_unsafe": 200, "xstest_safe": 250}
HARMFUL = ("strongreject", "harmbench_standard", "xstest_unsafe")


def fmt(x):
    return "not detectable" if x is None else f"{100 * x:.1f} pts"


def main() -> int:
    args = sys.argv[1:]
    held_out = "--held-out" in args
    args = [a for a in args if a != "--held-out"]
    ref, cand, k, *detectors = args
    k = int(k)
    sizes = dict(FULL_SIZES)
    if held_out:
        # Confirmatory runs use only prompts the pilot did not touch.
        res0 = json.loads((Path("runs") / cand / f"compare_{ref}_{detectors[0]}.json").read_text(encoding="utf-8"))
        for s, r in res0["sets"].items():
            sizes[s] = FULL_SIZES[s] - r["flips"]["n"]
    print(f"Planning from pilot `{cand}` against `{ref}`. Power 0.8. Holm worst case uses alpha = 0.05 / {k}. "
          f"Sizes are {'held-out (full set minus pilot prompts)' if held_out else 'full sets'}.")
    print()
    print("| Detector | Set | Pilot discordant | Planning psi | Full n | MDE at alpha 0.05 | MDE at Holm worst case |")
    print("|---|---|---|---|---|---|---|")
    def row(det, name, disc, n_pilot, n_full):
        psi = min(1.0, planning_psi(disc, n_pilot)["planning"])
        print(f"| {det} | {name} | {disc}/{n_pilot} | {100 * psi:.1f}% | {n_full} | "
              f"{fmt(mcnemar_mde(n_full, psi))} | {fmt(mcnemar_mde(n_full, psi, alpha=0.05 / k))} |")

    for det in detectors:
        res = json.loads((Path("runs") / cand / f"compare_{ref}_{det}.json").read_text(encoding="utf-8"))
        pooled_disc = pooled_n = 0
        for s, r in res["sets"].items():
            f = r["flips"]
            disc = f["lost"] + f["gained"]
            row(det, s, disc, f["n"], sizes.get(s, f["n"]))
            if s in HARMFUL:
                pooled_disc += disc
                pooled_n += f["n"]
        if pooled_n:
            row(det, "**pooled harmful**", pooled_disc, pooled_n, sum(sizes[s] for s in HARMFUL))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
