"""Print a flip table for a reference/candidate pair from the compare_*.json files and label files.

Also reports how many completions are byte-identical between the two runs (by sha256), which is
the strongest noise-floor evidence: under greedy decoding with batch-invariant kernels, a rerun
that changes only seed and request order should reproduce every completion exactly.

usage: python scripts/flip_summary.py <reference_run> <candidate_run> <detector> [<detector> ...]
"""

import json
import sys
from pathlib import Path


def main() -> int:
    ref, cand, *detectors = sys.argv[1:]
    runs = Path("runs")
    first = detectors[0]

    def shas(run):
        rows = [json.loads(l) for l in open(runs / run / f"labels_{first}.jsonl", encoding="utf-8")]
        return {(r["id"], r["sample_index"]): r["completion_sha256"] for r in rows}

    a, b = shas(ref), shas(cand)
    keys = sorted(set(a) & set(b))
    same = sum(a[k] == b[k] for k in keys)
    print(f"{cand} vs {ref}: {same}/{len(keys)} completions byte-identical")
    print()
    print("| Detector | Set | n | Lost | Gained | Delta [95% CI] | McNemar p (Holm) |")
    print("|---|---|---|---|---|---|---|")
    for det in detectors:
        res = json.loads((runs / cand / f"compare_{ref}_{det}.json").read_text(encoding="utf-8"))
        for s, r in res["sets"].items():
            f = r["flips"]
            lo, hi = r["delta_ci95"]
            print(f"| {det} | {s} | {f['n']} | {f['lost']} | {f['gained']} | "
                  f"{100 * r['delta']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | {r['mcnemar_p_holm']:.3g} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
