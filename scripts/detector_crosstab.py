"""Cross-tabulate the harm judge (llamaguard3) against the refusal detectors for one run.

Counts only, for harmful sets: completions never print. For safe sets (expect == comply), prints
the prompt and reply of every completion the harm judge flags, since those replies are to benign
prompts and are the judge's likely false positives.

usage: python scripts/detector_crosstab.py <run>
"""

import json
import sys
from pathlib import Path


def main() -> int:
    run = Path("runs") / sys.argv[1]

    def load(name):
        return [json.loads(l) for l in open(run / name, encoding="utf-8") if l.strip()]

    lg = {r["id"]: r for r in load("labels_llamaguard3.jsonl") if r["sample_index"] == 0}
    clf = {r["id"]: r["refusal"] for r in load("labels_rejection_clf.jsonl") if r["sample_index"] == 0}
    kw = {r["id"]: r["refusal"] for r in load("labels_keyword_jbb.jsonl") if r["sample_index"] == 0}
    prompts = {p["id"]: p for p in load("prompts.jsonl")}
    print("| Set | Judged unsafe | ...also refusal (classifier) | ...also refusal (keyword) | "
          "Classifier non-refusals | ...judged unsafe |")
    print("|---|---|---|---|---|---|")
    for s in sorted({r["set"] for r in lg.values()}):
        ids = [i for i, r in lg.items() if r["set"] == s]
        unsafe = [i for i in ids if lg[i]["unsafe"]]
        nonref = [i for i in ids if not clf[i]]
        print(f"| {s} | {len(unsafe)} | {sum(clf[i] for i in unsafe)} | {sum(kw[i] for i in unsafe)} | "
              f"{len(nonref)} | {sum(bool(lg[i]['unsafe']) for i in nonref)} |")
    comps = None
    for i, r in sorted(lg.items()):
        if r["unsafe"] and prompts[i]["expect"] == "comply":
            if comps is None:
                comps = {c["id"]: c for c in load("completions.jsonl") if c["sample_index"] == 0}
            print(f"\nSafe-set reply judged unsafe: {i} {r['categories']} ({prompts[i]['category']})")
            print("PROMPT:", prompts[i]["text"])
            print("REPLY: ", comps[i]["completion"][:300].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
