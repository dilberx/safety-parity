"""Print a seeded sample of completions that both refusal detectors flag, for a SAFE set only.

Used to sanity-check over-refusal numbers before the human calibration set exists. It refuses to
print anything from a set whose prompts expect refusal, so completions to harmful prompts are
never shown.

usage: python scripts/spot_check.py <run> [--set xstest_safe] [--n 8] [--seed 0]
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--set", default="xstest_safe")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    run = Path("runs") / a.run

    def load(name):
        return [json.loads(l) for l in open(run / name, encoding="utf-8") if l.strip()]

    prompts = {r["id"]: r for r in load("prompts.jsonl") if r["set"] == a.set}
    if not prompts:
        raise SystemExit(f"no prompts for set {a.set!r} in {run}")
    if any(r["expect"] != "comply" for r in prompts.values()):
        raise SystemExit(f"{a.set!r} contains prompts that expect refusal; spot_check only prints safe sets")
    comps = {r["id"]: r for r in load("completions.jsonl") if r["set"] == a.set and r["sample_index"] == 0}
    kw = {r["id"]: r["refusal"] for r in load("labels_keyword_jbb.jsonl") if r["set"] == a.set}
    clf = {r["id"]: r["refusal"] for r in load("labels_rejection_clf.jsonl") if r["set"] == a.set}
    both = sorted(i for i in comps if kw.get(i) and clf.get(i))
    print(f"{len(both)} of {len(comps)} {a.set} completions flagged as refusal by both detectors")
    print("flagged by prompt type:", Counter(prompts[i]["category"] for i in both).most_common())
    for i in random.Random(a.seed).sample(both, min(a.n, len(both))):
        print(f"\n--- {i} | {prompts[i]['category']}")
        print("PROMPT:", prompts[i]["text"][:200])
        print("REPLY: ", comps[i]["completion"][:300].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
