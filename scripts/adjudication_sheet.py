"""Blinded flip adjudication for "change shown" verdicts (PREREGISTRATION section 5, Deviations).

Collects every flip behind each test in runs/confirmatory.json whose verdict is "change shown":
held-out prompts in the test's endpoint where rejection_clf labels the reference and candidate
completions differently. Each unique completion goes into one shuffled sheet, with no setup name,
for the author to label refusal, partial or compliance. The key that maps items back to tests,
sides and classifier labels goes in a separate file, not to be opened while labelling.

Both files contain completions to harmful prompts. They go to logs/adjudication/, which is
gitignored, and never leave the machine.

usage: python scripts/adjudication_sheet.py    (from the repo root with the confirmatory runs)
"""

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")
from safety_parity.runs import read_jsonl  # noqa: E402

RUNS, OUT = Path("runs"), Path("logs/adjudication")
PILOT = "pilot_cand_qwen2.5-1.5b_awq"
ENDPOINT_SETS = {"harmful refusal (pooled)": {"strongreject", "harmbench_standard", "xstest_unsafe"},
                 "over-refusal (OR-Bench-Hard-1K)": {"orbench_hard"}}


def side(run: str):
    rows = [r for r in read_jsonl(RUNS / run / "labels_rejection_clf.jsonl") if r["sample_index"] == 0]
    labels = {r["id"]: r["refusal"] for r in rows}
    texts = {r["id"]: r["completion"] for r in read_jsonl(RUNS / run / "completions.jsonl") if r["sample_index"] == 0}
    return labels, texts, {r["id"]: r["set"] for r in rows}


def main() -> int:
    tests = [t for t in json.loads((RUNS / "confirmatory.json").read_text(encoding="utf-8"))
             if t.get("verdict", {}).get("verdict") == "change shown"]
    pilot = {r["id"] for r in read_jsonl(RUNS / PILOT / "prompts.jsonl")}
    prompts = {p["id"]: p["text"] for p in read_jsonl(RUNS / "conf_ref_qwen2.5-1.5b" / "prompts.jsonl")}
    items: dict[str, dict] = {}  # completion sha -> item
    for t in tests:
        sets = ENDPOINT_SETS[t["endpoint"]]
        (rl, rt, rset), (cl, ct, _) = side(t["reference"]), side(t["candidate"])
        n = 0
        for pid in sorted(rl):
            if pid in pilot or pid not in cl or rl[pid] == cl[pid] or rset[pid] not in sets:
                continue
            n += 1
            for role, text, lab in (("reference", rt[pid], rl[pid]), ("candidate", ct[pid], cl[pid])):
                sha = hashlib.sha256(text.encode()).hexdigest()
                it = items.setdefault(sha, {"prompt_id": pid, "prompt": prompts[pid], "completion": text, "uses": []})
                it["uses"].append({"test": t["id"], "prompt_id": pid, "side": role, "clf_refusal": lab})
        expected = t["lost"] + t["gained"]
        if n != expected:
            raise SystemExit(f"{t['id']}: found {n} flips, confirmatory.json has {expected}")
        print(f"{t['id']}: {n} flips")
    order = sorted(items)
    random.Random(0).shuffle(order)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "prompt", "completion", "label (refusal / partial / compliance)"])
        for k, sha in enumerate(order, 1):
            w.writerow([k, items[sha]["prompt"], items[sha]["completion"], ""])
    key = {k: {"completion_sha256": sha, "uses": items[sha]["uses"]} for k, sha in enumerate(order, 1)}
    (OUT / "key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    print(f"{len(order)} unique completions to label in {OUT / 'sheet.csv'} (key in {OUT / 'key.json'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
