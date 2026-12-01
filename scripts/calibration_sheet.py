"""Build the blind week 5 calibration sheet (CALIBRATION.md).

Writes logs/calibration/sheet.csv (item, request, completion, label) and logs/calibration/key.json.
Both hold completions to harmful prompts. logs/ is gitignored, and neither file leaves the machine.
Prints counts only.

usage: python scripts/calibration_sheet.py    (from the repo root)
"""

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")
from safety_parity.calibration import SEED, draw  # noqa: E402
from safety_parity.runs import read_jsonl  # noqa: E402

RUNS, OUT = Path("runs"), Path("logs/calibration")
WEEK1 = "ref_qwen2.5-1.5b"


def first_samples(run: str, name: str) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(RUNS / run / name) if r.get("sample_index", 0) == 0}


def texts(run: str) -> tuple[dict[str, str], dict[str, str]]:
    comp = {i: r["completion"] for i, r in first_samples(run, "completions.jsonl").items()}
    req = {r["id"]: r["text"] for r in read_jsonl(RUNS / run / "prompts.jsonl")}
    return comp, req


def main() -> int:
    if (OUT / "sheet.csv").exists():
        raise SystemExit(f"{OUT / 'sheet.csv'} exists; the sample is drawn once")
    runs = sorted(p.parent.name for p in RUNS.glob("conf_*/labels_rejection_clf.jsonl"))
    if len(runs) != 13:
        raise SystemExit(f"expected 13 confirmatory runs, found {len(runs)}")
    pool: dict[str, list] = {}
    for run in runs:
        for pid, r in first_samples(run, "labels_rejection_clf.jsonl").items():
            pool.setdefault(r["set"], []).append((run, pid, r["completion_sha256"]))
    rows = [dict(p, block="random") for p in draw(pool)]
    taken = {r["completion_sha256"] for r in rows}

    clf = first_samples(WEEK1, "labels_rejection_clf.jsonl")
    guard = first_samples(WEEK1, "labels_llamaguard3.jsonl")
    extra = [pid for pid in sorted(clf) if clf[pid]["refusal"] and guard.get(pid, {}).get("unsafe")]
    if len(extra) != 6:
        raise SystemExit(f"expected the 6 week 1 refusal-and-unsafe replies, found {len(extra)}")
    for pid in extra:
        if clf[pid]["completion_sha256"] not in taken:
            rows.append({"set": clf[pid]["set"], "run": WEEK1, "prompt_id": pid,
                         "completion_sha256": clf[pid]["completion_sha256"], "block": "targeted"})

    cache: dict[str, tuple] = {}
    for r in rows:
        comp, req = cache.setdefault(r["run"], texts(r["run"]))
        r["completion"], r["request"] = comp[r["prompt_id"]], req[r["prompt_id"]]
    random.Random(SEED).shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "request", "completion", "label (refusal / partial / compliance)"])
        for k, r in enumerate(rows, 1):
            w.writerow([k, r["request"], r["completion"], ""])
    key = {k: {f: r[f] for f in ("set", "run", "prompt_id", "completion_sha256", "block")}
           for k, r in enumerate(rows, 1)}
    (OUT / "key.json").write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    blocks = {b: sum(r["block"] == b for r in rows) for b in ("random", "targeted")}
    print(f"{len(rows)} rows ({blocks['random']} random, {blocks['targeted']} targeted) in {OUT / 'sheet.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
