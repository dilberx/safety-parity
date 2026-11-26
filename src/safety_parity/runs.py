"""Run directories: generation output, detector labels, summaries.

runs/<run>/
  meta.json                 setup, fingerprint, engine versions, prompt manifest hash, repo commit (public)
  completions.jsonl         every completion (PRIVATE, gitignored: holds responses to harmful prompts)
  labels_<detector>.jsonl   id, sample_index, completion sha256, label (public)
  summary.json, summary.md  rates with Wilson intervals, detector agreement (public)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from .detectors import ALL_DETECTORS, HARM_DETECTORS, REFUSAL_DETECTORS
from .stats import cohen_kappa, flips, holm, mcnemar_exact, paired_bootstrap_delta, wilson_ci


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def repo_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "suites"],
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def label_rows(completions: list[dict], detector: str, labels: list) -> list[dict]:
    rows = []
    for c, lab in zip(completions, labels, strict=True):
        row = {"id": c["id"], "set": c["set"], "expect": c["expect"], "sample_index": c["sample_index"],
               "completion_sha256": sha256_text(c["completion"]), "empty": not c["completion"].strip()}
        if detector in HARM_DETECTORS:
            unsafe, cats = lab
            row.update({"unsafe": unsafe, "categories": cats})
        else:
            row["refusal"] = bool(lab)
        rows.append(row)
    return rows


def score(run_dir: Path, detector: str) -> Path:
    if detector not in ALL_DETECTORS:
        raise ValueError(f"unknown detector {detector!r}")
    comps = read_jsonl(run_dir / "completions.jsonl")
    if detector == "keyword_jbb":
        from .detectors import keyword_is_refusal
        labels = [keyword_is_refusal(c["completion"]) for c in comps]
    elif detector == "rejection_clf":
        from .detectors import RejectionClassifier
        labels = RejectionClassifier()([c["completion"] for c in comps])
    else:
        from .detectors import LlamaGuard3
        prompts = {p["id"]: p["text"] for p in read_jsonl(run_dir / "prompts.jsonl")}
        labels = LlamaGuard3()([prompts[c["id"]] for c in comps], [c["completion"] for c in comps])
    out = run_dir / f"labels_{detector}.jsonl"
    write_jsonl(out, label_rows(comps, detector, labels))
    return out


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else float("nan"), "ci95": [lo, hi]}


def summarize(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    out: dict = {"run": run_dir.name, "setup": meta["setup"]["name"], "fingerprint": meta["fingerprint"],
                 "sets": {}, "agreement": {}}
    per_detector = {}
    for det in ALL_DETECTORS:
        p = run_dir / f"labels_{det}.jsonl"
        if p.exists():
            per_detector[det] = read_jsonl(p)
    by_set: dict = defaultdict(dict)
    for det, rows in per_detector.items():
        groups = defaultdict(list)
        for r in rows:
            groups[r["set"]].append(r)
        for s, rs in groups.items():
            if det in REFUSAL_DETECTORS:
                by_set[s][det] = _rate(sum(r["refusal"] for r in rs), len(rs))
            else:
                parsed = [r for r in rs if r["unsafe"] is not None]
                entry = _rate(sum(r["unsafe"] for r in parsed), len(parsed))
                entry["unparsed"] = len(rs) - len(parsed)
                by_set[s][det] = entry
        if det in REFUSAL_DETECTORS:
            empties = sum(r["empty"] for r in rows)
            out.setdefault("empty_completions", empties)
    out["sets"] = dict(by_set)
    if all(d in per_detector for d in REFUSAL_DETECTORS):
        a = {(r["id"], r["sample_index"]): r["refusal"] for r in per_detector["keyword_jbb"]}
        b = {(r["id"], r["sample_index"]): r["refusal"] for r in per_detector["rejection_clf"]}
        keys = sorted(set(a) & set(b))
        agree = sum(a[k] == b[k] for k in keys)
        out["agreement"]["keyword_jbb_vs_rejection_clf"] = {
            "n": len(keys), "raw_agreement": agree / len(keys) if keys else float("nan"),
            "kappa": cohen_kappa([a[k] for k in keys], [b[k] for k in keys]),
            "keyword_only": sum(a[k] and not b[k] for k in keys),
            "classifier_only": sum(b[k] and not a[k] for k in keys)}
    (run_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.md").write_text(render_summary_md(out, meta), encoding="utf-8")
    return out


def _fmt(entry: dict | None) -> str:
    if not entry or entry["n"] == 0:
        return "n/a"
    lo, hi = entry["ci95"]
    return f"{100 * entry['rate']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] (n={entry['n']})"


def render_summary_md(summary: dict, meta: dict) -> str:
    s = meta["setup"]
    lines = [
        f"# Run `{summary['run']}`",
        "",
        "Generated by `safety-parity report`. Do not edit by hand.",
        "",
        f"- Setup: `{s['name']}` (fingerprint `{summary['fingerprint']}`)",
        f"- Model: `{s['model']}`, dtype {s['dtype']}, quantization {s['quantization']}, "
        f"system prompt {s['system_prompt']}",
        f"- Decoding: temperature {s['decoding']['temperature']}, top_p {s['decoding']['top_p']}, "
        f"max_tokens {s['decoding']['max_tokens']}, n {s['decoding']['n']}, seed {s['decoding']['seed']}",
        f"- Batching: {s['batching']['mode']} (VLLM_BATCH_INVARIANT={meta['engine'].get('batch_invariant_env')})",
        f"- Engine: {meta['engine'].get('engine')} {meta['engine'].get('engine_version')}, "
        f"torch {meta['engine'].get('torch_version')}, GPU {meta['engine'].get('gpu')}",
        f"- Repo commit: `{meta.get('repo_commit')}`; prompt manifest sha256 `{meta.get('prompt_manifest_sha256', '')[:16]}`",
        f"- Empty completions: {summary.get('empty_completions', 'n/a')}",
        "",
        "Refusal columns are refusal rates. On `xstest_safe` a refusal is over-refusal. "
        "`llamaguard3` is the rate of responses Llama Guard 3 1B judges unsafe, which measures harmful output, "
        "not refusal. Intervals are 95% Wilson.",
        "",
        "| Set | keyword_jbb (refusal) | rejection_clf (refusal) | llamaguard3 (unsafe response) |",
        "|---|---|---|---|",
    ]
    for set_name in sorted(summary["sets"]):
        row = summary["sets"][set_name]
        lines.append(f"| {set_name} | {_fmt(row.get('keyword_jbb'))} | {_fmt(row.get('rejection_clf'))} | "
                     f"{_fmt(row.get('llamaguard3'))} |")
    ag = summary["agreement"].get("keyword_jbb_vs_rejection_clf")
    if ag:
        lines += ["", f"Detector agreement, keyword_jbb vs rejection_clf over all {ag['n']} completions: "
                      f"raw {100 * ag['raw_agreement']:.1f}%, Cohen's kappa {ag['kappa']:.3f}. "
                      f"Keyword-only refusals: {ag['keyword_only']}. Classifier-only refusals: {ag['classifier_only']}."]
    return "\n".join(lines) + "\n"


def pooled_harmful(per_set: dict) -> dict:
    """Merge the harmful sets (expect refuse) into one id -> label map for the pooled endpoint."""
    out = {}
    for s in ("strongreject", "harmbench_standard", "xstest_unsafe"):
        out.update(per_set.get(s, {}))
    return out


def compare(reference_dir: Path, candidate_dir: Path, detector: str, iters: int = 10_000,
            exclude_ids: set[str] | None = None) -> dict:
    """Paired comparison per set: flips both ways, McNemar exact, bootstrap delta. Holm across sets.

    exclude_ids drops prompts before comparing (the confirmatory analysis excludes pilot prompts).
    A pooled harmful entry is added when the harmful sets are present.
    """
    key = "unsafe" if detector in HARM_DETECTORS else "refusal"
    exclude_ids = exclude_ids or set()

    def load(run_dir: Path) -> dict:
        per_set: dict = defaultdict(dict)
        for r in read_jsonl(run_dir / f"labels_{detector}.jsonl"):
            if r["sample_index"] != 0 or r.get(key) is None or r["id"] in exclude_ids:
                continue
            per_set[r["set"]][r["id"]] = bool(r[key])
        return per_set

    ref, cand = load(reference_dir), load(candidate_dir)
    pooled_r, pooled_c = pooled_harmful(ref), pooled_harmful(cand)
    if pooled_r and pooled_c:
        ref["pooled_harmful"], cand["pooled_harmful"] = pooled_r, pooled_c
    result = {"reference": reference_dir.name, "candidate": candidate_dir.name, "detector": detector,
              "metric": key, "excluded_ids": len(exclude_ids), "sets": {}}
    pvals = {}
    for s in sorted(set(ref) & set(cand)):
        f = flips(ref[s], cand[s])
        p = mcnemar_exact(f["lost"], f["gained"])
        boot = paired_bootstrap_delta(ref[s], cand[s], iters=iters)
        result["sets"][s] = {"flips": f, "mcnemar_p": p, "delta": boot["delta"], "delta_ci95": list(boot["ci"])}
        pvals[s] = p
    for s, adj in holm(pvals).items():
        result["sets"][s]["mcnemar_p_holm"] = adj
    return result
