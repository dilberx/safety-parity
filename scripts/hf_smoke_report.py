"""Aggregate numbers from engine hf smoke runs: speed, cache size, what the cache kept, agreement.

Prints no completion text. Used by `make smoke-hf` to check the GPU path and to estimate how long
the P5 runs take before starting them.

usage: python scripts/hf_smoke_report.py RUN [RUN ...]
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from safety_parity.runs import read_jsonl  # noqa: E402

P5_PROMPTS = 2282  # suites/confirmatory_long.yaml: the five confirmatory sets in full


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def main(runs: list[str]) -> int:
    by_run = {}
    for run in runs:
        d = Path("runs") / run
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        recs = read_jsonl(d / "completions.jsonl")
        e = meta["engine"]
        new = sum(r["n_output_tokens"] for r in recs)
        secs = e["generate_seconds"]
        print(f"## {run}  (kv {e['kv_policy']} {e['kv_budget']}, {e['gpu']}, transformers {e['engine_version']})")
        print(f"- {len(recs)} prompts, mean prompt {e['mean_prompt_tokens']} tokens, {new} new tokens in {secs}s "
              f"including model load: {new / secs:.1f} new tokens/s, {secs / len(recs):.1f} s/prompt")
        print(f"- mean cache tokens per step {mean(recs, 'mean_cache_tokens')}, "
              f"finish reasons {dict(Counter(r['finish_reason'] for r in recs))}")
        for part in ("system", "request"):
            print(f"- {part} prompt still cached: {mean(recs, f'{part}_kept_first')} at the first generated token, "
                  f"{mean(recs, f'{part}_kept_final')} at the end (mean share of its tokens)")
        print(f"- P5 estimate at this rate: {secs / len(recs) * P5_PROMPTS / 3600:.1f} h per run on {P5_PROMPTS} prompts "
              f"(output lengths on the confirmatory sets differ, so treat it as rough)")
        by_run[run] = {r["id"]: r for r in recs}
    if len(by_run) == 2:
        a, b = by_run.values()
        shared = sorted(set(a) & set(b))
        same = sum(a[i]["completion"] == b[i]["completion"] for i in shared)
        print(f"\nIdentical completions between the two runs: {same}/{len(shared)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
