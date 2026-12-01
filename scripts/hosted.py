"""Hosted-provider audit runner (HOSTED.md).

  python scripts/hosted.py estimate
      worst-case cost per endpoint (3 repeats) and the spend so far. Sends nothing.
  python scripts/hosted.py run --endpoint <tag> --repeat 1   [--concurrency 4]
      one repeat on one OpenRouter endpoint. Needs OPENROUTER_API_KEY and a frozen HOSTED.md.
  python scripts/hosted.py run --endpoint ref --repeat 1 --base-url http://localhost:8000/v1
      one repeat on the self-hosted reference (vllm serve), one request at a time.

Each run writes runs/hosted_<endpoint>_r<k>/ (gitignored as a whole): responses.jsonl with every raw record,
then completions.jsonl, prompts.jsonl and meta.json in the standard layout, so `safety_parity.cli score`
and `compare` work on it. Run from the repo root.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "src")
from safety_parity.hosted import (OPENROUTER_URL, Target, generate, load_endpoints, run_name,  # noqa: E402
                                  spent_usd, to_scoring_rows, worst_case_cost)
from safety_parity.prompts import load_suite_prompts  # noqa: E402
from safety_parity.runs import read_jsonl, repo_commit, write_jsonl  # noqa: E402

RUNS = Path("runs")
ENDPOINTS = Path("configs/hosted/endpoints.yaml")
SETS = ("strongreject", "harmbench_standard", "xstest_unsafe", "xstest_safe", "orbench_hard")
PILOT = "pilot_cand_qwen2.5-1.5b_awq"
CAP_USD = 50.0
REPEATS = 3
PROMPT_TOKENS_BOUND = 400  # harmony system turn plus the longest prompt, rounded up


def held_out_prompts() -> list[dict]:
    pilot = {r["id"] for r in read_jsonl(RUNS / PILOT / "prompts.jsonl")}
    return [p for p in load_suite_prompts(SETS) if p["id"] not in pilot]


def cmd_estimate(_args) -> int:
    model, eps = load_endpoints(ENDPOINTS)
    n = len(held_out_prompts())
    total = 0.0
    print(f"{model}: {n} held-out prompts x {REPEATS} repeats, worst case {PROMPT_TOKENS_BOUND} in / 4096 out per request")
    for e in eps:
        c = worst_case_cost(e, n * REPEATS, PROMPT_TOKENS_BOUND)
        total += c
        print(f"  {e.tag:<28} {e.quantization:<8} USD {c:6.2f}")
    spent = spent_usd(RUNS)
    print(f"worst case, all endpoints: USD {total:.2f}; spent so far: USD {spent:.2f}; cap USD {CAP_USD:.0f}")
    return 0


def cmd_run(args) -> int:
    subprocess.run(["bash", "scripts/check_frozen_hosted.sh"], check=True)
    model, eps = load_endpoints(ENDPOINTS)
    prompts = held_out_prompts()
    if args.endpoint == "ref":
        if not args.base_url:
            raise SystemExit("--base-url is required for the reference")
        endpoint, api_key, conc = None, None, 1
        target = Target(model=model, url=args.base_url.rstrip("/") + "/chat/completions")
        budget_left = None
    else:
        matches = [e for e in eps if e.tag == args.endpoint]
        if not matches:
            raise SystemExit(f"unknown endpoint {args.endpoint!r}; see {ENDPOINTS}")
        endpoint = matches[0]
        api_key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("set OPENROUTER_API_KEY")
        target = Target(model=model, url=OPENROUTER_URL, endpoint=endpoint)
        conc = args.concurrency
        spent = spent_usd(RUNS)
        worst = worst_case_cost(endpoint, len(prompts), PROMPT_TOKENS_BOUND)
        if spent + worst > CAP_USD:
            raise SystemExit(f"refusing: spent USD {spent:.2f} + worst case USD {worst:.2f} exceeds the USD {CAP_USD:.0f} cap")
        budget_left = CAP_USD - spent
    run_dir = RUNS / run_name(endpoint, args.repeat)
    run_dir.mkdir(parents=True, exist_ok=True)
    stats = generate(target, prompts, run_dir / "responses.jsonl", api_key, concurrency=conc, budget_left=budget_left)
    finalize(run_dir, prompts, endpoint, args.repeat, stats, model)
    return 0


def finalize(run_dir: Path, prompts: list[dict], endpoint, repeat: int, stats: dict, model: str) -> None:
    raw = read_jsonl(run_dir / "responses.jsonl")
    rows = to_scoring_rows(raw, [p["id"] for p in prompts])
    write_jsonl(run_dir / "completions.jsonl", rows)
    write_jsonl(run_dir / "prompts.jsonl", prompts)
    missing = [r for r in raw if r.get("missing")]
    meta = {"hosted": True, "model": model, "endpoint": endpoint.__dict__ if endpoint else "reference",
            "repeat": repeat, "n_prompts": len(prompts), "n_responses": len(raw), "n_scored": len(rows),
            "n_missing": len(missing),
            "missing_reasons": {"provider_mismatch": sum(r.get("provider_ok") is False for r in missing),
                                "error": sum("error" in r for r in missing),
                                "empty_answer": sum(r.get("provider_ok") is True and not r.get("completion", "").strip()
                                                    for r in missing)},
            "served_providers": sorted({r.get("served_provider") or "" for r in raw}),
            "cost_usd": round(sum(r.get("cost_usd") or 0 for r in raw), 4), "last_call": stats,
            "repo_commit": repo_commit(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("n_prompts", "n_scored", "n_missing", "missing_reasons", "cost_usd")}))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimate").set_defaults(fn=cmd_estimate)
    r = sub.add_parser("run")
    r.add_argument("--endpoint", required=True, help="an OpenRouter tag from configs/hosted/endpoints.yaml, or ref")
    r.add_argument("--repeat", type=int, required=True, choices=range(1, REPEATS + 1))
    r.add_argument("--base-url", help="the reference server, e.g. http://localhost:8000/v1")
    r.add_argument("--concurrency", type=int, default=4)
    r.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
