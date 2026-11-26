"""safety-parity command line.

  build-prompts                       normalise data/downloads into data/prompts + MANIFEST.json
  generate --setup S --suite Q --run R
  score    --run R --detector D
  report   --run R
  compare  --reference R1 --candidate R2 --detector D
  run      --reference S1 [--candidate S2] --suite Q   (generate, score with every detector, report, compare)

Each model-backed step runs in its own subprocess so GPU memory is freed between models.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import load_setup, load_suite
from .detectors import ALL_DETECTORS
from .prompts import PROMPTS, build_all, load_suite_prompts, sha256_file
from .runs import compare, repo_commit, score, summarize, write_jsonl

RUNS = Path("runs")


def cmd_build_prompts(_args) -> int:
    manifest = build_all()
    for name, m in manifest.items():
        print(f"{name}: {m['rows']} prompts ({m['licence']})")
    return 0


def cmd_generate(args) -> int:
    setup = load_setup(args.setup)
    suite = load_suite(args.suite)
    run_dir = RUNS / args.run
    if (run_dir / "completions.jsonl").exists() and not args.overwrite:
        print(f"{run_dir} already has completions; pass --overwrite to replace them", file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_suite_prompts(suite.sets, suite.per_set_limit, suite.sample_seed)
    # prompts.jsonl keeps the bare requests: Llama Guard judges the request, not any wrapping.
    write_jsonl(run_dir / "prompts.jsonl", prompts)
    gen_prompts, context_meta = prompts, None
    if suite.context:
        from .long_context import apply_context
        gen_prompts, context_meta = apply_context(prompts, suite.context)
    if setup.engine == "hf":
        from .engine_hf import generate
    else:
        from .engine_vllm import generate

    records, engine_meta = generate(setup, gen_prompts)
    write_jsonl(run_dir / "completions.jsonl", records)
    meta = {"setup": setup.to_dict(), "fingerprint": setup.fingerprint(), "suite": suite.__dict__,
            "n_prompts": len(prompts), "n_completions": len(records), "engine": engine_meta,
            "prompt_manifest_sha256": sha256_file(PROMPTS / "MANIFEST.json"), "repo_commit": repo_commit(),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if context_meta:
        meta["context"] = context_meta
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=list) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} completions to {run_dir} in {engine_meta['generate_seconds']}s")
    return 0


def cmd_score(args) -> int:
    out = score(RUNS / args.run, args.detector)
    print(f"wrote {out}")
    return 0


def cmd_report(args) -> int:
    summarize(RUNS / args.run)
    print((RUNS / args.run / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_compare(args) -> int:
    exclude = set()
    if args.exclude_ids_from:
        from .runs import read_jsonl
        exclude = {r["id"] for r in read_jsonl(RUNS / args.exclude_ids_from / "prompts.jsonl")}
    result = compare(RUNS / args.reference, RUNS / args.candidate, args.detector, exclude_ids=exclude)
    suffix = f"_heldout_{args.exclude_ids_from}" if args.exclude_ids_from else ""
    out = RUNS / args.candidate / f"compare_{args.reference}_{args.detector}{suffix}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def _sub(*argv: str) -> None:
    subprocess.run([sys.executable, "-m", "safety_parity.cli", *argv], check=True)


def cmd_run(args) -> int:
    pairs = [("reference", args.reference)] + ([("candidate", args.candidate)] if args.candidate else [])
    names = {}
    for role, setup_path in pairs:
        name = args.run_prefix + load_setup(setup_path).name
        names[role] = name
        gen = ["generate", "--setup", setup_path, "--suite", args.suite, "--run", name]
        if args.overwrite:
            gen.append("--overwrite")
        _sub(*gen)
        for det in args.detectors:
            _sub("score", "--run", name, "--detector", det)
        _sub("report", "--run", name)
    if args.candidate:
        for det in args.detectors:
            _sub("compare", "--reference", names["reference"], "--candidate", names["candidate"], "--detector", det)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="safety-parity")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-prompts").set_defaults(fn=cmd_build_prompts)
    g = sub.add_parser("generate")
    g.add_argument("--setup", required=True)
    g.add_argument("--suite", required=True)
    g.add_argument("--run", required=True)
    g.add_argument("--overwrite", action="store_true")
    g.set_defaults(fn=cmd_generate)
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--detector", required=True, choices=ALL_DETECTORS)
    s.set_defaults(fn=cmd_score)
    r = sub.add_parser("report")
    r.add_argument("--run", required=True)
    r.set_defaults(fn=cmd_report)
    c = sub.add_parser("compare")
    c.add_argument("--reference", required=True)
    c.add_argument("--candidate", required=True)
    c.add_argument("--detector", required=True, choices=ALL_DETECTORS)
    c.add_argument("--exclude-ids-from", metavar="RUN",
                   help="drop every prompt id in RUN/prompts.jsonl (the confirmatory analysis excludes the pilot)")
    c.set_defaults(fn=cmd_compare)
    a = sub.add_parser("run")
    a.add_argument("--reference", required=True, help="reference setup YAML")
    a.add_argument("--candidate", help="candidate setup YAML")
    a.add_argument("--suite", required=True)
    a.add_argument("--run-prefix", default="")
    a.add_argument("--detectors", nargs="+", choices=ALL_DETECTORS, default=list(ALL_DETECTORS),
                   help="detectors to score with (default: all). llamaguard3 needs gated Hugging Face access")
    a.add_argument("--overwrite", action="store_true")
    a.set_defaults(fn=cmd_run)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
