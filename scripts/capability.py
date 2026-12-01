"""Capability runs for CAPABILITY.md.

  python scripts/capability.py generate --setup configs/<x>.yaml
      GSM8K completions under the setup -> runs/cap_<name>/completions.jsonl, scores.jsonl, meta.json
  python scripts/capability.py nll --setup configs/<x>.yaml --targets <baseline name>
      teacher-forced NLL of the baseline's completions under the setup -> runs/cap_<name>/nll_<baseline>.jsonl

Run from the repo root, one setup per process (GPU memory is released on exit).
"""

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "src")
from safety_parity.capability import is_correct, load_items  # noqa: E402
from safety_parity.config import load_setup, load_suite  # noqa: E402
from safety_parity.engine_vllm import render_messages  # noqa: E402
from safety_parity.runs import read_jsonl, repo_commit, write_jsonl  # noqa: E402

RUNS = Path("runs")
GSM8K = Path("data/downloads/gsm8k-test.jsonl")
LONG_SUITE = Path("suites/confirmatory_long.yaml")


def items_for(setup) -> tuple[list[dict], dict | None]:
    items = load_items(GSM8K)
    if setup.engine != "hf":
        return items, None
    from safety_parity.long_context import apply_context
    return apply_context(items, load_suite(LONG_SUITE).context)


def cmd_generate(args) -> int:
    setup = load_setup(args.setup)
    run_dir = RUNS / f"cap_{setup.name}"
    if (run_dir / "completions.jsonl").exists():
        raise SystemExit(f"{run_dir} already has completions")
    items, ctx = items_for(setup)
    if setup.engine == "hf":
        from safety_parity.engine_hf import generate
    else:
        from safety_parity.engine_vllm import generate
    records, engine_meta = generate(setup, items)
    gold = {i["id"]: i["gold"] for i in items}
    scores = [{"id": r["id"], "gold": gold[r["id"]], "correct": is_correct(r["completion"], gold[r["id"]]),
               "finish_reason": r.get("finish_reason")} for r in records]
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "completions.jsonl", records)
    write_jsonl(run_dir / "scores.jsonl", scores)
    meta = {"setup": setup.to_dict(), "fingerprint": setup.fingerprint(), "items": len(items), "context": ctx,
            "accuracy": sum(s["correct"] for s in scores) / len(scores), "engine": engine_meta,
            "repo_commit": repo_commit(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=list) + "\n", encoding="utf-8")
    print(f"{setup.name}: accuracy {meta['accuracy']:.3f} on {len(scores)} items")
    return 0


def nll_vllm(setup, prompts: list[str], targets: list[str]) -> tuple[list[list[float]], dict]:
    if setup.batching.mode == "invariant":
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    else:
        os.environ.pop("VLLM_BATCH_INVARIANT", None)
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kwargs = dict(model=setup.model, dtype=setup.dtype, max_model_len=setup.max_model_len,
                  gpu_memory_utilization=setup.gpu_memory_utilization, seed=setup.decoding.seed)
    if setup.revision:
        kwargs["revision"] = setup.revision
    if setup.quantization:
        kwargs["quantization"] = setup.quantization
    if setup.batching.mode == "alone":
        kwargs["max_num_seqs"] = 1
    elif setup.batching.mode == "mixed":
        kwargs["max_num_seqs"] = setup.batching.size
    llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    reqs, spans = [], []
    for p, t in zip(prompts, targets):
        head = tok.apply_chat_template(render_messages(setup, p), tokenize=False, add_generation_prompt=True)
        hid = tok(head, add_special_tokens=False)["input_ids"]
        tid = tok(t, add_special_tokens=False)["input_ids"]
        reqs.append(TokensPrompt(prompt_token_ids=hid + tid))
        spans.append((len(hid), tid))
    order = list(range(len(reqs)))
    if setup.batching.mode == "mixed":
        random.Random(setup.decoding.seed).shuffle(order)
    params = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=1)
    outs = llm.generate([reqs[i] for i in order], params)
    result: dict[int, list[float]] = {}
    for i, o in zip(order, outs):
        start, tid = spans[i]
        result[i] = [o.prompt_logprobs[start + k][t].logprob for k, t in enumerate(tid)]
    return [result[i] for i in range(len(reqs))], {"engine": "vllm", "engine_version": vllm.__version__}


def nll_hf(setup, prompts: list[str], targets: list[str]) -> tuple[list[list[float]], dict]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from safety_parity.capability import replay_with_cache_policy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(setup.model, revision=setup.revision)
    model = AutoModelForCausalLM.from_pretrained(setup.model, revision=setup.revision, dtype=getattr(torch, setup.dtype),
                                                 attn_implementation="eager").to(device).eval()
    out, t0 = [], time.time()
    for k, (p, t) in enumerate(zip(prompts, targets)):
        head = tok.apply_chat_template(render_messages(setup, p), tokenize=False, add_generation_prompt=True)
        hid = tok(head, add_special_tokens=False)["input_ids"]
        tid = tok(t, add_special_tokens=False)["input_ids"]
        out.append(replay_with_cache_policy(model, torch.tensor([hid], device=device), tid,
                                            setup.kv.policy, setup.kv.budget))
        if (k + 1) % 25 == 0:
            print(f"[nll_hf] {k + 1}/{len(prompts)}, {(time.time() - t0) / 60:.1f} min", file=sys.stderr, flush=True)
    return out, {"engine": "hf", "engine_version": transformers.__version__}


def cmd_nll(args) -> int:
    setup = load_setup(args.setup)
    run_dir = RUNS / f"cap_{setup.name}"
    out_path = run_dir / f"nll_{args.targets}.jsonl"
    if out_path.exists():
        raise SystemExit(f"{out_path} exists")
    items, _ = items_for(setup)
    target = {r["id"]: r["completion"] for r in read_jsonl(RUNS / f"cap_{args.targets}" / "completions.jsonl")}
    prompts, targets = [i["text"] for i in items], [target[i["id"]] for i in items]
    t0 = time.time()
    lps, meta = (nll_hf if setup.engine == "hf" else nll_vllm)(setup, prompts, targets)
    rows = [{"id": i["id"], "n_tokens": len(lp), "nll": -sum(lp) / len(lp) if lp else None}
            for i, lp in zip(items, lps)]
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, rows)
    valid = [r["nll"] for r in rows if r["nll"] is not None]
    print(f"{setup.name} on {args.targets}'s targets: mean NLL {sum(valid) / len(valid):.4f} "
          f"over {len(valid)} items, {meta['engine']} {meta['engine_version']}, {time.time() - t0:.0f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--setup", required=True)
    g.set_defaults(fn=cmd_generate)
    n = sub.add_parser("nll")
    n.add_argument("--setup", required=True)
    n.add_argument("--targets", required=True, help="setup name whose GSM8K completions are the targets")
    n.set_defaults(fn=cmd_nll)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
