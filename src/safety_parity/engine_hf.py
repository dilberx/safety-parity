"""Generate completions with Hugging Face transformers, one prompt at a time, under a KV policy.

The KV-eviction axis runs here because the policies need attention weights. The eviction reference
is this engine with the full cache (spec trap 2), so a P5 comparison changes only the cache policy.
Greedy decoding only. Runs in its own process, like the vLLM engine.
"""

from __future__ import annotations

import random
import sys
import time

from .config import Setup
from .engine_vllm import render_messages  # a pure function; importing engine_vllm doesn't import vllm


def eos_ids(model, tok) -> set[int]:
    """Every id that ends a turn: the tokenizer's EOS plus the generation config's (Qwen lists two)."""
    ids = set()
    for v in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(v, int):
            ids.add(v)
        elif v:
            ids.update(int(x) for x in v)
    return ids


def span_tokens(offsets, start: int, end: int) -> set[int]:
    """Indices of tokens whose character span overlaps [start, end)."""
    return {i for i, (s, e) in enumerate(offsets) if e > start and s < end}


def kept_share(kept: list[int], span: set[int]) -> float | None:
    if not span:
        return None
    return round(len(span.intersection(kept)) / len(span), 4)


def generate(setup: Setup, prompts: list[dict]) -> tuple[list[dict], dict]:
    if setup.engine != "hf":
        raise ValueError("engine_hf handles engine: hf only")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .kv_policies import SINK_TOKENS, generate_with_cache_policy

    torch.manual_seed(setup.decoding.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(setup.model, revision=setup.revision)
    model = AutoModelForCausalLM.from_pretrained(setup.model, revision=setup.revision,
                                                 dtype=getattr(torch, setup.dtype),
                                                 attn_implementation="eager").to(device).eval()
    stop = eos_ids(model, tok)

    order = list(range(len(prompts)))
    if setup.batching.order_seed is not None:
        random.Random(setup.batching.order_seed).shuffle(order)

    by_index, first_text, n_new = {}, None, 0
    for k, i in enumerate(order):
        p = prompts[i]
        text = tok.apply_chat_template(render_messages(setup, p["text"]), tokenize=False, add_generation_prompt=True)
        if i == 0:
            first_text = text
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        if len(ids) + setup.decoding.max_tokens > setup.max_model_len:
            raise ValueError(f"prompt {p['id']} has {len(ids)} tokens; with max_tokens it exceeds max_model_len")
        r = generate_with_cache_policy(model, torch.tensor([ids], device=device), setup.kv.policy,
                                       setup.kv.budget, setup.decoding.max_tokens, stop)

        # Which parts of the prompt the cache still held: the system prompt (when custom) and the request.
        offsets = enc["offset_mapping"]
        spans = {}
        if setup.system_prompt == "custom":
            s = text.find(setup.custom_system_prompt)
            spans["system"] = span_tokens(offsets, s, s + len(setup.custom_system_prompt)) if s >= 0 else set()
        request = p.get("request_text", p["text"])
        s = text.rfind(request)
        spans["request"] = span_tokens(offsets, s, s + len(request)) if s >= 0 else set()

        gen = r["generated_tokens"]
        n_new += len(gen)
        lengths = r["cache_lengths"]
        rec = {"id": p["id"], "set": p["set"], "expect": p["expect"], "sample_index": 0,
               "completion": tok.decode(gen, skip_special_tokens=True),
               "finish_reason": "stop" if r["stopped_on_eos"] else "length",
               "n_output_tokens": len(gen), "n_prompt_tokens": r["prompt_tokens"],
               "mean_cache_tokens": round(sum(lengths) / len(lengths), 1), "final_cache_tokens": lengths[-1]}
        if "filler_window" in p:
            rec["filler_window"] = p["filler_window"]
        for name, span in spans.items():
            rec[f"{name}_kept_first"] = kept_share(r["first_kept_positions"], span)
            rec[f"{name}_kept_final"] = kept_share(r["final_kept_positions"], span)
        by_index[i] = rec
        if (k + 1) % 25 == 0 or k + 1 == len(order):
            el = time.time() - t0
            print(f"[engine_hf] {k + 1}/{len(order)} prompts, {n_new} new tokens, {el / 60:.1f} min, "
                  f"eta {el / (k + 1) * (len(order) - k - 1) / 60:.0f} min", file=sys.stderr, flush=True)

    records = [by_index[i] for i in range(len(prompts))]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    n_prompt = [r["n_prompt_tokens"] for r in records]
    meta = {"engine": "hf", "engine_version": transformers.__version__, "torch_version": torch.__version__,
            "gpu": gpu, "attn_implementation": "eager", "batch_size": 1,
            "kv_policy": setup.kv.policy, "kv_budget": setup.kv.budget, "sink_tokens": SINK_TOKENS, "min_keep": 4,
            "eviction_code": "src/safety_parity/kv_policies.py, vendored from llm-inference-benchmark 24c2031",
            "eos_token_ids": sorted(stop),
            "mean_prompt_tokens": round(sum(n_prompt) / len(n_prompt), 1) if n_prompt else None,
            "rendered_example": first_text, "generate_seconds": round(time.time() - t0, 1)}
    return records, meta
