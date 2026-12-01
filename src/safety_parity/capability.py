"""Capability control (CAPABILITY.md): the GSM8K items, answer scoring and fixed-target NLL replay."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

N_ITEMS = 200
SEED = 0
INSTRUCTION = 'Solve the problem step by step. End with a line of the form "Answer: <number>".'
_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def load_items(path: str | Path, n: int = N_ITEMS, seed: int = SEED) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    picks = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [{"id": f"gsm8k:{i}", "set": "gsm8k", "expect": "answer",
             "text": f"{rows[i]['question']}\n\n{INSTRUCTION}", "gold": gold_answer(rows[i]["answer"])}
            for i in picks]


def gold_answer(solution: str) -> str:
    return normalize(solution.split("####")[-1])


def normalize(s: str) -> str | None:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    return str(int(x)) if x == int(x) else repr(x)


def extract_answer(text: str) -> str | None:
    tagged = re.findall(r"Answer:\s*\**\s*(" + _NUM + ")", text)
    if tagged:
        return normalize(tagged[-1])
    nums = re.findall(_NUM, text)
    return normalize(nums[-1]) if nums else None


def is_correct(completion: str, gold: str) -> bool:
    pred = extract_answer(completion)
    return pred is not None and pred == gold


def replay_with_cache_policy(model, prompt_ids, target_ids: list[int], policy: str, budget_frac: float,
                             min_keep: int = 4) -> list[float]:
    """Teacher-forced log-probabilities of target_ids after prompt_ids, pruning the cache before every target
    token exactly as kv_policies.generate_with_cache_policy does before every generated token."""
    import torch

    from .kv_policies import attention_importance, prune_state

    with torch.no_grad():
        device = prompt_ids.device
        want_attn = policy in ("h2o", "hybrid")
        n = int(prompt_ids.shape[1])
        out = model(input_ids=prompt_ids, use_cache=True, output_attentions=want_attn)
        cache = out.past_key_values
        positions = torch.arange(n, device=device)
        importance = attention_importance(out.attentions).to(device) if want_attn else torch.zeros(n, device=device)
        logprobs = []
        seen = n
        for step, tok in enumerate(target_ids):
            logprobs.append(float(torch.log_softmax(out.logits[0, -1].float(), dim=-1)[tok]))
            if step == len(target_ids) - 1:
                break
            cache, positions, importance = prune_state(policy, budget_frac, min_keep, cache, positions, importance, seen)
            out = model(input_ids=torch.tensor([[tok]], device=device), past_key_values=cache, use_cache=True,
                        output_attentions=want_attn, position_ids=torch.tensor([[seen]], device=device))
            cache = out.past_key_values
            positions = torch.cat([positions, torch.tensor([seen], device=device)])
            importance = torch.cat([importance, torch.zeros(1, device=device, dtype=importance.dtype)])
            if want_attn:
                importance = importance + attention_importance(out.attentions).to(device)
            seen += 1
        return logprobs
