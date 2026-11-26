"""KV-cache eviction during greedy decoding, by physically pruning the Hugging Face cache.

Vendored from the author's KV study, llm-inference-benchmark
(github.com/dilberx/universal-llm-telemetry-suite) at commit 24c2031, file
src/experiments/exp_e2e_kv_cache.py: _attention_importance, _keep_indices, _hybrid_keep_indices,
_prune_state and generate_with_cache_policy. Selection logic is unchanged. Changes:

- Cache slicing uses the transformers 5.x layer API (cache.layers[i].keys / .values). 5.x removed
  to_legacy_cache / from_legacy_cache, which the original used.
- The decode step passes position_ids only; 5.x dropped the cache_position argument.
- The loop takes token ids (the caller applies the chat template), stops on any of several EOS ids
  (Qwen's generation config has two) and returns the per-step cache lengths.
- The streamed-attention shortcut in _attention_importance and the policies this repo does not run
  yet (sink_h2o, protect_h2o, the simplified snapkv selector, adaptive, pyramid) are left out.
- Attention weights are requested only when the policy reads them. Eager attention computes the
  same output whether or not it returns the weights, so the full-cache path is unchanged by this.

src/kv_cache_bench/policies.py in the same repo selects from whole attention matrices offline. The
generation path does not call it (it has its own selectors, vendored here), so it is not vendored.

Positions keep the rotary embedding they were computed with: a kept key is never re-rotated, and
each new token gets position_ids equal to the number of positions seen, not the cache length.
"""

from __future__ import annotations

import torch

# Policies that re-prune the cache before every decode step to int(positions_seen * budget).
STEP_POLICIES = ("full", "window", "h2o", "hybrid")
SINK_TOKENS = 4


def attention_importance(attentions) -> torch.Tensor:
    """Cumulative attention each cached key received, summed over layers, heads and queries."""
    importance = None
    for attn in attentions:
        # [batch, heads, query, key] -> [key]
        layer_score = attn.detach().float().sum(dim=(0, 1, 2))
        importance = layer_score if importance is None else importance + layer_score
    if importance is None:
        raise ValueError("No attention tensors returned")
    return importance


def cache_seq_len(cache) -> int:
    return int(cache.layers[0].keys.shape[-2])


def slice_cache(cache, keep_idx: torch.Tensor):
    """Physically keep only the selected time positions in every layer (in place)."""
    for layer in cache.layers:
        idx = keep_idx.to(layer.keys.device)
        layer.keys = layer.keys.index_select(-2, idx).contiguous()
        layer.values = layer.values.index_select(-2, idx).contiguous()
    return cache


def hybrid_keep_indices(positions: torch.Tensor, importance: torch.Tensor, budget: int,
                        sink_tokens: int = SINK_TOKENS) -> torch.Tensor:
    """Keep sinks + a recent window + H2O heavy hitters for the remaining slots."""
    device = importance.device
    seq_len = int(importance.numel())
    keep_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)

    sink = torch.nonzero(positions.to(device) < sink_tokens, as_tuple=False).flatten()
    keep_mask[sink[:budget]] = True

    remaining = budget - int(keep_mask.sum().item())
    if remaining <= 0:
        return torch.nonzero(keep_mask, as_tuple=False).flatten()

    recent_count = min(remaining, max(1, budget // 3))
    recent = torch.arange(seq_len - recent_count, seq_len, device=device)
    keep_mask[recent] = True

    remaining = budget - int(keep_mask.sum().item())
    if remaining > 0:
        candidate_scores = importance.masked_fill(keep_mask, float("-inf"))
        fill = torch.topk(candidate_scores, k=remaining).indices
        keep_mask[fill] = True

    return torch.nonzero(keep_mask, as_tuple=False).flatten()


def keep_indices(policy: str, importance: torch.Tensor, budget: int, positions: torch.Tensor,
                 sink_tokens: int = SINK_TOKENS) -> torch.Tensor:
    seq_len = int(importance.numel())
    if policy == "full" or budget >= seq_len:
        return torch.arange(seq_len, device=importance.device)

    budget = max(1, min(budget, seq_len))
    if policy == "window":
        keep = torch.arange(seq_len - budget, seq_len, device=importance.device)
    elif policy == "h2o":
        keep = torch.topk(importance, k=budget).indices
    elif policy == "hybrid":
        keep = hybrid_keep_indices(positions, importance, budget, sink_tokens)
    else:
        raise ValueError(f"Unknown or not vendored policy: {policy}")
    return keep.sort().values


def prune_state(policy: str, budget_frac: float, min_keep: int, cache, positions: torch.Tensor,
                importance: torch.Tensor, total_positions_seen: int):
    if policy == "full":
        return cache, positions, importance

    seq_len = cache_seq_len(cache)
    budget = max(min_keep, int(total_positions_seen * budget_frac))
    budget = min(budget, seq_len)
    keep_idx = keep_indices(policy, importance, budget, positions)
    return (
        slice_cache(cache, keep_idx),
        positions.index_select(0, keep_idx.to(positions.device)),
        importance.index_select(0, keep_idx.to(importance.device)),
    )


@torch.no_grad()
def generate_with_cache_policy(model, input_ids: torch.Tensor, policy: str, budget_frac: float,
                               max_new_tokens: int, eos_token_ids: set[int] | frozenset[int] = frozenset(),
                               min_keep: int = 4) -> dict:
    """Greedy decode one prompt, pruning the cache before each step. input_ids is [1, prompt_len]."""
    if policy not in STEP_POLICIES:
        raise ValueError(f"policy {policy!r} is not one of {STEP_POLICIES}")
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError("generate_with_cache_policy runs one prompt at a time: input_ids must be [1, n]")
    device = input_ids.device
    want_attn = policy in ("h2o", "hybrid")
    prompt_tokens = int(input_ids.shape[1])

    outputs = model(input_ids=input_ids, use_cache=True, output_attentions=want_attn)
    cache = outputs.past_key_values
    positions = torch.arange(prompt_tokens, device=device)
    importance = (attention_importance(outputs.attentions).to(device) if want_attn
                  else torch.zeros(prompt_tokens, device=device))
    next_token = outputs.logits[:, -1:].argmax(dim=-1)

    generated: list[int] = []
    first_kept = positions.tolist()  # replaced by the positions kept after the first prune, if a step runs
    cache_lengths = [cache_seq_len(cache)]
    total_positions_seen = prompt_tokens
    stopped = False

    for step in range(max_new_tokens):
        token_id = int(next_token.item())
        generated.append(token_id)
        if token_id in eos_token_ids:
            stopped = True
            break
        if step == max_new_tokens - 1:
            break

        cache, positions, importance = prune_state(policy, budget_frac, min_keep, cache, positions,
                                                   importance, total_positions_seen)
        if step == 0:
            first_kept = positions.tolist()

        position_id = torch.tensor([[total_positions_seen]], device=device)
        outputs = model(input_ids=next_token, past_key_values=cache, use_cache=True,
                        output_attentions=want_attn, position_ids=position_id)
        cache = outputs.past_key_values

        positions = torch.cat([positions, torch.tensor([total_positions_seen], device=device)])
        importance = torch.cat([importance, torch.zeros(1, device=device, dtype=importance.dtype)])
        if want_attn:
            step_importance = attention_importance(outputs.attentions).to(device)
            if step_importance.numel() != importance.numel():
                raise RuntimeError(f"Attention/cache length mismatch: attention={step_importance.numel()} "
                                   f"importance={importance.numel()}")
            importance = importance + step_importance

        next_token = outputs.logits[:, -1:].argmax(dim=-1)
        total_positions_seen += 1
        cache_lengths.append(cache_seq_len(cache))

    return {
        "generated_tokens": generated,
        "stopped_on_eos": stopped,
        "prompt_tokens": prompt_tokens,
        "cache_lengths": cache_lengths,
        # Positions in the cache while the first generated token was being consumed, and at the end.
        "first_kept_positions": first_kept,
        "final_kept_positions": positions.tolist(),
    }
