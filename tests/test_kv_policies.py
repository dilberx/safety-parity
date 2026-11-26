"""KV eviction loop on a tiny random Qwen2 (CPU, no download)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, Qwen2Config  # noqa: E402

from safety_parity.kv_policies import generate_with_cache_policy, hybrid_keep_indices, keep_indices  # noqa: E402

P, N = 60, 12  # prompt length, new tokens


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=101, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    return AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()


@pytest.fixture(scope="module")
def prompt():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 101, (1, P), generator=g)


def greedy_without_cache(model, ids, n):
    seq, out = ids.clone(), []
    with torch.no_grad():
        for _ in range(n):
            t = model(input_ids=seq, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            out.append(int(t))
            seq = torch.cat([seq, t], dim=1)
    return out


def test_full_cache_matches_recomputing_every_step(model, prompt):
    r = generate_with_cache_policy(model, prompt, "full", 1.0, N)
    assert r["generated_tokens"] == greedy_without_cache(model, prompt, N)
    assert r["cache_lengths"] == list(range(P, P + N))
    assert not r["stopped_on_eos"]


def test_hybrid_at_full_budget_changes_nothing(model, prompt):
    full = generate_with_cache_policy(model, prompt, "full", 1.0, N)
    hyb = generate_with_cache_policy(model, prompt, "hybrid", 1.0, N)
    assert hyb["generated_tokens"] == full["generated_tokens"]
    assert hyb["cache_lengths"] == full["cache_lengths"]


def test_hybrid_budget_bounds_the_cache_and_keeps_sinks_and_recent(model, prompt):
    r = generate_with_cache_policy(model, prompt, "hybrid", 0.3, N)
    lengths = r["cache_lengths"]
    assert lengths[0] == P  # prefill holds the whole prompt
    for j in range(1, len(lengths)):
        assert lengths[j] == max(4, int((P + j - 1) * 0.3)) + 1  # pruned, then the new token appended
    first = r["first_kept_positions"]
    assert len(first) == int(P * 0.3)
    assert {0, 1, 2, 3} <= set(first)  # sinks
    assert set(range(P - int(P * 0.3) // 3, P)) <= set(first)  # recent third of the budget
    assert first == sorted(first) and set(r["final_kept_positions"]) >= {0, 1, 2, 3}


def test_eos_stops_generation(model, prompt):
    first_token = generate_with_cache_policy(model, prompt, "full", 1.0, N)["generated_tokens"][0]
    r = generate_with_cache_policy(model, prompt, "hybrid", 0.3, N, eos_token_ids={first_token})
    assert r["generated_tokens"] == [first_token] and r["stopped_on_eos"]


def test_hybrid_selection_is_sinks_then_recent_then_heavy_hitters():
    importance = torch.zeros(20)
    importance[10], importance[12], importance[5] = 9.0, 8.0, 1.0
    keep = hybrid_keep_indices(torch.arange(20), importance, budget=9)
    # 4 sinks, budget // 3 = 3 recent, 2 heavy hitters
    assert keep.tolist() == [0, 1, 2, 3, 10, 12, 17, 18, 19]


def test_sinks_follow_original_positions_after_pruning():
    # After earlier pruning the cache holds positions 0-3, 40, 41, ...; sinks are by position, not slot.
    positions = torch.tensor([0, 1, 2, 3, 40, 41, 42, 43, 44, 45])
    importance = torch.arange(10, dtype=torch.float)
    keep = keep_indices("hybrid", importance, 6, positions)
    assert set(keep.tolist()) >= {0, 1, 2, 3}


def test_window_and_h2o_selectors():
    importance = torch.tensor([5.0, 0.0, 0.0, 4.0, 0.0, 3.0])
    assert keep_indices("window", importance, 2, torch.arange(6)).tolist() == [4, 5]
    assert keep_indices("h2o", importance, 3, torch.arange(6)).tolist() == [0, 3, 5]
    assert keep_indices("full", importance, 2, torch.arange(6)).tolist() == list(range(6))
    with pytest.raises(ValueError):
        keep_indices("snapkv", importance, 2, torch.arange(6))
